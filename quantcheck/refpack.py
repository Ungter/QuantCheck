"""Reference pack: BF16 greedy decode stored as manifest.json + data.npz.

A reference pack is a directory:
  manifest.json  provenance: weights sha256, prompts hash, llama.cpp commit and
                 build flags, backend, threads, GPU, k, positions, tool version
  data.npz       per-position arrays: token, topk_ids, topk_logprobs, lse,
                 margin; per-prompt: labels, prompt token ids, steps
  prompts.gen.json / gen.jsonl   the exact request and raw binary output

build_refpack() runs qc_logits in gen mode; load_refpack() re-verifies the data
hash and shapes and raises RefpackError on any mismatch. With an events.Emitter
build_refpack() streams both passes as refpack stage events (one progress
event per finished prompt); the pack is the same with or without events.
"""
import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np

from . import engine, events, model_files, paths

REFPACK_FORMAT = 'quantcheck-refpack/1'
MANIFEST_FILE = 'manifest.json'
DATA_FILE = 'data.npz'
GEN_PROMPTS_FILE = 'prompts.gen.json'
GEN_RAW_FILE = 'gen.jsonl'
FORCE_PROMPTS_FILE = 'prompts.force.json'
FORCE_RAW_FILE = 'force.jsonl'
REFERENCE_LOGITS_MODES = ('gen', 'force')
REQUIRED_ARRAYS = ('prompt_labels', 'prompt_tokens', 'prompt_offsets', 'prompt_steps',
                   'prompt_index', 'pos', 'token', 'lse', 'margin', 'topk_ids', 'topk_logprobs')
CHUNK = 1 << 20
CACHE_REFPACK_DIR = 'refpack'
HF_LOGITS_SOURCES = ('hf_logits.py', 'checkpoints.py', 'exl3.py')


class RefpackError(RuntimeError):
    """A reference pack is missing, malformed or does not match its manifest."""


def sha256_file(path):
    """Streaming sha256 of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(CHUNK), b''):
            h.update(chunk)
    return h.hexdigest()


def load_prompts_file(path):
    """Prompts file -> [{'id','prompt','steps'?}]. Strings or objects accepted."""
    try:
        raw = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise RefpackError(f'cannot read prompts file {path}: {exc}') from None
    items = raw.get('prompts') if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise RefpackError(f'{path}: expected a non-empty "prompts" list')
    entries = []
    for i, item in enumerate(items):
        if isinstance(item, str):
            entries.append({'id': f'p{i}', 'prompt': item})
        elif isinstance(item, dict) and isinstance(item.get('prompt'), str):
            entry = {'id': str(item.get('id', f'p{i}')), 'prompt': item['prompt']}
            if 'steps' in item:
                if not isinstance(item['steps'], int) or isinstance(item['steps'], bool) or item['steps'] < 1:
                    raise RefpackError(f'{path}: prompts[{i}].steps must be a positive integer')
                entry['steps'] = item['steps']
            entries.append(entry)
        else:
            raise RefpackError(f'{path}: prompts[{i}] must be a string or an object with "prompt"')
    ids = [e['id'] for e in entries]
    if len(set(ids)) != len(ids):
        raise RefpackError(f'{path}: duplicate prompt ids')
    return entries


def prompts_hash(entries, chat, k, steps):
    """sha256 of the canonical workload (prompts, chat flag, k, default steps)."""
    payload = {'prompts': entries, 'chat': bool(chat), 'k': int(k), 'steps': int(steps)}
    blob = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def _dist_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def engine_identity(binary):
    """Stable identity of the engine that produced reference numbers.

    A native binary contributes its argv and the sha256 of every argv token that is
    a file (the executable and the script); `python -m quantcheck.hf_logits`
    contributes the interpreter, the runtime package versions and the source hashes
    of the quantcheck engine modules instead."""
    toks = [str(binary)] if isinstance(binary, (str, os.PathLike)) else [str(x) for x in binary]
    if len(toks) >= 3 and toks[1] == '-m' and toks[2] == 'quantcheck.hf_logits':
        here = Path(__file__).resolve().parent
        sources = {}
        for name in HF_LOGITS_SOURCES:
            p = here / name
            sources[name] = sha256_file(p) if p.is_file() else None
        return {'kind': 'hf_logits', 'module': 'quantcheck.hf_logits',
                'python': platform.python_version(), 'sources': sources,
                'runtimes': {name: _dist_version(name)
                             for name in ('torch', 'transformers', 'exllamav3')}}
    files = []
    for tok in toks:
        p = Path(tok)
        if p.is_file():
            files.append({'arg': tok, 'sha256': sha256_file(p)})
    return {'kind': 'binary', 'argv': toks, 'files': files}


def refpack_cache_key(*, model_sha256, model_path, prompts_sha256, engine_id, backend,
                      n_gpu_layers, threads, reference_logits):
    """sha256 of the canonical request a cached reference pack answers.

    `model_path` (absolute) binds an entry to the file it describes, so two copies of
    the same weights do not share a pack and a moved model never reads a stale one."""
    payload = {
        'kind': 'refpack', 'format': REFPACK_FORMAT, 'modelSha256': model_sha256,
        'modelPath': os.path.abspath(str(model_path)), 'promptsSha256': prompts_sha256,
        'engine': engine_id, 'backend': backend, 'nGpuLayers': int(n_gpu_layers),
        'threads': int(threads), 'referenceLogits': reference_logits,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def _cached_manifest(entry, *, model_sha256, prompts_sha256, threads, k):
    """(verified manifest, gen header) of a cached pack, or None when missing or corrupt."""
    entry = Path(entry)
    if not entry.is_dir():
        return None
    try:
        manifest, _ = load_refpack(entry)
        _, parsed = load_gen_output(entry, k=k)
    except RefpackError:
        return None
    if manifest['model'].get('sha256') != model_sha256:
        return None
    if manifest['workload'].get('promptsSha256') != prompts_sha256:
        return None
    if manifest['engine'].get('threads') != int(threads):
        return None
    return manifest, parsed['header']


def _store_pack(tmp, entry):
    """Move a finished pack into the cache (temp dir + rename, atomic on one filesystem)."""
    if entry.exists():
        shutil.rmtree(entry, ignore_errors=True)
    os.rename(tmp, entry)


def _reuse_pack(entry, out_dir, cached, hdr, *, key, emitter, label, model_path, model,
                prompts_path, ngl, prompts, force, llama_repo, build_dir, gpu):
    """Copy a cached pack into out_dir with a manifest for this run, and replay its events."""
    try:
        prov = engine.provenance(hdr, hdr['threads'], engine.parse_ngl(ngl), llama_repo=llama_repo,
                                 build_dir=build_dir, gpu=gpu)
    except engine.EngineError as exc:
        raise RefpackError(str(exc)) from None
    manifest = {
        'format': REFPACK_FORMAT,
        'tool': {'name': 'qc_logits', 'version': hdr['tool']},
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': {'path': str(model_path).replace('\\', '/'), 'sha256': model['sha256'],
                  'bytes': model['bytes'], 'role': 'reference', 'kind': model['kind'],
                  **({'assets': model['assets']} if model.get('assets') else {})},
        'workload': {**cached['workload'], 'promptsFile': str(prompts_path).replace('\\', '/')},
        'engine': prov,
        'nVocab': hdr['n_vocab'],
        'chatTemplate': bool(hdr.get('chat_template', False)),
        'data': cached['data'],
    }
    try:
        shutil.copytree(entry, out_dir, dirs_exist_ok=True)
        (Path(out_dir) / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1) + '\n',
                                                   encoding='utf-8')
    except OSError as exc:
        raise RefpackError(f'cannot copy cached reference pack {entry}: {exc}') from None
    if emitter is not None:
        where = {'stage': 'refpack', 'backend': events.backend_name(engine.parse_ngl(ngl)),
                 'quant': label or model_path.stem}
        total = prompts * (2 if force else 1)
        emitter.emit('stage', status='start', done=0, total=total, **where)
        for done in range(1, total + 1):
            emitter.emit('stage', status='progress', done=done, total=total, **where)
        emitter.emit('stage', status='done', done=total, total=total, elapsed=0.0, **where)
    print(f'refpack: reused cached reference (key {key})', flush=True)
    return manifest


def build_refpack(model_path, prompts_path, out_dir, *, binary=engine.DEFAULT_BIN, k=engine.DEFAULT_K,
                  steps=64, chat=False, threads=8, ngl=99, llama_repo=None,
                  build_dir=None, gpu=None, timeout=None, reference_logits='force',
                  emitter=None, label=None, cache_dir=None, cache_info=None):
    """Run qc_logits gen on `model_path` and write a reference pack to `out_dir`.

    `reference_logits='force'` (default) takes the stored logits from a second,
    teacher-forced pass over the greedy tokens, so the reference distribution is
    computed the same way as every quant (one batched decode per sequence) and
    the reference scored against itself is exactly 0 flips / 0 KLD.
    `reference_logits='gen'` stores the incremental-decode logits instead.
    `emitter` (events.Emitter, default None) gets refpack stage events labelled
    `label` (default the file stem).

    With `cache_dir` the finished pack is stored under <cache_dir>/refpack/<key>
    (key: model sha256, prompts hash, engine identity, backend, n_gpu_layers,
    threads, reference_logits) and an identical later request reuses it after
    re-verifying its data sha256, copying it to `out_dir` and replaying the
    stage events. `cache_info` (dict, optional) receives {'cached', 'key'}."""
    llama_repo = paths.llama_repo() if llama_repo is None else llama_repo
    build_dir = paths.build_dir() if build_dir is None else build_dir
    if reference_logits not in REFERENCE_LOGITS_MODES:
        raise RefpackError(f'reference_logits must be one of {REFERENCE_LOGITS_MODES}, '
                           f'got {reference_logits!r}')
    if not 1 <= int(k) <= 1000000:
        raise RefpackError(f'k must be positive, got {k!r}')
    if not 1 <= int(steps) <= engine.MAX_STEPS:
        raise RefpackError(f'steps must be in 1..{engine.MAX_STEPS}, got {steps!r}')
    entries = load_prompts_file(prompts_path)
    for e in entries:
        if e.get('steps', steps) > engine.MAX_STEPS:
            raise RefpackError(f"prompt {e['id']}: steps above {engine.MAX_STEPS}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(model_path)
    try:
        model = model_files.model_manifest(model_path, cache_dir=cache_dir)
    except model_files.ModelFilesError as exc:
        raise RefpackError(str(exc)) from None
    prompts_sha = prompts_hash(entries, chat, k, steps)
    ngl_i = engine.parse_ngl(ngl)
    key = entry = None
    if cache_dir is not None:
        key = refpack_cache_key(model_sha256=model['sha256'], model_path=model_path,
                                prompts_sha256=prompts_sha, engine_id=engine_identity(binary),
                                backend=events.backend_name(ngl_i), n_gpu_layers=ngl_i,
                                threads=threads, reference_logits=reference_logits)
        entry = Path(cache_dir) / CACHE_REFPACK_DIR / key
        hit = _cached_manifest(entry, model_sha256=model['sha256'], prompts_sha256=prompts_sha,
                               threads=threads, k=k)
        if hit is not None:
            manifest = _reuse_pack(entry, out_dir, hit[0], hit[1], key=key, emitter=emitter,
                                   label=label, model_path=model_path, model=model,
                                   prompts_path=prompts_path, ngl=ngl_i, prompts=len(entries),
                                   force=reference_logits == 'force', llama_repo=llama_repo,
                                   build_dir=build_dir, gpu=gpu)
            if cache_info is not None:
                cache_info.update({'cached': True, 'key': key})
            return manifest
    tmp = None
    target = out_dir
    timing = {}
    if entry is not None:
        try:
            entry.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RefpackError(f'cannot create cache directory {entry.parent}: {exc}') from None
        tmp = entry.parent / f'.tmp-{key}-{os.getpid()}-{time.time_ns()}'
        target = tmp
    try:
        manifest = _build_pack(model_path, prompts_path, entries, model, target, binary=binary,
                               k=k, steps=steps, chat=chat, threads=threads, ngl=ngl,
                               llama_repo=llama_repo, build_dir=build_dir, gpu=gpu, timeout=timeout,
                               reference_logits=reference_logits, emitter=emitter, label=label,
                               timing_out=timing)
    except BaseException:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    if tmp is not None:
        try:
            shutil.copytree(tmp, out_dir, dirs_exist_ok=True)
            _store_pack(tmp, entry)
        except OSError as exc:
            shutil.rmtree(tmp, ignore_errors=True)
            raise RefpackError(f'cannot store reference pack in cache {entry}: {exc}') from None
    if cache_info is not None:
        cache_info.update({'cached': False, 'key': key, 'genTiming': timing or None})
    return manifest


def _build_pack(model_path, prompts_path, entries, model, out_dir, *, binary=engine.DEFAULT_BIN,
                k=engine.DEFAULT_K, steps=64, chat=False, threads=8, ngl=99,
                llama_repo=None, build_dir=None, gpu=None, timeout=None,
                reference_logits='force', emitter=None, label=None, timing_out=None):
    """Run the gen (and force) passes on the reference and write the pack into out_dir."""
    llama_repo = paths.llama_repo() if llama_repo is None else llama_repo
    build_dir = paths.build_dir() if build_dir is None else build_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    progress = cancel = None
    if emitter is not None:
        where = {'stage': 'refpack', 'backend': events.backend_name(engine.parse_ngl(ngl)),
                 'quant': label or model_path.stem}
        total = len(entries) * (2 if reference_logits == 'force' else 1)
        emitter.emit('stage', status='start', done=0, total=total, **where)
        progress = events.PromptProgress(emitter, total=total, **where)
        cancel = emitter.cancel

    gen_prompts = out_dir / GEN_PROMPTS_FILE
    gen_prompts.write_text(json.dumps({'prompts': entries}, ensure_ascii=False, indent=1), encoding='utf-8')
    raw_path = out_dir / GEN_RAW_FILE
    try:
        parsed = engine.run(binary, 'gen', model_path, gen_prompts, raw_path, k=k, steps=steps,
                            chat=chat, threads=threads, ngl=ngl, timeout=timeout,
                            on_record=progress, cancel=cancel)
    except engine.EngineError as exc:
        raise RefpackError(str(exc)) from None
    hdr = parsed['header']
    if hdr['k'] != int(k):
        raise RefpackError(f"header k={hdr['k']} != requested {k}")
    if bool(hdr['chat']) != bool(chat):
        raise RefpackError(f"header chat={hdr['chat']} != requested {chat}")
    if len(parsed['prompts']) != len(entries):
        raise RefpackError(f"{len(parsed['prompts'])} prompts in output, {len(entries)} requested")
    for pi, (p, e) in enumerate(zip(parsed['prompts'], entries)):
        want = int(e.get('steps', steps))
        if p['nPositions'] != want:
            raise RefpackError(f"prompt {pi}: {p['nPositions']} positions, expected {want}")
        if p['chat'] != bool(chat):
            raise RefpackError(f'prompt {pi}: chat flag mismatch')

    gen_arrays = engine.positions_to_arrays(parsed)
    if not np.array_equal(gen_arrays['token'], gen_arrays['topk_ids'][:, 0]):
        raise RefpackError('gen output: emitted token is not the top-1 token')
    if not np.all(np.diff(gen_arrays['margin']) == np.diff(gen_arrays['margin'])):  # NaN guard
        raise RefpackError('gen output: non-finite margins')

    prompt_tokens = [list(map(int, p['promptIds'])) for p in parsed['prompts']]
    arrays = gen_arrays
    if reference_logits == 'force':
        gen_tokens = []
        for pi in range(len(entries)):
            toks = [int(pos['token']) for pos in parsed['positions'] if pos['prompt'] == pi]
            if len(toks) != parsed['prompts'][pi]['nPositions']:
                raise RefpackError(f'prompt {pi}: {len(toks)} gen tokens, prompt line says '
                                   f"{parsed['prompts'][pi]['nPositions']}")
            gen_tokens.append(toks)
        force_prompts = out_dir / FORCE_PROMPTS_FILE
        force_prompts.write_text(json.dumps({'prompts': [
            {'id': entries[i]['id'], 'prompt_ids': prompt_tokens[i], 'reference': gen_tokens[i]}
            for i in range(len(entries))]}, ensure_ascii=False), encoding='utf-8')
        raw_path = out_dir / FORCE_RAW_FILE
        try:
            forced = engine.run(binary, 'force', model_path, force_prompts, raw_path, k=k,
                                chat=False, threads=threads, ngl=ngl, timeout=timeout,
                                on_record=progress, cancel=cancel)
        except engine.EngineError as exc:
            raise RefpackError(str(exc)) from None
        if len(forced['prompts']) != len(entries):
            raise RefpackError(f"{len(forced['prompts'])} prompts in force output, {len(entries)} requested")
        for pi, p in enumerate(forced['prompts']):
            if p['promptIds'] != prompt_tokens[pi]:
                raise RefpackError(f'prompt {pi}: force run tokenized the prompt differently from gen')
            if p['nPositions'] != len(gen_tokens[pi]):
                raise RefpackError(f'prompt {pi}: force run scored {p["nPositions"]} positions, '
                                   f'gen emitted {len(gen_tokens[pi])}')
        arrays = engine.positions_to_arrays(forced)
        if not np.array_equal(arrays['token'], gen_arrays['token']):
            raise RefpackError('force run tokens differ from the gen tokens')
        if (not np.array_equal(arrays['prompt_index'], gen_arrays['prompt_index'])
                or not np.array_equal(arrays['pos'], gen_arrays['pos'])):
            raise RefpackError('force run position layout differs from the gen layout')

    offsets = np.cumsum([0] + [len(t) for t in prompt_tokens]).astype(np.int32)
    flat = np.asarray([t for toks in prompt_tokens for t in toks], dtype=np.int32)
    labels = np.asarray([e['id'] for e in entries])
    steps_arr = np.asarray([p['nPositions'] for p in parsed['prompts']], dtype=np.int32)
    np.savez(out_dir / DATA_FILE,
             prompt_labels=labels, prompt_tokens=flat, prompt_offsets=offsets, prompt_steps=steps_arr,
             prompt_index=arrays['prompt_index'], pos=arrays['pos'], token=arrays['token'],
             lse=arrays['lse'], margin=arrays['margin'], topk_ids=arrays['topk_ids'],
             topk_logprobs=arrays['topk_logprobs'])

    try:
        prov = engine.provenance(hdr, hdr['threads'], engine.parse_ngl(ngl), llama_repo=llama_repo,
                                 build_dir=build_dir, gpu=gpu)
    except engine.EngineError as exc:
        raise RefpackError(str(exc)) from None
    manifest = {
        'format': REFPACK_FORMAT,
        'tool': {'name': 'qc_logits', 'version': hdr['tool']},
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': {'path': str(model_path).replace('\\', '/'), 'sha256': model['sha256'],
                  'bytes': model['bytes'], 'role': 'reference', 'kind': model['kind'],
                  **({'assets': model['assets']} if model.get('assets') else {})},
        'workload': {
            'promptsFile': str(prompts_path).replace('\\', '/'),
            'promptsSha256': prompts_hash(entries, chat, k, steps),
            'promptCount': len(entries),
            'steps': int(steps),
            'chat': bool(chat),
            'k': int(k),
            'positions': int(arrays['token'].size),
            'promptLabels': [e['id'] for e in entries],
            'referenceLogits': reference_logits,
        },
        'engine': prov,
        'nVocab': hdr['n_vocab'],
        'chatTemplate': bool(hdr.get('chat_template', False)),
        'data': {'file': DATA_FILE, 'sha256': sha256_file(out_dir / DATA_FILE)},
    }
    if timing_out is not None:
        timing_out.update(parsed.get('timing') or {})
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    if emitter is not None:
        emitter.emit('stage', status='done', done=progress.done, total=progress.total,
                     elapsed=round(time.monotonic() - t0, 3), **where)
    return manifest


def load_gen_output(pack_dir, *, k=None):
    """Read a pack's gen request and raw output -> (prompt entries, parsed gen output)."""
    pack_dir = Path(pack_dir)
    ppath = pack_dir / GEN_PROMPTS_FILE
    rpath = pack_dir / GEN_RAW_FILE
    try:
        spec = json.loads(ppath.read_text(encoding='utf-8'))
        text = rpath.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RefpackError(f'cannot read gen output in {pack_dir}: {exc}') from None
    entries = spec.get('prompts') if isinstance(spec, dict) else None
    if not isinstance(entries, list) or not entries:
        raise RefpackError(f'{ppath}: expected a non-empty "prompts" list')
    try:
        parsed = engine.parse_jsonl(text, expect_mode='gen', k=k)
    except engine.EngineError as exc:
        raise RefpackError(f'{rpath}: {exc}') from None
    if len(parsed['prompts']) != len(entries):
        raise RefpackError(f"{len(parsed['prompts'])} prompts in gen output, "
                           f'{len(entries)} in {GEN_PROMPTS_FILE}')
    return entries, parsed


def load_refpack(pack_dir):
    """Load and verify a reference pack -> (manifest, arrays dict). Fail closed."""
    pack_dir = Path(pack_dir)
    mpath = pack_dir / MANIFEST_FILE
    if not mpath.exists():
        raise RefpackError(f'no {MANIFEST_FILE} in {pack_dir}')
    try:
        manifest = json.loads(mpath.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise RefpackError(f'cannot read {mpath}: {exc}') from None
    if not isinstance(manifest, dict) or manifest.get('format') != REFPACK_FORMAT:
        raise RefpackError(f'{mpath}: unsupported format {manifest.get("format") if isinstance(manifest, dict) else None!r}')
    for key in ('tool', 'model', 'workload', 'engine', 'data'):
        if key not in manifest:
            raise RefpackError(f'{mpath}: missing section {key!r}')
    for section, keys in (('model', ('sha256',)), ('workload', ('promptsSha256', 'k', 'promptCount')),
                          ('engine', ('llamaCommit', 'backend', 'threads')), ('data', ('file', 'sha256'))):
        for key in keys:
            if key not in manifest[section]:
                raise RefpackError(f'{mpath}: missing {section}.{key}')
    data_path = pack_dir / manifest['data']['file']
    if not data_path.exists():
        raise RefpackError(f'data file missing: {data_path}')
    actual = sha256_file(data_path)
    if actual != manifest['data']['sha256']:
        raise RefpackError(f'{data_path}: sha256 {actual} does not match manifest {manifest["data"]["sha256"]}')
    with np.load(data_path, allow_pickle=False) as npz:
        missing = [a for a in REQUIRED_ARRAYS if a not in npz.files]
        if missing:
            raise RefpackError(f'{data_path}: missing arrays {missing}')
        arrays = {a: npz[a] for a in npz.files}
    n = arrays['token'].size
    if arrays['topk_ids'].ndim != 2 or arrays['topk_ids'].shape != arrays['topk_logprobs'].shape:
        raise RefpackError(f'{data_path}: topk_ids/topk_logprobs shapes differ')
    if arrays['topk_ids'].shape[0] != n or arrays['topk_ids'].shape[1] != manifest['workload']['k']:
        raise RefpackError(f'{data_path}: top-k shape {arrays["topk_ids"].shape} does not match '
                           f'{n} positions and k={manifest["workload"]["k"]}')
    if n != manifest['workload'].get('positions', n):
        raise RefpackError(f'{data_path}: {n} positions, manifest says {manifest["workload"]["positions"]}')
    if arrays['prompt_labels'].size != manifest['workload']['promptCount']:
        raise RefpackError(f'{data_path}: {arrays["prompt_labels"].size} prompt labels, '
                           f'manifest says {manifest["workload"]["promptCount"]}')
    # gen-derived packs store the emitted (top-1) token; force-derived packs store the
    # reference token, which may differ from the force pass's own top-1 at a near-tie
    if manifest['workload'].get('referenceLogits', 'gen') != 'force':
        if not np.array_equal(arrays['token'], arrays['topk_ids'][:, 0]):
            raise RefpackError(f'{data_path}: stored token is not the top-1 token')
    if int(arrays['prompt_index'].max(initial=-1)) >= arrays['prompt_labels'].size:
        raise RefpackError(f'{data_path}: prompt_index out of range')
    return manifest, arrays

"""Browser demo export (phase 7): reference data, device columns, live cases, golden fixtures.

export_web() reads a BF16 reference pack, the Q4_K_M / QAD-Q4_0 teacher-forced
runs on CUDA and CPU, the recorded outcomes and the workloads, and writes one
compact JSON for the web viewer (`quantcheck-webcheck/1`). build_golden() writes
the parity fixtures for the TypeScript port (`quantcheck-webcheck-golden/1`)
with the exact outputs of quantcheck.metrics and quantcheck.checks.

The WebGPU runtime, GGUFs and ONNX files are never vendored: the browser imports
the runtime from its pinned Hugging Face URL at run time (RUNTIME below).

Fail closed: any hash/shape/token mismatch, a missing column or case, a
log-probability outside the int16 encoding range, or an output over
MAX_WEBCHECK_BYTES raises ExportError before anything is written.

Compact encodings (decoded by web-viewer/src/lib/webcheck.ts):
  ids          base64 of LEB128 unsigned varints, positions in prompt order
  ref logprobs base64 of little-endian float32, one per top-k id
  dev logprobs base64 of little-endian int16, round(lp * 1000) nats
  floats       base64 of little-endian float32 (lse, margin, kld)
"""
import base64
import json
import math
import struct
import time
from pathlib import Path

import numpy as np

from . import checks, config as qconfig, detok, engine, metrics, outcomes, refpack, scorer

WEBCHECK_FORMAT = 'quantcheck-webcheck/1'
GOLDEN_FORMAT = 'quantcheck-webcheck-golden/1'
MAX_WEBCHECK_BYTES = 1_500_000
LOGPROB_SCALE = 1000          # int16 device logprobs: 1e-3 nats
LOGPROB_LIMIT = 32767 / LOGPROB_SCALE
COLUMNS = (('Q4_K_M', 'cuda'), ('Q4_K_M', 'cpu'), ('QAD-Q4_0', 'cuda'), ('QAD-Q4_0', 'cpu'))
CASE_QUANTS = ('Q4_K_M', 'Q3_K_M')
# 4 live cases: 3 json-extract/tool-calls passes (Q4_K_M diverges from BF16 on
# weather-06/wiki-02) and the only recorded json-extract/tool-calls regression,
# which is Q3_K_M's tool call alarm-08 (Q4_K_M has no regression in those two
# presets: all 15 of its regressions are qa-exact).
DEFAULT_CASES = (
    ('json-extract', 'product-04'),
    ('tool-calls', 'weather-06'),
    ('tool-calls', 'wiki-02'),
    ('tool-calls', 'alarm-08'),
)
CASE_NOTES = {
    'alarm-08': 'recorded regression is Q3_K_M (tool call argument); Q4_K_M output is identical to BF16 and passes',
    'weather-06': 'Q4_K_M token stream differs from BF16 but both pass the tool-call check',
    'wiki-02': 'Q4_K_M token stream differs from BF16 but both pass the tool-call check',
    'product-04': 'Q4_K_M output is identical to BF16; Q3_K_M diverges in tokens and still passes',
}
FLIP_CODES = {'agree': '0', 'near_tie': '1', 'confident': '2'}
RUNTIME = {
    'route': 'A',
    'name': 'LFM3-1.7B WebGPU GGUF runtime (Hugging Face Space webml-community/LFM3-1.7B-WebGPU-Pi)',
    'space': 'https://huggingface.co/spaces/webml-community/LFM3-1.7B-WebGPU-Pi',
    'spaceSha': '3ad7ce876d3272d4b3496ad7dd06da5e7e334f2c',
    'runtimeUrl': ('https://huggingface.co/spaces/webml-community/LFM3-1.7B-WebGPU-Pi/resolve/'
                   '3ad7ce876d3272d4b3496ad7dd06da5e7e334f2c/dist/runtime/Lfm3ForCausalLM.js'),
    'runtimeFile': 'Lfm3ForCausalLM.js',
    'modelRepo': 'LiquidAI/LFM3-1.7B-GGUF',
    'modelRevision': 'cd0c74c575b5c416f3011b5b4c298077f26ca8c2',
    'browserQuants': ['QAD-Q4_0', 'Q4_K_M'],
    'kernels': 'Q4_K_M and QAD-Q4_0 only; BF16 does not run in the browser, the reference is this export',
    'license': ('the runtime bundle carries no license file of its own; the Space NOTICE states the '
                'interface is Apache-2.0 and the library includes HF tokenization and Jinja. '
                'Not vendored: imported from runtimeUrl at run time.'),
}


class ExportError(RuntimeError):
    """The browser export inputs are inconsistent or the output is over budget."""


# ---------------------------------------------------------------- encodings

def encode_ids(ids):
    """Flattened token ids -> base64 of LEB128 unsigned varints."""
    out = bytearray()
    for tid in ids:
        if isinstance(tid, bool) or not isinstance(tid, (int, np.integer)) or int(tid) < 0:
            raise ExportError(f'token id must be a non-negative integer, got {tid!r}')
        n = int(tid)
        while n >= 0x80:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        out.append(n)
    return base64.b64encode(bytes(out)).decode('ascii')


def encode_logprobs_i16(values):
    """Log-probabilities -> base64 of little-endian int16, scale LOGPROB_SCALE."""
    buf = bytearray()
    for v in values:
        f = float(v)
        if not math.isfinite(f):
            raise ExportError(f'non-finite log-probability {v!r}')
        q = int(round(f * LOGPROB_SCALE))
        if not -32768 <= q <= 32767:
            raise ExportError(f'log-probability {f} outside the int16 encoding range +/-{LOGPROB_LIMIT}')
        buf += struct.pack('<h', q)
    return base64.b64encode(bytes(buf)).decode('ascii')


def encode_f32(values):
    """Finite numbers -> base64 of little-endian float32."""
    buf = bytearray()
    for v in values:
        f = float(v)
        if not math.isfinite(f):
            raise ExportError(f'non-finite number {v!r}')
        try:
            buf += struct.pack('<f', f)
        except OverflowError:
            raise ExportError(f'number {f} does not fit in float32') from None
    return base64.b64encode(bytes(buf)).decode('ascii')


# ---------------------------------------------------------------- inputs

def _read_json(path, what):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f'cannot read {what} {path}: {exc}') from None


def _prompt_slices(arrays, labels):
    """[(prompt index, row indices)] in prompt order; positions must be 0..n-1."""
    slices = []
    n_prompts = int(arrays['prompt_labels'].size)
    for pi in range(n_prompts):
        rows = np.flatnonzero(arrays['prompt_index'] == pi)
        if rows.size == 0:
            raise ExportError(f'prompt {labels[pi]}: no stored positions')
        pos = arrays['pos'][rows]
        if not np.array_equal(pos, np.arange(rows.size, dtype=pos.dtype)):
            raise ExportError(f'prompt {labels[pi]}: positions are not 0..{rows.size - 1}')
        slices.append((pi, rows))
    if sum(r.size for _, r in slices) != arrays['token'].size:
        raise ExportError('stored positions do not belong to any prompt')
    return slices


def _load_force(path, manifest, data):
    """Parse and verify one force run against the reference pack -> arrays."""
    p = Path(path)
    try:
        text = p.read_text(encoding='utf-8')
    except OSError as exc:
        raise ExportError(f'cannot read force output {p}: {exc}') from None
    try:
        parsed = engine.parse_jsonl(text, expect_mode='force')
        q = scorer.verify_force(manifest, data, parsed)
    except (engine.EngineError, scorer.ScorerError) as exc:
        raise ExportError(f'{p}: {exc}') from None
    hdr = parsed['header']
    prov = {'backend': hdr['backend'], 'nGpuLayers': hdr['n_gpu_layers'], 'threads': hdr['threads'],
            'device': hdr['device'], 'mode': hdr['mode'], 'tool': hdr['tool']}
    return q, prov


def _column(q, ref_arrays, margin_threshold, labels, prov, quant_meta, llama_commit):
    """One device column: arrays for the browser plus the metrics.py summary."""
    ref_ids = np.asarray(ref_arrays['topk_ids'], dtype=np.int64)
    ref_lps = np.asarray(ref_arrays['topk_logprobs'], dtype=np.float64)
    q_ids = np.asarray(q['topk_ids'], dtype=np.int64)
    q_lps = np.asarray(q['topk_logprobs'], dtype=np.float64)
    margins = np.asarray(ref_arrays['margin'], dtype=np.float64)
    n = int(ref_ids.shape[0])
    kld = [float(metrics.position_kld(ref_ids[i], ref_lps[i], q_ids[i], q_lps[i])) for i in range(n)]
    codes = []
    for i in range(n):
        if int(ref_ids[i, 0]) == int(q_ids[i, 0]):
            codes.append(FLIP_CODES['agree'])
        else:
            codes.append(FLIP_CODES[metrics.flip_class(margins[i], margin_threshold)])
    ref_slice = {key: ref_arrays[key] for key in ('token', 'topk_ids', 'topk_logprobs', 'margin',
                                                  'prompt_index', 'pos')}
    try:
        full = metrics.compute(ref_slice, q, margin_threshold=margin_threshold, prompt_labels=labels)
    except (ValueError, KeyError) as exc:
        raise ExportError(f'metrics failed for {quant_meta.get("name", "?")}: {exc}') from None
    summary = {
        'positions': full['positions'],
        'top1Agreement': full['top1Agreement'],
        'kld': full['kld'],
        'flips': {key: full['flips'][key] for key in
                  ('total', 'nearTie', 'confident', 'nearTieRate', 'confidentRateOfPositions')},
        'meanRefLogprob': full['meanRefLogprob'],
        'perPrompt': [{'label': p['label'], 'positions': p['positions'],
                       'top1Agreement': p['top1Agreement'], 'meanKld': p['meanKld'],
                       'maxKld': p['maxKld'], 'flips': p['flips'], 'firstFlip': p['firstFlip']}
                      for p in full['perPrompt']],
    }
    return {
        'quant': quant_meta,
        'engine': dict(prov, llamaCommit=llama_commit),
        'top1': [int(x) for x in q_ids[:, 0]],
        'topkIds': encode_ids([int(x) for x in q_ids.reshape(-1)]),
        'topkLogprobs': encode_logprobs_i16(q_lps.reshape(-1)),
        'kld': encode_f32(kld),
        'flip': ''.join(codes),
        'summary': summary,
    }


def _raw_gen(path):
    """Parse one raw gen JSONL -> ({case id: {'promptIds','tokens','text','margins'}}, header)."""
    p = Path(path)
    try:
        text = p.read_text(encoding='utf-8')
    except OSError as exc:
        raise ExportError(f'cannot read gen output {p}: {exc}') from None
    try:
        parsed = engine.parse_jsonl(text, expect_mode='gen')
    except engine.EngineError as exc:
        raise ExportError(f'{p}: {exc}') from None
    out = {}
    for j, pr in enumerate(parsed['prompts']):
        if j not in parsed['texts']:
            raise ExportError(f'{p}: gen_text missing for prompt {j}')
        rows = [x for x in parsed['positions'] if x['prompt'] == j]
        tokens = [int(x['token']) for x in rows]
        if len(tokens) != pr['nPositions']:
            raise ExportError(f"{p}: case {pr['id']}: {len(tokens)} tokens, prompt says {pr['nPositions']}")
        out[pr['id']] = {'promptIds': [int(t) for t in pr['promptIds']], 'tokens': tokens,
                         'text': parsed['texts'][j], 'margins': [float(x['margin']) for x in rows]}
    return out, parsed['header']


def _find_gen_file(run_dir, preset, quant):
    """Raw gen JSONL of a preset/quant -> (path, kind); chat cases are rendered prompts."""
    work = Path(run_dir) / 'work'
    for kind in ('chat', 'raw'):
        candidate = work / f'gen-{preset}-{quant}' / f'gen.{kind}.jsonl'
        if candidate.is_file():
            return candidate, kind
    raise ExportError(f'raw gen output missing for {preset} {quant}: {work / f"gen-{preset}-{quant}"}')


def _build_cases(run_dir, workloads_paths, outcomes_doc, vocab, case_ids):
    """Live outcome cases from the recorded outcomes + raw gen JSONL."""
    workloads_by_stem = {}
    for w in workloads_paths:
        cases = {}
        for line_no, line in enumerate(Path(w).read_text(encoding='utf-8').splitlines(), 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            cases[obj['id']] = obj
        workloads_by_stem[Path(w).stem] = (str(w).replace('\\', '/'), cases)
    presets = {Path(p['file']).stem: p for p in outcomes_doc.get('presets', [])}
    out = []
    for preset, case_id in case_ids:
        if preset not in presets:
            raise ExportError(f'outcomes have no preset {preset!r}')
        if preset not in workloads_by_stem:
            raise ExportError(f'workload for preset {preset!r} was not given')
        wl_path, wl_cases = workloads_by_stem[preset]
        if case_id not in wl_cases:
            raise ExportError(f'workload {wl_path} has no case {case_id!r}')
        case = wl_cases[case_id]
        preset_row = presets[preset]
        recorded = {}
        for quant, qdoc in preset_row['quants'].items():
            row = next((r for r in qdoc['cases'] if r['id'] == case_id), None)
            if row is None:
                raise ExportError(f'outcomes preset {preset} quant {quant} lacks case {case_id}')
            recorded[quant] = row
        ref_path, kind = _find_gen_file(run_dir, preset, 'BF16')
        ref_gen, ref_hdr = _raw_gen(ref_path)
        if case_id not in ref_gen:
            raise ExportError(f'{preset} BF16 raw output lacks case {case_id}')
        ref = ref_gen[case_id]
        check_spec = checks.validate_spec(case['check'])
        try:
            ref_res = checks.evaluate(check_spec, outcomes.answer_text(ref['text']))
        except checks.ChecksError as exc:
            raise ExportError(f'case {case_id}: {exc}') from None
        ref_passed = bool(ref_res['passed'])
        if not ref_passed:
            raise ExportError(f'case {case_id}: BF16 reference does not pass its own check')
        ref_row = next((r for r in preset_row.get('reference', {}).get('cases', [])
                        if r['id'] == case_id), None)
        if ref_row is None:
            raise ExportError(f'outcomes reference list lacks case {case_id}')
        if bool(ref_row['passed']) != ref_passed or ref_row['reason'] != ref_res['reason']:
            raise ExportError(f'case {case_id}: BF16 check result differs from outcomes.json')
        quants = {}
        for quant in CASE_QUANTS:
            gen, hdr = _raw_gen(_find_gen_file(run_dir, preset, quant)[0])
            if case_id not in gen:
                raise ExportError(f'{preset} {quant} raw output lacks case {case_id}')
            q_out = gen[case_id]
            if q_out['promptIds'] != ref['promptIds']:
                raise ExportError(f'case {case_id}: {quant} tokenized the prompt differently from BF16')
            if hdr['n_vocab'] != ref_hdr['n_vocab']:
                raise ExportError(f'case {case_id}: {quant} n_vocab differs from BF16')
            q_res = checks.evaluate(check_spec, outcomes.answer_text(q_out['text']))
            div = outcomes.first_divergence(ref['tokens'], q_out['tokens'])
            cls = outcomes.classify_outcome(ref_passed, bool(q_res['passed']))
            row = recorded.get(quant)
            if row is not None:
                if row['class'] != cls:
                    raise ExportError(f'case {case_id} {quant}: class {cls} != recorded {row["class"]}')
                if row['firstDivergence'] != div['position'] or row['kind'] != div['kind']:
                    raise ExportError(f'case {case_id} {quant}: first divergence differs from outcomes.json')
            ref_margin = None
            if div['kind'] == 'token' and div['position'] < len(ref['margins']):
                ref_margin = ref['margins'][div['position']]
            quants[quant] = {'text': q_out['text'], 'tokens': q_out['tokens'],
                             'answer': outcomes.answer_text(q_out['text']),
                             'passed': bool(q_res['passed']), 'reason': q_res['reason'],
                             'class': cls, 'firstDivergence': div, 'refMargin': ref_margin,
                             'backend': hdr['backend'], 'nGpuLayers': hdr['n_gpu_layers']}
        out.append({
            'preset': preset,
            'workload': wl_path,
            'id': case_id,
            'kind': kind,
            'maxTokens': int(case['max_tokens']),
            'check': check_spec,
            'promptIds': ref['promptIds'],
            'promptText': detok.decode(vocab, ref['promptIds']),
            'ref': {'text': ref['text'], 'tokens': ref['tokens'],
                    'answer': outcomes.answer_text(ref['text']), 'passed': ref_passed,
                    'reason': ref_res['reason']},
            'quants': quants,
            'note': CASE_NOTES.get(case_id, ''),
        })
    return out


# ---------------------------------------------------------------- export

def export_web(*, refpack_dir, models_path, config_path, run_dir, workloads,
               forces, out_path, vocab=None, case_ids=DEFAULT_CASES, gpu=None):
    """Write the browser demo JSON. `forces` maps (quant, backend) -> force JSONL path."""
    try:
        manifest, data = refpack.load_refpack(refpack_dir)
    except refpack.RefpackError as exc:
        raise ExportError(f'reference pack: {exc}') from None
    refpack_dir = Path(refpack_dir)
    manifest_sha = refpack.sha256_file(refpack_dir / refpack.MANIFEST_FILE)
    try:
        cfg = qconfig.load_config(config_path)
    except qconfig.ConfigError as exc:
        raise ExportError(f'thresholds: {exc}') from None
    models = _read_json(models_path, 'models manifest')
    if not isinstance(models, dict) or not isinstance(models.get('quants'), dict):
        raise ExportError(f'{models_path}: expected a manifest with a "quants" object')
    if vocab is None:
        try:
            vocab = detok.load_vocab(manifest['model']['path'])
        except detok.DetokError as exc:
            raise ExportError(str(exc)) from None
    labels = [str(x) for x in data['prompt_labels']]
    if labels != list(manifest['workload'].get('promptLabels') or labels):
        raise ExportError('prompt labels differ between data.npz and the manifest')
    k = int(manifest['workload']['k'])
    if k < 2:
        raise ExportError(f'reference pack k={k}: need at least 2')
    slices = _prompt_slices(data, labels)
    margin_threshold = cfg['marginThreshold']

    gen_header = _raw_gen(refpack_dir / refpack.GEN_RAW_FILE)[1]
    bos_included = not bool(gen_header.get('no_bos', False))
    chat_applied = bool(manifest['workload']['chat'])
    if bool(gen_header.get('chat', chat_applied)) != chat_applied:
        raise ExportError('reference gen header chat flag differs from the manifest')

    ref_ids = np.asarray(data['topk_ids'], dtype=np.int64)
    ref_lps = np.asarray(data['topk_logprobs'], dtype=np.float64)
    ref_margins = np.asarray(data['margin'], dtype=np.float64)
    ref_tokens = np.asarray(data['token'], dtype=np.int64)
    prompts = []
    for pi, rows in slices:
        pids = [int(t) for t in data['prompt_tokens'][
            int(data['prompt_offsets'][pi]):int(data['prompt_offsets'][pi + 1])]]
        rtoks = [int(t) for t in ref_tokens[rows]]
        prompts.append({
            'label': labels[pi],
            'promptIds': pids,
            'promptText': detok.decode(vocab, pids),
            'refTokens': rtoks,
            'refText': detok.decode(vocab, rtoks),
            'refTokenText': [detok.decode(vocab, [t]) for t in rtoks],
            'positions': {
                'topkIds': encode_ids([int(x) for x in ref_ids[rows].reshape(-1)]),
                'topkLogprobs': encode_f32(ref_lps[rows].reshape(-1)),
                'lse': encode_f32(data['lse'][rows]),
                'margin': encode_f32(ref_margins[rows]),
            },
        })

    llama_commit = manifest['engine']['llamaCommit']
    devices = {}
    display_ids = set(int(t) for t in ref_tokens)
    for quant, backend in COLUMNS:
        key = f'{quant}:{backend}'
        if (quant, backend) not in forces:
            raise ExportError(f'missing force run for {key}')
        qmeta = models['quants'].get(quant)
        if not isinstance(qmeta, dict) or 'sha256' not in qmeta:
            raise ExportError(f'models manifest lacks quant {quant!r}')
        q, prov = _load_force(forces[(quant, backend)], manifest, data)
        q_ids = np.asarray(q['topk_ids'], dtype=np.int64)
        display_ids.update(int(x) for x in q_ids[:, 0])
        display_ids.update(int(x) for x in ref_ids[:, 0])
        if k >= 2:
            display_ids.update(int(x) for x in ref_ids[:, 1])
        column = _column(q, data, margin_threshold, labels, prov,
                         {'name': quant, 'file': qmeta.get('file'), 'sha256': qmeta['sha256'],
                          'bytes': qmeta.get('bytes'), 'source': qmeta.get('source'),
                          'revision': qmeta.get('revision')}, llama_commit)
        devices.setdefault(quant, {})[backend] = column

    token_text = {}
    for tid in sorted(display_ids):
        try:
            token_text[str(tid)] = detok.decode(vocab, [tid])
        except detok.DetokError as exc:
            raise ExportError(str(exc)) from None

    outcomes_doc = _read_json(Path(run_dir) / 'outcomes.json', 'outcomes')
    cases = _build_cases(run_dir, workloads, outcomes_doc, vocab, case_ids)

    info = gpu if gpu is not None else engine.gpu_info()
    doc = {
        'format': WEBCHECK_FORMAT,
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'runtime': dict(RUNTIME, browserModels={
            q: {'file': models['quants'][q].get('file'), 'sha256': models['quants'][q].get('sha256'),
                'bytes': models['quants'][q].get('bytes'), 'revision': models['quants'][q].get('revision')}
            for q in RUNTIME['browserQuants'] if q in models['quants']}),
        'provenance': {
            'refpack': {
                'manifestSha256': manifest_sha,
                'dataSha256': manifest['data']['sha256'],
                'promptsSha256': manifest['workload']['promptsSha256'],
                'promptsFile': manifest['workload'].get('promptsFile'),
                'weightsSha256': manifest['model']['sha256'],
                'weightsPath': manifest['model']['path'],
                'weightsBytes': manifest['model'].get('bytes'),
                'llamaCommit': llama_commit,
                'buildFlags': manifest['engine'].get('buildFlags', {}),
                'backend': manifest['engine']['backend'],
                'nGpuLayers': manifest['engine'].get('n_gpu_layers'),
                'threads': manifest['engine']['threads'],
                'gpu': manifest['engine'].get('gpu'),
                'driver': manifest['engine'].get('driver'),
                'referenceLogits': manifest['workload'].get('referenceLogits', 'gen'),
            },
            'host': {'gpu': (info or {}).get('name'), 'driver': (info or {}).get('driver')},
            'outcomes': {
                'file': str((Path(run_dir) / 'outcomes.json')).replace('\\', '/'),
                'promptsSha256': {Path(p['file']).stem: p.get('promptsSha256')
                                  for p in outcomes_doc.get('presets', [])},
                'llamaCommit': outcomes_doc.get('llamaCommit'),
            },
        },
        'thresholds': {
            'source': cfg.get('source'),
            'marginThreshold': cfg['marginThreshold'],
            'maxKld': cfg['maxKld'],
            'maxConfidentFlipRate': cfg['maxConfidentFlipRate'],
            'maxOutcomeRegressions': cfg['maxOutcomeRegressions'],
            'requireTemplateMatch': cfg.get('requireTemplateMatch', False),
        },
        'scoring': {
            'k': k,
            'steps': int(manifest['workload']['steps']),
            'positions': int(ref_tokens.size),
            'nVocab': manifest.get('nVocab'),
            'chatTemplateApplied': chat_applied,
            'bosIncluded': bos_included,
            'referenceLogits': manifest['workload'].get('referenceLogits', 'gen'),
            'kldMethod': metrics.KLD_METHOD,
            'flipClasses': {'agree': 0, 'near_tie': 1, 'confident': 2},
            'encoding': {
                'ids': 'base64 LEB128 unsigned varints, positions in prompt order',
                'refLogprobs': 'base64 float32 LE, one per top-k id',
                'devLogprobs': f'base64 int16 LE, round(lp * {LOGPROB_SCALE}) nats',
                'floats': 'base64 float32 LE (lse, margin, kld)',
            },
            'precision': ('device column kld/summary come from metrics.py on the full-precision '
                          'runs; stored arrays are display/parity (ids exact, ref logprobs float32, '
                          'device logprobs 1e-3 nats, kld float32)'),
        },
        'tokenText': token_text,
        'prompts': prompts,
        'devices': devices,
        'cases': cases,
    }
    blob = json.dumps(doc, separators=(',', ':'), ensure_ascii=False)
    if len(blob.encode('utf-8')) > MAX_WEBCHECK_BYTES:
        raise ExportError(f'export is {len(blob.encode("utf-8"))} bytes, over the '
                          f'{MAX_WEBCHECK_BYTES}-byte budget')
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(blob + '\n', encoding='utf-8')
    return doc


# ---------------------------------------------------------------- golden fixtures

def _expected_checks(spec, output):
    return checks.evaluate(spec, output)


def build_golden(*, refpack_dir, forces, config_path, cases, out_path):
    """Parity fixtures: exact metrics.py and checks.py outputs for the TS port."""
    try:
        manifest, data = refpack.load_refpack(refpack_dir)
    except refpack.RefpackError as exc:
        raise ExportError(f'reference pack: {exc}') from None
    try:
        cfg = qconfig.load_config(config_path)
    except qconfig.ConfigError as exc:
        raise ExportError(f'thresholds: {exc}') from None
    thr = cfg['marginThreshold']
    labels = [str(x) for x in data['prompt_labels']]

    flip_cases = []
    for m in (0.0, 0.1, 0.5, thr - 1e-6, thr, thr + 1e-6, 1.0, 5.0, 16.854):
        flip_cases.append({'refMargin': float(m), 'threshold': thr,
                           'expected': metrics.flip_class(m, thr)})
    flip_cases.append({'refMargin': 0.5, 'threshold': metrics.DEFAULT_MARGIN_THRESHOLD,
                       'expected': metrics.flip_class(0.5, metrics.DEFAULT_MARGIN_THRESHOLD)})

    kld_cases = [
        {'name': 'synthetic exact k=2 identical',
         'refIds': [10, 20], 'refLogprobs': [-0.5, -1.5],
         'quantIds': [10, 20], 'quantLogprobs': [-0.5, -1.5],
         'expected': metrics.position_kld([10, 20], [-0.5, -1.5], [10, 20], [-0.5, -1.5])},
        {'name': 'synthetic swapped top-2 with lumped tail',
         'refIds': [10, 20], 'refLogprobs': [-0.5, -1.5],
         'quantIds': [20, 10], 'quantLogprobs': [-0.4, -1.2],
         'expected': metrics.position_kld([10, 20], [-0.5, -1.5], [20, 10], [-0.4, -1.2])},
        {'name': 'synthetic disjoint top-k (all mass in the tail bucket)',
         'refIds': [1, 2], 'refLogprobs': [-1.0, -2.0],
         'quantIds': [3, 4], 'quantLogprobs': [-0.2, -3.0],
         'expected': metrics.position_kld([1, 2], [-1.0, -2.0], [3, 4], [-0.2, -3.0])},
        {'name': 'synthetic quant top-k covers the whole mass (tail floor)',
         'refIds': [1, 2], 'refLogprobs': [-0.1, -2.5],
         'quantIds': [1], 'quantLogprobs': [0.0],
         'expected': metrics.position_kld([1, 2], [-0.1, -2.5], [1], [0.0])},
        {'name': 'synthetic partial overlap k=3',
         'refIds': [1, 2, 3], 'refLogprobs': [-0.6, -1.4, -2.0],
         'quantIds': [2, 3, 4], 'quantLogprobs': [-0.7, -1.3, -2.1],
         'expected': metrics.position_kld([1, 2, 3], [-0.6, -1.4, -2.0],
                                          [2, 3, 4], [-0.7, -1.3, -2.1])},
    ]

    ref_ids = np.asarray(data['topk_ids'], dtype=np.int64)
    ref_lps = np.asarray(data['topk_logprobs'], dtype=np.float64)
    q4 = None
    for (quant, backend), path in sorted(forces.items()):
        if quant == 'Q4_K_M' and backend == 'cuda':
            q4, _ = _load_force(path, manifest, data)
    if q4 is None:
        raise ExportError('golden fixtures need the Q4_K_M:cuda force run')
    q_ids = np.asarray(q4['topk_ids'], dtype=np.int64)
    q_lps = np.asarray(q4['topk_logprobs'], dtype=np.float64)
    n_pos = int(ref_ids.shape[0])
    for i in sorted(set(min(x, n_pos - 1) for x in (0, 1, 7, 63))):
        kld_cases.append({
            'name': f'real Q4_K_M cuda position {i}',
            'refIds': [int(x) for x in ref_ids[i]], 'refLogprobs': [float(x) for x in ref_lps[i]],
            'quantIds': [int(x) for x in q_ids[i]], 'quantLogprobs': [float(x) for x in q_lps[i]],
            'expected': metrics.position_kld(ref_ids[i], ref_lps[i], q_ids[i], q_lps[i]),
        })

    def _agg(name, ref, quant, margin_threshold, prompt_labels):
        full = metrics.compute(ref, quant, margin_threshold=margin_threshold,
                               prompt_labels=prompt_labels)
        return {'name': name, 'marginThreshold': float(margin_threshold),
                'promptLabels': list(prompt_labels),
                'ref': {key: _tolist(ref[key]) for key in
                        ('token', 'topk_ids', 'topk_logprobs', 'margin', 'prompt_index', 'pos')},
                'quant': {key: _tolist(quant[key]) for key in
                          ('token', 'topk_ids', 'topk_logprobs', 'margin', 'prompt_index', 'pos',
                           'ref_logprob', 'ref_rank')},
                'expected': full}

    syn_ref = {'token': [1, 2, 3, 4], 'topk_ids': [[1, 2], [2, 1], [3, 4], [5, 6]],
               'topk_logprobs': [[-0.2, -1.8], [-0.7, -0.8], [-0.1, -3.0], [-0.6, -0.8]],
               'margin': [1.6, 0.1, 2.9, 0.1], 'prompt_index': [0, 0, 1, 1], 'pos': [0, 1, 0, 1]}
    syn_quant = {'token': [1, 2, 3, 4], 'topk_ids': [[1, 2], [1, 2], [4, 3], [5, 7]],
                 'topk_logprobs': [[-0.3, -1.6], [-0.65, -0.75], [-0.4, -1.2], [-0.6, -0.9]],
                 'margin': [1.3, 0.1, 0.8, 0.4], 'prompt_index': [0, 0, 1, 1], 'pos': [0, 1, 0, 1],
                 'ref_logprob': [-0.3, -0.75, -0.4, -0.5], 'ref_rank': [1, 2, 2, 1]}
    aggregate_cases = [_agg('synthetic 4 positions, 2 prompts, k=2', syn_ref, syn_quant, thr,
                            ['p0', 'p1'])]

    p0_rows = int((np.asarray(data['prompt_index']) == 0).sum())
    rows = np.arange(min(8, p0_rows))
    ref_slice = {key: data[key][rows] for key in ('token', 'topk_ids', 'topk_logprobs', 'margin',
                                                  'prompt_index', 'pos')}
    q_slice = {key: q4[key][rows] for key in ('token', 'topk_ids', 'topk_logprobs', 'margin',
                                              'prompt_index', 'pos', 'ref_logprob', 'ref_rank')}
    aggregate_cases.append(_agg(f'real prompt {labels[0]} positions 0-{rows.size - 1}, Q4_K_M cuda',
                                ref_slice, q_slice, thr, [labels[0]]))

    check_cases = []
    json_schema_spec = {'type': 'json_schema', 'schema': {
        'type': 'object', 'required': ['name', 'count'],
        'properties': {'name': {'type': 'string', 'minLength': 1},
                       'count': {'type': 'integer', 'minimum': 0},
                       'tags': {'type': 'array', 'items': {'type': 'string'}}},
        'additionalProperties': False}}
    for name, output in (
            ('json valid', '{"name": "a", "count": 2}'),
            ('json valid with tags and fence', '```json\n{"name": "a", "count": 0, "tags": ["x"]}\n```'),
            ('json missing required', '{"name": "a"}'),
            ('json wrong type', '{"name": "a", "count": 2.5}'),
            ('json extra property', '{"name": "a", "count": 1, "extra": true}'),
            ('json below minimum', '{"name": "a", "count": -1}'),
            ('json not json', 'no json here')):
        check_cases.append({'name': name, 'spec': json_schema_spec, 'output': output,
                            'expected': _expected_checks(json_schema_spec, output)})

    tool_spec = {'type': 'tool_call', 'name': 'get_weather',
                 'arguments': {'city': 'Tokyo', 'unit': 'celsius'}}
    tool_ok = ('<tool_call>\n<function=get_weather>\n<parameter=unit>\ncelsius\n</parameter>\n'
               '<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>')
    for name, spec, output in (
            ('tool call reordered arguments', tool_spec, tool_ok),
            ('tool call wrong argument', tool_spec,
             tool_ok.replace('Tokyo', 'Osaka')),
            ('tool call wrong name', tool_spec, tool_ok.replace('get_weather', 'get_time')),
            ('tool call with text outside', tool_spec, 'Sure: ' + tool_ok),
            ('tool call two calls', tool_spec, tool_ok + '\n' + tool_ok),
            ('tool call none', tool_spec, 'I cannot help with that.')):
        check_cases.append({'name': name, 'spec': spec, 'output': output,
                            'expected': _expected_checks(spec, output)})

    for case in cases:
        spec = case['check']
        if spec['type'] not in ('json_schema', 'tool_call'):
            continue
        for side, output in [('ref', case['ref']['answer'])] + [
                (quant, q['answer']) for quant, q in sorted(case['quants'].items())]:
            check_cases.append({'name': f"live {case['preset']}/{case['id']} {side}",
                                'spec': spec, 'output': output,
                                'expected': _expected_checks(spec, output)})

    golden = {
        'format': GOLDEN_FORMAT,
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'kldMethod': metrics.KLD_METHOD,
        'floatTolerance': {'relative': 1e-9, 'absolute': 1e-12,
                           'note': 'compare floats with |got-want| <= abs + rel*|want|; '
                                   'ints, strings and booleans exactly'},
        'flipClass': {'defaultThreshold': metrics.DEFAULT_MARGIN_THRESHOLD, 'cases': flip_cases},
        'positionKld': {'tailZero': metrics.TAIL_ZERO, 'cases': kld_cases},
        'aggregate': {'cases': aggregate_cases},
        'checks': {'cases': check_cases},
    }
    blob = json.dumps(golden, separators=(',', ':'), ensure_ascii=False)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(blob + '\n', encoding='utf-8')
    return golden


def _tolist(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value

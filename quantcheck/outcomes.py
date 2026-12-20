"""Free generation and outcome checks (roadmap step 3).

generate() runs qc_logits gen mode (greedy, --stop-eog, --no-bos for rendered
chat prompts) on a model and returns per-case token ids + detokenized text.
compare() evaluates the case checks on the reference (BF16) output and on a
quant output, finds the first divergence position in the generated tokens and
classifies the outcome:

  unchanged_pass  ref passes, quant passes
  unchanged_fail  ref fails, quant fails
  regression      ref passes, quant fails
  improvement     ref fails, quant passes

With an events.Emitter generate() streams outcomes stage events (one progress
event per finished case) and compare() emits one case event per case; the
results are the same with or without events.
"""
import hashlib
import json
import os
import time
from pathlib import Path

from . import checks, engine, events, model_files, refpack, template

OUTCOME_CLASSES = ('unchanged_pass', 'unchanged_fail', 'regression', 'improvement')
GEN_CACHE_FORMAT = 'quantcheck-gen-cache/1'
GEN_CACHE_DIR = 'outcomes'


class OutcomesError(RuntimeError):
    """The generation run or its inputs do not line up with the workload."""


def first_divergence(ref_tokens, quant_tokens):
    """First position where two generated token sequences differ.

    -> {'position': int|None, 'kind': 'identical'|'token'|'length',
        'refToken': int|None, 'quantToken': int|None}
    'length' means one sequence is a prefix of the other (it stopped earlier);
    the position is the length of the shorter sequence."""
    if not isinstance(ref_tokens, list) or not isinstance(quant_tokens, list):
        raise OutcomesError('token sequences must be lists')
    n = min(len(ref_tokens), len(quant_tokens))
    for i in range(n):
        a, b = ref_tokens[i], quant_tokens[i]
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
            raise OutcomesError(f'token ids must be integers (position {i})')
        if a != b:
            return {'position': i, 'kind': 'token', 'refToken': a, 'quantToken': b}
    if len(ref_tokens) != len(quant_tokens):
        return {'position': n, 'kind': 'length', 'refToken': None, 'quantToken': None}
    return {'position': None, 'kind': 'identical', 'refToken': None, 'quantToken': None}


def classify_outcome(ref_passed, quant_passed):
    """(ref pass, quant pass) -> one of OUTCOME_CLASSES."""
    if not isinstance(ref_passed, bool) or not isinstance(quant_passed, bool):
        raise OutcomesError('outcomes must be booleans')
    if ref_passed and quant_passed:
        return 'unchanged_pass'
    if not ref_passed and not quant_passed:
        return 'unchanged_fail'
    if ref_passed:
        return 'regression'
    return 'improvement'


def answer_text(text):
    """Assistant content of a generated text: everything after the last </think>.

    LFM3 can emit reasoning before the answer; the chat template closes it with
    </think>, so the checked answer is the text after that marker (unchanged
    when the marker is absent)."""
    if not isinstance(text, str):
        raise OutcomesError('output text must be a string')
    idx = text.rfind('</think>')
    if idx >= 0:
        return text[idx + len('</think>'):]
    return text


def prepare_cases(template_info, cases):
    """Workload cases -> [{'id','kind','promptText','maxTokens','check'}]."""
    out = []
    for case in cases:
        try:
            kind, text = template.render_case(template_info, case)
        except template.TemplateError as exc:
            raise OutcomesError(f"case {case.get('id')}: {exc}") from None
        out.append({'id': case['id'], 'kind': kind, 'promptText': text,
                    'maxTokens': case['max_tokens'], 'check': case['check']})
    return out


def prompts_sha256(prepared):
    """sha256 of the rendered prompts and per-case steps (workload provenance)."""
    payload = [{'id': p['id'], 'kind': p['kind'], 'text': p['promptText'],
                'steps': p['maxTokens']} for p in prepared]
    blob = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def generate(model_path, prepared, workdir, *, binary=engine.DEFAULT_BIN, k=8, threads=8, ngl=99,
             timeout=None, emitter=None, label=None, preset=None, cache_dir=None):
    """Greedy generation for every prepared case -> {'cases', 'promptsSha256', 'raw'}.

    Chat cases are rendered text that already carries the template's BOS, so
    they run with --no-bos; raw prompt cases tokenize with the model's BOS.
    Both kinds stop at end-of-generation (--stop-eog). `emitter` (default None)
    gets outcomes stage events labelled `label` (default the file stem) and
    `preset`. With `cache_dir` the parsed generation is stored under
    <cache_dir>/outcomes/<key> (model sha256, prompts hash, k, threads,
    n_gpu_layers, stop_eog/no_bos, engine identity) and an identical later
    request reuses it without running the engine (the raw gen files are
    rewritten into `workdir`)."""
    if not prepared:
        raise OutcomesError('no cases to generate')
    model_path = Path(model_path)
    if not model_path.exists():
        raise OutcomesError(f'model not found: {model_path}')
    t0 = time.monotonic()
    progress = cancel = None
    where = None
    if emitter is not None:
        where = {'stage': 'outcomes', 'backend': events.backend_name(engine.parse_ngl(ngl)),
                 'quant': label or model_path.stem, 'preset': preset}
        emitter.emit('stage', status='start', done=0, total=len(prepared), **where)
        progress = events.PromptProgress(emitter, total=len(prepared), **where)
        cancel = emitter.cancel
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    psha = prompts_sha256(prepared)
    cache_file = None
    if cache_dir is not None:
        try:
            model = model_files.model_manifest(model_path, cache_dir=cache_dir)
        except model_files.ModelFilesError as exc:
            raise OutcomesError(str(exc)) from None
        key = generation_cache_key(model_sha256=model['sha256'], model_path=model_path,
                                   prompts_sha256=psha, k=k, threads=threads, ngl=ngl,
                                   engine_id=refpack.engine_identity(binary))
        cache_file = Path(cache_dir) / GEN_CACHE_DIR / f'{key}.json'
        cached = _read_generation_cache(cache_file, prepared, workdir, psha)
        if cached is not None:
            if emitter is not None:
                for done in range(1, len(prepared) + 1):
                    emitter.emit('stage', status='progress', done=done, total=len(prepared), **where)
                emitter.emit('stage', status='done', done=len(prepared), total=len(prepared),
                             elapsed=round(time.monotonic() - t0, 3), **where)
            print(f'outcomes: reused cached reference generation (key {key})', flush=True)
            return cached
    results = {}
    raw_files = []
    for kind, no_bos in (('raw', False), ('chat', True)):
        sel = [i for i, p in enumerate(prepared) if p['kind'] == kind]
        if not sel:
            continue
        prompts_path = workdir / f'prompts.{kind}.json'
        payload = {'prompts': [{'id': prepared[i]['id'], 'prompt': prepared[i]['promptText'],
                                'steps': prepared[i]['maxTokens']} for i in sel]}
        prompts_path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        raw_path = workdir / f'gen.{kind}.jsonl'
        try:
            parsed = engine.run(binary, 'gen', model_path, prompts_path, raw_path, k=k, chat=False,
                                no_bos=no_bos, stop_eog=True, threads=threads, ngl=ngl,
                                timeout=timeout, on_record=progress, cancel=cancel)
        except engine.EngineError as exc:
            raise OutcomesError(str(exc)) from None
        if len(parsed['prompts']) != len(sel):
            raise OutcomesError(f'{len(parsed["prompts"])} prompts generated, {len(sel)} requested')
        for j, i in enumerate(sel):
            p = parsed['prompts'][j]
            if p['id'] != prepared[i]['id']:
                raise OutcomesError(f"prompt {j}: id {p['id']!r} != {prepared[i]['id']!r}")
            if p['nPositions'] > prepared[i]['maxTokens']:
                raise OutcomesError(f"case {p['id']}: {p['nPositions']} positions > max_tokens")
            tokens = [pos['token'] for pos in parsed['positions'] if pos['prompt'] == j]
            if len(tokens) != p['nPositions']:
                raise OutcomesError(f"case {p['id']}: {len(tokens)} tokens, prompt line says "
                                    f"{p['nPositions']}")
            if j not in parsed['texts']:
                raise OutcomesError(f"case {p['id']}: gen_text line missing (stale binary?)")
            margins = [float(pos['margin']) for pos in parsed['positions'] if pos['prompt'] == j]
            logprobs = [float(pos['topkLogprobs'][0]) for pos in parsed['positions']
                        if pos['prompt'] == j]
            if len(logprobs) != len(tokens):
                raise OutcomesError(f"case {p['id']}: {len(logprobs)} log-probabilities for "
                                    f'{len(tokens)} tokens')
            results[i] = {'id': p['id'], 'kind': kind, 'promptIds': p['promptIds'],
                          'tokens': tokens, 'text': parsed['texts'][j], 'margins': margins,
                          'logprobs': logprobs,
                          'nPositions': p['nPositions'], 'steps': p['steps']}
        raw_files.append(str(raw_path).replace('\\', '/'))
    if len(results) != len(prepared):
        raise OutcomesError('generation output does not cover every case')
    if emitter is not None:
        emitter.emit('stage', status='done', done=progress.done, total=len(prepared),
                     elapsed=round(time.monotonic() - t0, 3), **where)
    result = {'cases': [results[i] for i in range(len(prepared))],
              'promptsSha256': psha, 'raw': raw_files}
    if cache_file is not None:
        _store_generation_cache(cache_file, prepared, psha, result, workdir)
    return result


def generation_cache_key(*, model_sha256, model_path, prompts_sha256, k, threads, ngl, engine_id):
    """sha256 of the canonical generation request cached for the reference model."""
    payload = {
        'kind': 'outcomes-gen', 'format': GEN_CACHE_FORMAT, 'modelSha256': model_sha256,
        'modelPath': os.path.abspath(str(model_path)), 'promptsSha256': prompts_sha256,
        'k': int(k), 'threads': int(threads), 'nGpuLayers': int(ngl), 'stopEog': True,
        'noBos': {'raw': False, 'chat': True}, 'engine': engine_id,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def _write_work_files(workdir, prepared, raw_texts):
    """Rewrite the request and raw gen files of a cached generation -> raw paths."""
    raw = []
    for kind in ('raw', 'chat'):
        sel = [i for i, p in enumerate(prepared) if p['kind'] == kind]
        if not sel:
            continue
        payload = {'prompts': [{'id': prepared[i]['id'], 'prompt': prepared[i]['promptText'],
                                'steps': prepared[i]['maxTokens']} for i in sel]}
        (workdir / f'prompts.{kind}.json').write_text(json.dumps(payload, ensure_ascii=False),
                                                       encoding='utf-8')
        raw_path = workdir / f'gen.{kind}.jsonl'
        raw_path.write_text(raw_texts[kind], encoding='utf-8')
        raw.append(str(raw_path).replace('\\', '/'))
    return raw


def _read_generation_cache(cache_file, prepared, workdir, prompts_sha):
    """Cached generation for this request, or None when missing, corrupt or mismatched."""
    try:
        entry = json.loads(Path(cache_file).read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(entry, dict) or entry.get('format') != GEN_CACHE_FORMAT:
        return None
    if entry.get('promptsSha256') != prompts_sha:
        return None
    cases = entry.get('cases')
    if not isinstance(cases, list) or len(cases) != len(prepared):
        return None
    for prep, case in zip(prepared, cases):
        if (not isinstance(case, dict) or case.get('id') != prep['id']
                or case.get('kind') != prep['kind']
                or not isinstance(case.get('tokens'), list)
                or not isinstance(case.get('text'), str)
                or not isinstance(case.get('promptIds'), list)):
            return None
    raw_texts = entry.get('rawTexts')
    kinds = {p['kind'] for p in prepared}
    if not isinstance(raw_texts, dict) or any(not isinstance(raw_texts.get(k), str) for k in kinds):
        return None
    try:
        raw = _write_work_files(workdir, prepared, raw_texts)
    except OSError:
        return None
    return {'cases': cases, 'promptsSha256': prompts_sha, 'raw': raw}


def _store_generation_cache(cache_file, prepared, prompts_sha, result, workdir):
    raw_texts = {}
    for kind in ('raw', 'chat'):
        if not any(p['kind'] == kind for p in prepared):
            continue
        try:
            raw_texts[kind] = (Path(workdir) / f'gen.{kind}.jsonl').read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError):
            return
    entry = {'format': GEN_CACHE_FORMAT, 'promptsSha256': prompts_sha,
             'cases': result['cases'], 'rawTexts': raw_texts}
    try:
        cache_file = Path(cache_file)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_name(f'{cache_file.name}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, cache_file)
    except (OSError, TypeError, ValueError):
        pass


def evaluate_cases(prepared, gen, *, run_command=None):
    """Run every case's check on the generated text -> [{'id','passed','reason'}]."""
    if len(prepared) != len(gen['cases']):
        raise OutcomesError('generation output does not cover every case')
    rows = []
    for prep, out in zip(prepared, gen['cases']):
        if prep['id'] != out['id']:
            raise OutcomesError(f"case order mismatch: {prep['id']!r} != {out['id']!r}")
        try:
            res = checks.evaluate(prep['check'], answer_text(out['text']), run_command=run_command)
        except checks.ChecksError as exc:
            raise OutcomesError(f"case {prep['id']}: {exc}") from None
        rows.append({'id': prep['id'], 'passed': bool(res['passed']), 'reason': res['reason']})
    return rows


def compare(prepared, ref_gen, quant_gen, *, run_command=None, emitter=None, backend=None,
            label=None, preset=None):
    """Reference vs quant outcomes per case -> {'cases', 'summary'}.

    `emitter` (default None) gets one case event per case; `backend` ('cpu' or
    'cuda'), `label` (quant name) and `preset` are then required."""
    if len(prepared) != len(ref_gen['cases']) or len(prepared) != len(quant_gen['cases']):
        raise OutcomesError('generation output does not cover every case')
    rows = []
    for prep, r, q in zip(prepared, ref_gen['cases'], quant_gen['cases']):
        if r['id'] != prep['id'] or q['id'] != prep['id']:
            raise OutcomesError(f"case order mismatch at {prep['id']!r}")
        if r['promptIds'] != q['promptIds']:
            raise OutcomesError(f"case {prep['id']}: quant tokenized the prompt differently "
                                f'from the reference')
        try:
            ref_res = checks.evaluate(prep['check'], answer_text(r['text']), run_command=run_command)
            q_res = checks.evaluate(prep['check'], answer_text(q['text']), run_command=run_command)
        except checks.ChecksError as exc:
            raise OutcomesError(f"case {prep['id']}: {exc}") from None
        div = first_divergence(r['tokens'], q['tokens'])
        ref_margin = None
        if div['kind'] == 'token':
            ref_margins = r.get('margins')
            if isinstance(ref_margins, list) and div['position'] < len(ref_margins):
                ref_margin = float(ref_margins[div['position']])
        cls = classify_outcome(bool(ref_res['passed']), bool(q_res['passed']))
        rows.append({'id': prep['id'], 'class': cls,
                     'refPass': bool(ref_res['passed']), 'quantPass': bool(q_res['passed']),
                     'refReason': ref_res['reason'], 'quantReason': q_res['reason'],
                     'firstDivergence': div, 'refMargin': ref_margin,
                     'refTokens': r['tokens'], 'quantTokens': q['tokens'],
                     'promptIds': q['promptIds'], 'quantLogprobs': q.get('logprobs'),
                     'refText': r['text'], 'quantText': q['text']})
        if emitter is not None:
            emitter.emit('case', backend=backend, quant=label, preset=preset, id=prep['id'],
                         refPass=bool(ref_res['passed']), quantPass=bool(q_res['passed']),
                         firstDivergence=div['position'], divergenceKind=div['kind'],
                         refMargin=ref_margin, refText=events.clip(r['text']),
                         quantText=events.clip(q['text']), **{'class': cls})
    return {'cases': rows, 'summary': summarize(rows)}


def _median(sorted_values):
    if not sorted_values:
        return None
    n = len(sorted_values)
    mid = n // 2
    if n % 2:
        return float(sorted_values[mid])
    return (sorted_values[mid - 1] + sorted_values[mid]) / 2.0


def summarize(rows):
    """Aggregate outcome counts, divergence positions and flagged case ids."""
    counts = {c: 0 for c in OUTCOME_CLASSES}
    for r in rows:
        if r['class'] not in counts:
            raise OutcomesError(f"unknown outcome class {r['class']!r}")
        counts[r['class']] += 1
    divs = [r['firstDivergence'] for r in rows]
    identical = sum(1 for d in divs if d['kind'] == 'identical')
    positions = sorted(d['position'] for d in divs if d['position'] is not None)
    return {
        'cases': len(rows),
        'outcomes': counts,
        'referencePassed': sum(1 for r in rows if r['refPass']),
        'quantPassed': sum(1 for r in rows if r['quantPass']),
        'divergence': {
            'identical': identical,
            'diverged': len(rows) - identical,
            'medianFirstPosition': _median(positions),
            'minFirstPosition': positions[0] if positions else None,
            'maxFirstPosition': positions[-1] if positions else None,
        },
        'regressions': [r['id'] for r in rows if r['class'] == 'regression'],
        'improvements': [r['id'] for r in rows if r['class'] == 'improvement'],
    }

"""Judge a quant's free-generated answer token by token with the reference model.

The quant generated its own answer greedily (fidelity prompts and workload
cases). To tell a valid answer worded differently from a real error, every
token of that answer is scored by the REFERENCE model in force mode: the
prompt token ids are those the quant generated from (already rendered when
chat), the reference continuation is the quant's own answer. Force mode scores
position i from prompt_ids + answer[:i], so position i judges the quant token
against the reference distribution given the quant's own prefix.

For each position the ratio is p_ref(token) / p_ref(reference top-1):

    ok          rank 1 or ratio >= unusual_ratio      (default 0.1)
    unusual     implausible_ratio <= ratio < unusual   (default 0.01)
    implausible ratio < implausible_ratio

The summary also carries the acceptance rate (mean over positions of
min(1, p_ref(token) / p_quant(token)) using the quant's own top-1 log-prob of
its chosen token from its gen output) and the reference NLL per token
(refNll; perplexity = exp(refNll)) of the quant answer.

Fail closed: a force output that does not line up with the answers (prompt ids,
token ids, position order, missing ref_logprob/ref_rank, missing quant
log-probs) raises JudgeError.
"""
import json
import math
import time
from pathlib import Path

from . import detok, engine, events

JUDGE_PROMPTS_FILE = 'prompts.judge.json'
JUDGE_RAW_FILE = 'judge.jsonl'
DEFAULT_UNUSUAL_RATIO = 0.1
DEFAULT_IMPLAUSIBLE_RATIO = 0.01
CLASSES = ('ok', 'unusual', 'implausible')
ALTERNATIVES = 3
SUMMARY_KEYS = ('tokens', 'ok', 'unusual', 'implausible', 'implausibleRate', 'acceptance', 'refNll')


class JudgeError(RuntimeError):
    """The judge run failed or its output does not line up with the answers."""


def _check_ratios(unusual_ratio, implausible_ratio):
    for name, val in (('unusual_ratio', unusual_ratio), ('implausible_ratio', implausible_ratio)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) \
                or not 0.0 < float(val) <= 1.0:
            raise JudgeError(f'{name} must be a number in (0, 1], got {val!r}')
    if implausible_ratio > unusual_ratio:
        raise JudgeError(f'implausible_ratio {implausible_ratio} > unusual_ratio {unusual_ratio}')


def classify(ratio, rank, *, unusual_ratio=DEFAULT_UNUSUAL_RATIO,
             implausible_ratio=DEFAULT_IMPLAUSIBLE_RATIO):
    """p_ref(token)/p_ref(top-1) and reference rank -> 'ok'|'unusual'|'implausible'."""
    _check_ratios(unusual_ratio, implausible_ratio)
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) \
            or ratio < 0:
        raise JudgeError(f'ratio must be a finite number >= 0, got {ratio!r}')
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise JudgeError(f'ref rank must be an integer >= 1, got {rank!r}')
    if rank == 1 or ratio >= unusual_ratio:
        return 'ok'
    if ratio >= implausible_ratio:
        return 'unusual'
    return 'implausible'


def build_force_prompts(items):
    """Judge items -> {'prompts': [{'id','prompt_ids','reference'}]} for force mode."""
    prompts = []
    for i, item in enumerate(items):
        ids = [int(t) for t in item.get('promptIds') or []]
        toks = [int(t) for t in item.get('tokens') or []]
        if not ids:
            raise JudgeError(f'item {i}: no prompt token ids')
        if not toks:
            raise JudgeError(f'item {i}: no generated tokens to judge')
        prompts.append({'id': f'j{i}', 'prompt_ids': ids, 'reference': toks})
    return {'prompts': prompts}


def verify(parsed, items):
    """Fail closed unless the force run scored exactly the given answers.

    -> list of position rows per item, in item order."""
    prompts = parsed['prompts']
    if len(prompts) != len(items):
        raise JudgeError(f'{len(prompts)} prompts in judge output, {len(items)} requested')
    by_prompt = {}
    for row in parsed['positions']:
        by_prompt.setdefault(row['prompt'], []).append(row)
    out = []
    for i, (p, item) in enumerate(zip(prompts, items)):
        want_ids = [int(t) for t in item['promptIds']]
        toks = [int(t) for t in item['tokens']]
        if p['id'] != f'j{i}':
            raise JudgeError(f'item {i}: judge prompt id {p["id"]!r} != {f"j{i}"!r}')
        if p['promptIds'] != want_ids:
            raise JudgeError(f'item {i}: prompt ids differ from the generation')
        if p['chat']:
            raise JudgeError(f'item {i}: judge run must not re-apply a chat template')
        if p['nPositions'] != len(toks):
            raise JudgeError(f'item {i}: {p["nPositions"]} positions, answer has {len(toks)} tokens')
        rows = by_prompt.get(i, [])
        if len(rows) != len(toks):
            raise JudgeError(f'item {i}: {len(rows)} position lines, answer has {len(toks)} tokens')
        for j, (row, tok) in enumerate(zip(rows, toks)):
            if row['pos'] != j:
                raise JudgeError(f'item {i}: position {row["pos"]} out of order (expected {j})')
            if row['token'] != tok:
                raise JudgeError(f'item {i} pos {j}: force token {row["token"]} != answer token {tok}')
            if 'refLogprob' not in row or 'refRank' not in row:
                raise JudgeError(f'item {i} pos {j}: missing ref_logprob/ref_rank')
            if not row.get('topkIds') or not row.get('topkLogprobs'):
                raise JudgeError(f'item {i} pos {j}: empty top-k')
        out.append(rows)
    return out


def _text(vocab, token):
    if vocab is None:
        return ''
    try:
        return detok.decode(vocab, [int(token)])
    except (detok.DetokError, TypeError, ValueError):
        return ''


def judge_one(rows, tokens, quant_logprobs, *, vocab=None,
              unusual_ratio=DEFAULT_UNUSUAL_RATIO, implausible_ratio=DEFAULT_IMPLAUSIBLE_RATIO):
    """Position rows of one answer -> {'tokens': [...], 'summary': {...}}."""
    _check_ratios(unusual_ratio, implausible_ratio)
    if len(rows) != len(tokens) or len(quant_logprobs) != len(tokens):
        raise JudgeError('judge inputs are misaligned')
    if not tokens:
        raise JudgeError('no generated tokens to judge')
    out_tokens = []
    counts = {'ok': 0, 'unusual': 0, 'implausible': 0}
    acceptance = 0.0
    nll = 0.0
    for j, (row, tok, qlp) in enumerate(zip(rows, tokens, quant_logprobs)):
        ref_lp = float(row['refLogprob'])
        rank = int(row['refRank'])
        top_lp = float(row['topkLogprobs'][0])
        qlp = float(qlp)
        if not (math.isfinite(ref_lp) and math.isfinite(top_lp) and math.isfinite(qlp)):
            raise JudgeError(f'position {j}: non-finite log-probability')
        if ref_lp > top_lp + 1e-4:
            raise JudgeError(f'position {j}: ref_logprob {ref_lp} > top-1 log-probability {top_lp}')
        ratio = math.exp(min(0.0, ref_lp - top_lp))
        cls = classify(ratio, rank, unusual_ratio=unusual_ratio,
                       implausible_ratio=implausible_ratio)
        counts[cls] += 1
        acceptance += math.exp(min(0.0, ref_lp - qlp))
        nll += -ref_lp
        entry = {'text': _text(vocab, tok), 'refLogprob': ref_lp, 'refRank': rank,
                 'ratio': ratio, 'class': cls}
        if cls != 'ok':
            entry['alternatives'] = [
                {'text': _text(vocab, tid), 'logprob': float(lp)}
                for tid, lp in zip(row['topkIds'][:ALTERNATIVES], row['topkLogprobs'][:ALTERNATIVES])]
        out_tokens.append(entry)
    n = len(tokens)
    summary = {'tokens': n, 'ok': counts['ok'], 'unusual': counts['unusual'],
               'implausible': counts['implausible'],
               'implausibleRate': counts['implausible'] / n,
               'acceptance': acceptance / n, 'refNll': nll / n}
    return {'tokens': out_tokens, 'summary': summary}


def aggregate(judgements):
    """Combine judgement summaries (or full judgements) -> one summary dict, or None."""
    sums = []
    for j in judgements or []:
        if not isinstance(j, dict):
            raise JudgeError('judgement summary must be an object')
        s = j.get('summary') if isinstance(j.get('summary'), dict) else j
        if not all(k in s for k in SUMMARY_KEYS):
            raise JudgeError('judgement summary is missing fields')
        sums.append(s)
    if not sums:
        return None
    tokens = sum(int(s['tokens']) for s in sums)
    if tokens <= 0:
        return None
    ok = sum(int(s['ok']) for s in sums)
    unusual = sum(int(s['unusual']) for s in sums)
    implausible = sum(int(s['implausible']) for s in sums)
    if ok + unusual + implausible != tokens:
        raise JudgeError('judgement summaries do not add up')
    acceptance = sum(float(s['acceptance']) * int(s['tokens']) for s in sums) / tokens
    ref_nll = sum(float(s['refNll']) * int(s['tokens']) for s in sums) / tokens
    return {'tokens': tokens, 'ok': ok, 'unusual': unusual, 'implausible': implausible,
            'implausibleRate': implausible / tokens, 'acceptance': acceptance, 'refNll': ref_nll}


def event_fields(judgement, *, backend, quant, kind, prompt=None, preset=None, id=None):
    """Full judgement -> fields of one 'judgement' event (texts capped, flags capped)."""
    toks = judgement['tokens']
    capped = toks[:events.JUDGE_TEXT_CAP]
    flags = []
    for idx, t in enumerate(capped):
        if t['class'] == 'ok':
            continue
        if len(flags) >= events.JUDGE_FLAG_CAP:
            break
        flags.append({'index': idx, 'refLogprob': float(t['refLogprob']), 'ratio': float(t['ratio']),
                      'alternatives': [{'text': str(a.get('text') or ''), 'logprob': float(a['logprob'])}
                                       for a in t.get('alternatives') or []]})
    return {'backend': backend, 'quant': quant, 'kind': kind, 'prompt': prompt, 'preset': preset,
            'id': id, 'texts': [str(t.get('text') or '') for t in capped],
            'classes': [t['class'] for t in capped], 'flags': flags,
            'summary': events.json_safe(dict(judgement['summary'])),
            'truncated': len(toks) > events.JUDGE_TEXT_CAP}


def judge(model_path, items, workdir, *, binary=engine.DEFAULT_BIN, k=8, threads=8, ngl=99,
          timeout=None, emitter=None, backend=None, quant=None, kind='prompt', vocab=None,
          unusual_ratio=DEFAULT_UNUSUAL_RATIO, implausible_ratio=DEFAULT_IMPLAUSIBLE_RATIO):
    """Judge every item's quant answer with the reference model in one force run.

    `items` are dicts {'promptIds', 'tokens', 'quantLogprobs'} plus 'prompt' (int)
    and 'id' for kind 'prompt', or 'preset' and 'id' for kind 'case'. Returns the
    full judgement dicts in item order; with an emitter streams judge stage events
    and one 'judgement' event per item."""
    if kind not in ('prompt', 'case'):
        raise JudgeError(f'unknown judgement kind {kind!r}')
    _check_ratios(unusual_ratio, implausible_ratio)
    if not items:
        return []
    for i, item in enumerate(items):
        toks = item.get('tokens')
        lps = item.get('quantLogprobs')
        if not isinstance(toks, list) or not toks:
            raise JudgeError(f'item {i}: no generated tokens to judge')
        if not isinstance(lps, list) or len(lps) != len(toks):
            raise JudgeError(f'item {i}: {len(lps) if isinstance(lps, list) else "no"} quant '
                             f'log-probabilities for {len(toks)} tokens')
        if not isinstance(item.get('promptIds'), list) or not item['promptIds']:
            raise JudgeError(f'item {i}: no prompt token ids')
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    progress = cancel = None
    if emitter is not None:
        where = {'stage': 'judge', 'backend': backend, 'quant': quant, 'preset': None}
        emitter.emit('stage', status='start', done=0, total=len(items), **where)
        progress = events.PromptProgress(emitter, total=len(items), **where)
        cancel = emitter.cancel
    prompts_path = workdir / JUDGE_PROMPTS_FILE
    prompts_path.write_text(json.dumps(build_force_prompts(items), ensure_ascii=False),
                            encoding='utf-8')
    raw_path = workdir / JUDGE_RAW_FILE
    try:
        parsed = engine.run(binary, 'force', model_path, prompts_path, raw_path, k=k, chat=False,
                            threads=threads, ngl=ngl, timeout=timeout, on_record=progress,
                            cancel=cancel)
    except engine.EngineError as exc:
        raise JudgeError(str(exc)) from None
    rows = verify(parsed, items)
    judgements = [
        judge_one(item_rows, item['tokens'], item['quantLogprobs'], vocab=vocab,
                  unusual_ratio=unusual_ratio, implausible_ratio=implausible_ratio)
        for item_rows, item in zip(rows, items)]
    if emitter is not None:
        for item, judgement in zip(items, judgements):
            emitter.emit('judgement', **event_fields(
                judgement, backend=backend, quant=quant, kind=kind,
                prompt=item.get('prompt') if kind == 'prompt' else None,
                preset=item.get('preset') if kind == 'case' else None,
                id=str(item['id']) if item.get('id') is not None else None))
        emitter.emit('stage', status='done', done=progress.done, total=len(items),
                     elapsed=round(time.monotonic() - t0, 3), **where)
    return judgements

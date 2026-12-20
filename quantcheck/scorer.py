"""Teacher-forced scoring of one quant against a reference pack (roadmap step 2).

score() loads a verified reference pack, writes a force-mode prompts file
(prompt token ids + reference continuation per prompt), runs qc_logits in force
mode on the quant GGUF (one batched decode per sequence) and returns the
metrics from metrics.py with provenance for both sides.

With an events.Emitter the force output is streamed and every position is
emitted (position, prompt_done, then quant_summary) while qc_logits runs; the
result dict is the same with or without events.
"""
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np

from . import detok, engine, events, metrics, model_files, paths, refpack

FORCE_PROMPTS_FILE = 'prompts.force.json'
FORCE_RAW_FILE = 'force.jsonl'


class ScorerError(RuntimeError):
    """The force run does not line up with the reference pack."""


def build_force_prompts(manifest, data):
    """Reference pack arrays -> {'prompts': [{'id','prompt_ids','reference'}]}."""
    offsets = data['prompt_offsets']
    tokens = data['prompt_tokens']
    labels = data['prompt_labels']
    prompt_index = data['prompt_index']
    ref_tokens = data['token']
    pos = data['pos']
    prompts = []
    for pi in range(int(labels.size)):
        sel = prompt_index == pi
        ref = ref_tokens[sel]
        ppos = pos[sel]
        if ref.size != int(data['prompt_steps'][pi]):
            raise ScorerError(f'prompt {pi}: {ref.size} stored positions, steps say {int(data["prompt_steps"][pi])}')
        if not np.array_equal(ppos, np.arange(ref.size, dtype=ppos.dtype)):
            raise ScorerError(f'prompt {pi}: stored positions are not 0..{ref.size - 1}')
        prompt_ids = tokens[int(offsets[pi]):int(offsets[pi + 1])]
        if prompt_ids.size == 0:
            raise ScorerError(f'prompt {pi}: no prompt tokens')
        prompts.append({'id': str(labels[pi]), 'prompt_ids': [int(t) for t in prompt_ids],
                        'reference': [int(t) for t in ref]})
    return {'prompts': prompts}


def verify_force(manifest, data, parsed):
    """Fail closed unless the force run scored exactly the reference workload."""
    prompts = parsed['prompts']
    labels = data['prompt_labels']
    if len(prompts) != int(labels.size):
        raise ScorerError(f'{len(prompts)} prompts in force output, reference pack has {int(labels.size)}')
    offsets = data['prompt_offsets']
    tokens = data['prompt_tokens']
    for pi, p in enumerate(prompts):
        want_ids = [int(t) for t in tokens[int(offsets[pi]):int(offsets[pi + 1])]]
        if p['promptIds'] != want_ids:
            raise ScorerError(f'prompt {pi}: prompt ids differ from the reference pack')
        if p['nPositions'] != int(data['prompt_steps'][pi]):
            raise ScorerError(f"prompt {pi}: {p['nPositions']} positions, reference pack has "
                              f"{int(data['prompt_steps'][pi])}")
        if p['chat']:
            raise ScorerError(f'prompt {pi}: force run must not re-apply a chat template')
    q = engine.positions_to_arrays(parsed)
    if not np.array_equal(q['token'], data['token']):
        raise ScorerError('force output tokens differ from the reference tokens')
    if not np.array_equal(q['prompt_index'], data['prompt_index']) or not np.array_equal(q['pos'], data['pos']):
        raise ScorerError('force output position layout differs from the reference pack')
    hdr = parsed['header']
    if 'nVocab' in manifest and hdr['n_vocab'] != manifest['nVocab']:
        raise ScorerError(f"header n_vocab={hdr['n_vocab']} != reference pack nVocab={manifest['nVocab']}")
    return q


def token_text(vocab, token):
    """Display text of one token id, or None without a usable vocabulary."""
    if vocab is None:
        return None
    try:
        return detok.decode(vocab, [int(token)])
    except (detok.DetokError, TypeError, ValueError):
        return None


class PositionEvents:
    """engine.run on_record callback: streamed force positions -> position and
    prompt_done events, computed against the reference pack row by row.

    A stream that does not line up with the pack stops emitting; verify_force
    reports the mismatch after the run exactly as without events."""

    def __init__(self, emitter, data, *, backend, quant, margin_threshold, vocab=None):
        self.emitter, self.backend, self.quant = emitter, backend, quant
        self.threshold, self.vocab = margin_threshold, vocab
        self.ref_ids, self.ref_lps = data['topk_ids'], data['topk_logprobs']
        self.ref_margin, self.token = data['margin'], data['token']
        self.prompt_index, self.pos = data['prompt_index'], data['pos']
        self.steps = [int(x) for x in data['prompt_steps']]
        self.labels = [str(x) for x in data['prompt_labels']]
        self.n = int(self.token.size)
        self.idx = 0
        self.aligned = True
        self.acc = None

    def _top(self, ids, lps):
        ids = [int(x) for x in ids[:events.TOP_N]]
        return {'ids': ids, 'logprobs': [float(x) for x in lps[:events.TOP_N]],
                'text': [token_text(self.vocab, t) for t in ids]}

    def __call__(self, rec):
        if rec['type'] != 'pos' or not self.aligned:
            return
        i = self.idx
        if (i >= self.n or rec['prompt'] != int(self.prompt_index[i]) or rec['pos'] != int(self.pos[i])
                or rec['token'] != int(self.token[i])):
            self.aligned = False
            return
        self.idx += 1
        ref_ids = [int(x) for x in self.ref_ids[i]]
        ref_lps = [float(x) for x in self.ref_lps[i]]
        q_ids, q_lps = rec['topkIds'], rec['topkLogprobs']
        try:
            kld = metrics.position_kld(ref_ids, ref_lps, q_ids, q_lps,
                                       ref_logprob=rec.get('refLogprob'), ref_token=rec['token'])
        except ValueError:
            kld = math.inf
        margin = float(self.ref_margin[i])
        flip = None if ref_ids[0] == q_ids[0] else metrics.flip_class(max(margin, 0.0), self.threshold)
        pi = rec['prompt']
        label = self.labels[pi] if pi < len(self.labels) else f'p{pi}'
        self.emitter.emit(
            'position', backend=self.backend, quant=self.quant, prompt=pi, label=label,
            index=rec['pos'], token=rec['token'], refToken=ref_ids[0],
            refText=token_text(self.vocab, ref_ids[0]), quantToken=int(q_ids[0]),
            quantText=token_text(self.vocab, q_ids[0]), refMargin=margin, flip=flip,
            kld=events.finite_or_none(kld), refTop=self._top(ref_ids, ref_lps),
            quantTop=self._top(q_ids, q_lps))
        if self.acc is None or self.acc['prompt'] != pi:
            self.acc = {'prompt': pi, 'n': 0, 'agree': 0, 'klds': [], 'near': 0, 'confident': 0}
        acc = self.acc
        acc['n'] += 1
        acc['agree'] += flip is None
        acc['klds'].append(kld)
        acc['near'] += flip == metrics.NEAR_TIE
        acc['confident'] += flip == metrics.CONFIDENT
        if pi < len(self.steps) and acc['n'] == self.steps[pi]:
            mean = sum(acc['klds']) / len(acc['klds'])
            self.emitter.emit(
                'prompt_done', backend=self.backend, quant=self.quant, prompt=pi, label=label,
                positions=acc['n'], agree=acc['agree'], meanKld=events.finite_or_none(mean),
                nearTie=acc['near'], confident=acc['confident'])


def score(refpack_dir, quant_path, *, binary=engine.DEFAULT_BIN, threads=8, ngl=99, workdir=None,
          margin_threshold=metrics.DEFAULT_MARGIN_THRESHOLD, llama_repo=None,
          build_dir=None, gpu=None, timeout=None, emitter=None, label=None, vocab=None):
    """Score one quant GGUF against a reference pack. Returns a result dict.

    `emitter` (events.Emitter, default None) streams the run as score stage,
    position, prompt_done and quant_summary events labelled `label` (default
    the file stem); `vocab` (detok vocabulary) adds token texts."""
    llama_repo = paths.llama_repo() if llama_repo is None else llama_repo
    build_dir = paths.build_dir() if build_dir is None else build_dir
    try:
        manifest, data = refpack.load_refpack(refpack_dir)
    except refpack.RefpackError as exc:
        raise ScorerError(str(exc)) from None
    k = int(manifest['workload']['k'])
    quant_path = Path(quant_path)
    if not quant_path.exists():
        raise ScorerError(f'quant not found: {quant_path}')
    try:
        quant = model_files.model_manifest(quant_path)
    except model_files.ModelFilesError as exc:
        raise ScorerError(str(exc)) from None
    total = int(data['token'].size)
    t0 = time.monotonic()
    on_record = cancel = None
    if emitter is not None:
        label = label or quant_path.stem
        backend = events.backend_name(engine.parse_ngl(ngl))
        emitter.emit('stage', stage='score', status='start', backend=backend, quant=label,
                     done=0, total=total)
        on_record = PositionEvents(emitter, data, backend=backend, quant=label,
                                   margin_threshold=margin_threshold, vocab=vocab)
        cancel = emitter.cancel

    workdir = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix='qc-score-'))
    workdir.mkdir(parents=True, exist_ok=True)
    force_prompts = workdir / FORCE_PROMPTS_FILE
    force_prompts.write_text(json.dumps(build_force_prompts(manifest, data), ensure_ascii=False),
                             encoding='utf-8')
    raw_path = workdir / FORCE_RAW_FILE
    try:
        parsed = engine.run(binary, 'force', quant_path, force_prompts, raw_path, k=k, chat=False,
                            threads=threads, ngl=ngl, timeout=timeout, on_record=on_record,
                            cancel=cancel)
    except engine.EngineError as exc:
        raise ScorerError(str(exc)) from None
    q = verify_force(manifest, data, parsed)
    ref_arrays = {key: data[key] for key in ('token', 'topk_ids', 'topk_logprobs', 'margin',
                                             'prompt_index', 'pos')}
    labels = [str(x) for x in data['prompt_labels']]
    result_metrics = metrics.compute(ref_arrays, q, margin_threshold=margin_threshold,
                                     prompt_labels=labels)
    hdr = parsed['header']
    try:
        prov = engine.provenance(hdr, hdr['threads'], engine.parse_ngl(ngl), llama_repo=llama_repo,
                                 build_dir=build_dir, gpu=gpu)
    except engine.EngineError as exc:
        raise ScorerError(str(exc)) from None
    if emitter is not None:
        m = result_metrics
        emitter.emit('quant_summary', backend=backend, quant=label, positions=m['positions'],
                     agree=m['top1Agreement']['agree'], agreement=m['top1Agreement']['rate'],
                     meanKld=events.finite_or_none(m['kld']['mean']), nearTie=m['flips']['nearTie'],
                     confident=m['flips']['confident'],
                     confidentRate=m['flips']['confidentRateOfPositions'])
        emitter.emit('stage', stage='score', status='done', backend=backend, quant=label,
                     done=total, total=total, elapsed=round(time.monotonic() - t0, 3))
    return {
        'quant': {'path': str(quant_path).replace('\\', '/'), 'sha256': quant['sha256'],
                  'bytes': quant['bytes'], 'kind': quant['kind'],
                  **({'assets': quant['assets']} if quant.get('assets') else {})},
        'reference': {'path': manifest['model']['path'], 'sha256': manifest['model']['sha256'],
                      'workload': manifest['workload'], 'engine': manifest['engine']},
        'engine': prov,
        'k': k,
        'metrics': result_metrics,
        'raw': {'forceJsonl': str(raw_path).replace('\\', '/')},
    }

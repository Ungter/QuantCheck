"""Teacher-forced scoring of one quant against a reference pack (roadmap step 2).

score() loads a verified reference pack, writes a force-mode prompts file
(prompt token ids + reference continuation per prompt), runs qc_logits in force
mode on the quant GGUF (one batched decode per sequence) and returns the
metrics from metrics.py with provenance for both sides.
"""
import json
import tempfile
from pathlib import Path

import numpy as np

from . import engine, metrics, refpack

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


def score(refpack_dir, quant_path, *, binary=engine.DEFAULT_BIN, threads=8, ngl=99, workdir=None,
          margin_threshold=metrics.DEFAULT_MARGIN_THRESHOLD, llama_repo='third_party/llama.cpp',
          build_dir='build', gpu=None, timeout=None):
    """Score one quant GGUF against a reference pack. Returns a result dict."""
    try:
        manifest, data = refpack.load_refpack(refpack_dir)
    except refpack.RefpackError as exc:
        raise ScorerError(str(exc)) from None
    k = int(manifest['workload']['k'])
    quant_path = Path(quant_path)
    if not quant_path.exists():
        raise ScorerError(f'quant not found: {quant_path}')
    quant_sha = refpack.sha256_file(quant_path)
    workdir = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix='qc-score-'))
    workdir.mkdir(parents=True, exist_ok=True)
    force_prompts = workdir / FORCE_PROMPTS_FILE
    force_prompts.write_text(json.dumps(build_force_prompts(manifest, data), ensure_ascii=False),
                             encoding='utf-8')
    raw_path = workdir / FORCE_RAW_FILE
    try:
        parsed = engine.run(binary, 'force', quant_path, force_prompts, raw_path, k=k, chat=False,
                            threads=threads, ngl=ngl, timeout=timeout)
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
    return {
        'quant': {'path': str(quant_path).replace('\\', '/'), 'sha256': quant_sha,
                  'bytes': quant_path.stat().st_size},
        'reference': {'path': manifest['model']['path'], 'sha256': manifest['model']['sha256'],
                      'workload': manifest['workload'], 'engine': manifest['engine']},
        'engine': prov,
        'k': k,
        'metrics': result_metrics,
        'raw': {'forceJsonl': str(raw_path).replace('\\', '/')},
    }

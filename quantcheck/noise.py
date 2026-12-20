"""Noise floor: reference vs reference across threads, backends and decode shapes.

measure() builds a reference pack from the reference weights with the base
configuration (reference logits from the batched force pass) and first checks
the tool itself: the reference scored against itself with the same backend and
threads must give 0 flips and KLD 0. It then scores the same weights against
that pack under the other configurations:

  - force at each CPU thread count (default 4, 8, 16, 24)
  - force on CUDA at the base thread count
  - gen vs force: the incremental (gen) logits of the greedy tokens against the
    batched (force) logits stored in the pack

The floor is the worst value seen across all configurations: a quant flip whose
reference margin is above floor.flipMaxMargin, or a mean KLD above
floor.kldMeanMax, is above the noise floor. The report uses it to report and
gate flips and KLD above the measured floor.

Result format `quantcheck-noise/1`:
  model, workload, base, engine    provenance of the reference run
  selfCheck                        ref vs ref: flips, KLD, agreement
  configs                          one entry per configuration measured
  floor                            kldMeanMax, kldMaxMax, flipMaxMargin,
                                   confidentFlipRateMax, marginThreshold,
                                   threads, backends
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from . import engine, metrics, paths, refpack, scorer

NOISE_FORMAT = 'quantcheck-noise/1'
DEFAULT_CPU_THREADS = (4, 8, 16, 24)
DEFAULT_BASE_THREADS = 8
FLOOR_KEYS = ('kldMeanMax', 'kldMaxMax', 'flipMaxMargin', 'confidentFlipRateMax', 'marginThreshold')


class NoiseError(RuntimeError):
    """The noise floor cannot be measured or its document is invalid."""


def check_noise_floor(doc):
    """Validate a quantcheck-noise/1 document. Fail closed."""
    if not isinstance(doc, dict) or doc.get('format') != NOISE_FORMAT:
        raise NoiseError(f'noise floor: expected format {NOISE_FORMAT}')
    floor = doc.get('floor')
    if not isinstance(floor, dict):
        raise NoiseError('noise floor: missing floor block')
    for key in FLOOR_KEYS:
        v = floor.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise NoiseError(f'noise floor: floor.{key} must be a finite number >= 0, got {v!r}')
    configs = doc.get('configs')
    if not isinstance(configs, list) or not configs:
        raise NoiseError('noise floor: configs must be a non-empty list')
    for i, c in enumerate(configs):
        if not isinstance(c, dict) or not isinstance(c.get('label'), str):
            raise NoiseError(f'noise floor: configs[{i}] has no label')
        for key in ('kld', 'flips', 'top1Agreement'):
            if not isinstance(c.get(key), dict):
                raise NoiseError(f'noise floor: configs[{i}] lacks {key}')
    return doc


def _summary(m, *, label, mode, backend, threads, ngl):
    margins = [float(x) for x in m['flips'].get('refMargins') or []]
    return {
        'label': label, 'mode': mode, 'backend': backend, 'threads': int(threads), 'ngl': int(ngl),
        'positions': int(m['positions']),
        'kld': {'mean': float(m['kld']['mean']), 'max': float(m['kld']['max'])},
        'top1Agreement': {'agree': int(m['top1Agreement']['agree']),
                          'total': int(m['top1Agreement']['total']),
                          'rate': float(m['top1Agreement']['rate'])},
        'flips': {'total': int(m['flips']['total']), 'nearTie': int(m['flips']['nearTie']),
                  'confident': int(m['flips']['confident']),
                  'maxRefMargin': max(margins) if margins else 0.0},
    }


def _configs(threads_list, include_cuda, base_backend, base_threads):
    """Ordered, de-duplicated configuration list (base configuration included)."""
    cfgs, seen = [], set()

    def add(backend, threads):
        ngl = 99 if backend == 'cuda' else 0
        key = (backend, int(threads))
        if key in seen:
            return
        seen.add(key)
        cfgs.append({'label': f'{backend}-t{int(threads)}', 'backend': backend,
                     'threads': int(threads), 'ngl': ngl})

    for t in threads_list:
        add('cpu', t)
    if include_cuda:
        add('cuda', base_threads)
    add(base_backend, base_threads)
    return cfgs


def measure(model_path, prompts_path, out_path, *, binary=engine.DEFAULT_BIN, k=engine.DEFAULT_K,
            steps=64, chat=False, threads_list=DEFAULT_CPU_THREADS, include_cuda=True,
            base_backend='cuda', base_threads=DEFAULT_BASE_THREADS, llama_repo=None,
            build_dir=None, gpu=None, workdir=None, timeout=None):
    """Measure the reference-vs-reference noise floor -> noise floor document."""
    llama_repo = paths.llama_repo() if llama_repo is None else llama_repo
    build_dir = paths.build_dir() if build_dir is None else build_dir
    if base_backend not in ('cpu', 'cuda'):
        raise NoiseError(f'base backend must be cpu or cuda, got {base_backend!r}')
    if not 2 <= int(k) <= 1000000:
        raise NoiseError(f'k must be in 2..1000000 (KLD needs at least 2 tokens), got {k!r}')
    if not 1 <= int(steps) <= engine.MAX_STEPS:
        raise NoiseError(f'steps must be in 1..{engine.MAX_STEPS}, got {steps!r}')
    try:
        thread_counts = sorted({engine.parse_threads(t) for t in threads_list})
    except ValueError as exc:
        raise NoiseError(str(exc)) from None
    if not thread_counts:
        raise NoiseError('no CPU thread counts to measure')
    base_threads = int(base_threads)
    model_path = Path(model_path)
    if not model_path.is_file():
        raise NoiseError(f'reference model not found: {model_path}')
    if not Path(prompts_path).is_file():
        raise NoiseError(f'prompts file not found: {prompts_path}')
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(workdir) if workdir is not None else out_path.parent / 'noise'
    workdir.mkdir(parents=True, exist_ok=True)
    pack_dir = workdir / 'refpack'
    common = dict(binary=binary, threads=base_threads, ngl=99 if base_backend == 'cuda' else 0,
                  llama_repo=llama_repo, build_dir=build_dir, gpu=gpu, timeout=timeout)
    try:
        pack = refpack.build_refpack(model_path, prompts_path, pack_dir, k=k, steps=steps, chat=chat,
                                     reference_logits='force', **common)
        _, data = refpack.load_refpack(pack_dir)
    except refpack.RefpackError as exc:
        raise NoiseError(str(exc)) from None
    labels = [str(x) for x in data['prompt_labels']]
    ref_arrays = {key: data[key] for key in ('token', 'topk_ids', 'topk_logprobs', 'margin',
                                             'prompt_index', 'pos')}
    margin_threshold = metrics.DEFAULT_MARGIN_THRESHOLD

    # 1. reference vs reference: same backend and threads, force against force
    try:
        self_score = scorer.score(pack_dir, model_path, workdir=workdir / 'score-self',
                                  margin_threshold=margin_threshold, **common)
    except scorer.ScorerError as exc:
        raise NoiseError(str(exc)) from None
    self_m = self_score['metrics']
    if self_m['flips']['total'] != 0 or self_m['kld']['mean'] != 0.0:
        raise NoiseError(f"reference scored against itself is not identical: {self_m['flips']['total']} "
                         f"flips, mean KLD {self_m['kld']['mean']:.6g} (same backend/threads)")
    self_check = _summary(self_m, label=f'{base_backend}-t{base_threads}', mode='force',
                          backend=base_backend, threads=base_threads, ngl=common['ngl'])
    self_check['identical'] = True

    configs = []
    # 2. gen (incremental) logits vs force (batched) logits
    gen_path = pack_dir / refpack.GEN_RAW_FILE
    try:
        gen_parsed = engine.parse_jsonl(gen_path.read_text(encoding='utf-8'), expect_mode='gen', k=k)
    except (OSError, engine.EngineError) as exc:
        raise NoiseError(f'cannot read gen logits from {gen_path}: {exc}') from None
    gen_arrays = engine.positions_to_arrays(gen_parsed)
    if (not np.array_equal(gen_arrays['token'], data['token'])
            or not np.array_equal(gen_arrays['prompt_index'], data['prompt_index'])):
        raise NoiseError('gen logits do not line up with the reference pack')
    # the reference token is the gen top-1 token, so its log-prob is topk_logprobs[:, 0]
    gen_quant = dict(gen_arrays)
    gen_quant['ref_logprob'] = gen_arrays['topk_logprobs'][:, 0]
    gen_quant['ref_rank'] = np.ones(gen_arrays['token'].size, dtype=np.int32)
    gen_m = metrics.compute(ref_arrays, gen_quant, margin_threshold=margin_threshold,
                            prompt_labels=labels)
    configs.append(_summary(gen_m, label='gen-vs-force', mode='gen', backend=base_backend,
                            threads=base_threads, ngl=common['ngl']))

    # 3. force under each thread count and backend
    for cfg in _configs(thread_counts, include_cuda, base_backend, base_threads):
        if cfg['backend'] == base_backend and cfg['threads'] == base_threads:
            configs.append(_summary(self_m, label=cfg['label'], mode='force', backend=cfg['backend'],
                                    threads=cfg['threads'], ngl=cfg['ngl']))
            continue
        try:
            res = scorer.score(pack_dir, model_path, workdir=workdir / f"score-{cfg['label']}",
                               margin_threshold=margin_threshold, binary=binary,
                               threads=cfg['threads'], ngl=cfg['ngl'], llama_repo=llama_repo,
                               build_dir=build_dir, gpu=gpu, timeout=timeout)
        except scorer.ScorerError as exc:
            raise NoiseError(f"{cfg['label']}: {exc}") from None
        configs.append(_summary(res['metrics'], label=cfg['label'], mode='force',
                                backend=cfg['backend'], threads=cfg['threads'], ngl=cfg['ngl']))

    all_entries = [self_check] + configs
    floor = {
        'kldMeanMax': max(e['kld']['mean'] for e in all_entries),
        'kldMaxMax': max(e['kld']['max'] for e in all_entries),
        'flipMaxMargin': max(e['flips']['maxRefMargin'] for e in all_entries),
        'confidentFlipRateMax': max(
            (e['flips']['confident'] / e['positions']) if e['positions'] else 0.0
            for e in all_entries),
        'marginThreshold': margin_threshold,
        'threads': sorted({e['threads'] for e in configs if e['backend'] == 'cpu'}),
        'backends': sorted({e['backend'] for e in all_entries}),
    }
    doc = {
        'format': NOISE_FORMAT,
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': {'path': pack['model']['path'], 'sha256': pack['model']['sha256'],
                  'bytes': pack['model']['bytes'], 'role': 'reference'},
        'workload': pack['workload'],
        'base': {'backend': base_backend, 'threads': base_threads, 'ngl': common['ngl']},
        'engine': pack['engine'],
        'selfCheck': self_check,
        'configs': configs,
        'floor': floor,
    }
    out_path.write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8')
    return doc

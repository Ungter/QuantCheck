#!/usr/bin/env python3
"""Validate the quant check tool itself (roadmap 6): real runs, one JSON summary.

    python tools/qc_validate.py [--out docs/results/quant-check/validation.json]

Steps (LFM3-1.7B, CUDA + CPU):
  1. ref-vs-ref     BF16 reference pack (force logits) scored against itself with
                    the same backend/threads: 0 flips, KLD 0
  2. noise-floor    BF16 vs BF16 across CPU threads 4/8/16/24, CPU vs CUDA and
                    gen (incremental) vs force (batched) logits -> floor
  3. planted        degradations that thresholds must flag (CLI exit code 1):
                    Q2_K (llama-quantize), Q8_0 with one tensor perturbed
                    (gguf-py), Q8_0 with a wrong chat template, wrong reference
                    model (Q3_K_M reference)
  4. kld-agreement  llama-perplexity --kl-divergence (BF16 base logits) for
                    Q4_K_M and Q8_0 vs our top-k KLD on the same tokens/context
  5. speed          200 prompts per quant, wall time on CUDA and on CPU

Raw files stay under runs/quant-check/validation/ (gitignored).
"""
import argparse
import json
import os
import platform
import re
import shlex
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import engine, metrics, noise, refpack, scorer  # noqa: E402

EXE = '.exe' if os.name == 'nt' else ''
BIN = ROOT / 'build' / 'bin' / f'qc_logits{EXE}'
QUANTIZE = ROOT / 'build' / 'bin' / f'llama-quantize{EXE}'
PERPLEXITY = ROOT / 'build' / 'bin' / f'llama-perplexity{EXE}'
PROMPTS = ROOT / 'tools' / 'lfm3_prompts.json'
WORKLOADS = ['workloads/qa-exact.jsonl', 'workloads/json-extract.jsonl', 'workloads/tool-calls.jsonl']
CONFIG = 'quantcheck.toml'
K = 32
STEPS = 64
THREADS = 8
GEN_K = 8
SPEED_PROMPTS = ROOT / 'workloads' / 'speed-200.json'
SPEED_COUNT = 200
SPEED_STEPS = 32
KL_TEXT = ROOT / 'workloads' / 'kl-text.txt'
KL_CTX = 512
KL_BATCH = 512
KL_K_TIGHT = 512
PERTURB_TENSOR = 'blk.16.ffn_down.weight'
WRONG_TEMPLATE = ('{%- for m in messages -%}{{- m.content -}}\n'
                  '{%- endfor -%}{%- if add_generation_prompt -%}Answer:{%- endif -%}')
RUNS = ROOT / 'runs' / 'quant-check' / 'validation'


def rel(path):
    """Repo-relative path without resolving symlinks (keeps HF snapshot paths)."""
    p = Path(path)
    try:
        return Path(os.path.abspath(p)).relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def sha256(path):
    return refpack.sha256_file(path)


def run_cmd(argv, timeout=7200):
    res = subprocess.run([str(a) for a in argv], cwd=str(ROOT), capture_output=True, text=True,
                         timeout=timeout)
    return res.returncode, res.stdout or '', res.stderr or ''


def cmd_str(argv):
    return ' '.join(shlex.quote(str(a)) for a in argv)


def load_models():
    doc = json.loads((ROOT / 'docs' / 'results' / 'quant-check' / 'models.json').read_text(encoding='utf-8'))
    return doc, {name: ROOT / info['path'] for name, info in doc['quants'].items()}


# --------------------------------------------------------------- 1. ref vs ref

def step_ref_vs_ref(bf16, gpu):
    pack = RUNS / 'refpack-bf16'
    manifest = refpack.build_refpack(bf16, PROMPTS, pack, k=K, steps=STEPS, threads=THREADS, ngl=99,
                                     reference_logits='force', gpu=gpu)
    res = scorer.score(pack, bf16, workdir=RUNS / 'score-self', threads=THREADS, ngl=99, gpu=gpu)
    m = res['metrics']
    ok = (m['flips']['total'] == 0 and m['kld']['mean'] == 0.0 and m['kld']['max'] == 0.0
          and m['top1Agreement']['agree'] == m['top1Agreement']['total'])
    return {
        'ok': ok,
        'positions': m['positions'],
        'k': m['k'],
        'flips': {'total': m['flips']['total'], 'confident': m['flips']['confident'],
                  'nearTie': m['flips']['nearTie']},
        'kld': {'mean': m['kld']['mean'], 'max': m['kld']['max']},
        'top1Agreement': m['top1Agreement'],
        'refpack': {'dir': rel(pack), 'referenceLogits': manifest['workload']['referenceLogits'],
                    'dataSha256': manifest['data']['sha256'],
                    'promptsSha256': manifest['workload']['promptsSha256'],
                    'positions': manifest['workload']['positions']},
        'engine': manifest['engine'],
    }


# --------------------------------------------------------------- 3. planted

def make_q2k(bf16):
    out = RUNS / 'planted' / 'LFM3-1.7B-Q2_K.gguf'
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = [QUANTIZE, bf16, out, 'Q2_K', str(THREADS)]
    if not out.is_file() or out.stat().st_size == 0:
        rc, so, se = run_cmd(argv)
        if rc != 0:
            raise SystemExit(f'llama-quantize Q2_K failed ({rc}): {se[-800:]}')
    return out, cmd_str(argv)


def gguf_mod(src, dst, *, perturb_tensor=None, new_template=None):
    """Copy a GGUF with gguf-py, optionally perturbing one quantized tensor or the template."""
    sys.path.insert(0, str(ROOT / 'third_party' / 'llama.cpp' / 'gguf-py'))
    from gguf import GGUFReader, GGUFWriter
    reader = GGUFReader(str(src))
    arch = reader.fields['general.architecture'].contents()
    writer = GGUFWriter(str(dst), arch)
    skip = {'general.architecture', 'general.type', 'general.quantization_version', 'general.file_type'}
    for name, field in reader.fields.items():
        if name.startswith('GGUF.') or name in skip:
            continue
        vtype = field.types[0]
        sub = field.types[1] if len(field.types) > 1 else None
        val = field.contents()
        if name == 'tokenizer.chat_template' and new_template is not None:
            val = new_template
        writer.add_key_value(name, val, vtype, sub)
    if 'general.file_type' in reader.fields:
        writer.add_file_type(int(reader.fields['general.file_type'].contents()))
    if 'general.quantization_version' in reader.fields:
        writer.add_quantization_version(int(reader.fields['general.quantization_version'].contents()))
    hit = False
    for t in reader.tensors:
        data = t.data
        raw = t.tensor_type if t.data.dtype == np.uint8 else None
        if perturb_tensor is not None and t.name == perturb_tensor:
            if raw is None:
                raise SystemExit(f'perturb target {t.name} is not a quantized tensor')
            data = np.array(data, copy=True)
            blocks = data.reshape(-1, 34)     # Q8_0 block: 2-byte fp16 scale + 32 int8
            blocks[:, 2:] ^= 0x80             # flip the sign of every stored int8 value
            hit = True
        writer.add_tensor(t.name, data, raw_dtype=raw)
    if perturb_tensor is not None and not hit:
        raise SystemExit(f'tensor {perturb_tensor} not found in {src}')
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return dst


def run_planted(name, description, args, out_dir):
    out_dir = Path(out_dir)
    argv = [sys.executable, '-m', 'quantcheck'] + [str(a) for a in args]
    t0 = time.monotonic()
    rc, so, se = run_cmd(argv)
    doc = {'name': name, 'description': description, 'command': cmd_str(argv),
           'exitCode': rc, 'wallSeconds': round(time.monotonic() - t0, 1)}
    rep_path = out_dir / 'report.json'
    if rep_path.is_file():
        rep = json.loads(rep_path.read_text(encoding='utf-8'))
        doc['verdict'] = {'passed': rep['verdict']['passed'],
                          'smallestQuant': rep['verdict']['smallestQuant'],
                          'failures': rep['verdict']['failures']}
        doc['fidelity'] = {q['quant']: {'kldMean': q['kldMean'],
                                        'kldMeanAboveFloor': q.get('kldMeanAboveFloor'),
                                        'confidentFlips': q['confidentFlips'],
                                        'confidentFlipRate': q['confidentFlipRate'],
                                        'flipsAboveFloor': q.get('flipsAboveFloor'),
                                        'chatTemplate': q.get('chatTemplate')}
                           for q in rep['fidelity']['perQuant']}
        doc['outcomes'] = {p['preset']: {r['quant']: {'cases': r['cases'],
                                                      'unchangedPass': r['unchangedPass'],
                                                      'regression': r['regression']}
                                         for r in p['perQuant']}
                           for p in rep['outcomes']['presets']}
        doc['report'] = rel(rep_path)
        doc['caught'] = rc == 1 and not rep['verdict']['passed']
    else:
        doc['stderrTail'] = se[-1200:]
        doc['caught'] = False
    return doc


def step_planted(bf16, models, noise_path, gpu):
    planted_dir = RUNS / 'planted'
    planted_dir.mkdir(parents=True, exist_ok=True)
    common = ['--prompts', rel(PROMPTS), '--workloads'] + WORKLOADS + [
        '--k', K, '--steps', STEPS, '--gen-k', GEN_K, '--backend', 'cuda', '--threads', THREADS,
        '--config', CONFIG]
    cases = []

    # (a) much worse quant: Q2_K made from BF16 with llama-quantize
    q2k, q2k_cmd = make_q2k(bf16)
    cases.append(run_planted(
        'q2k', 'Q2_K made from BF16 with llama-quantize (much worse quant)',
        ['run', '--reference', rel(bf16), '--quant', f'Q2_K={rel(q2k)}', '--out',
         rel(RUNS / 'planted-q2k'), '--noise-floor', rel(noise_path)] + common,
        RUNS / 'planted-q2k'))
    cases[-1]['model'] = {'path': rel(q2k), 'sha256': sha256(q2k), 'bytes': q2k.stat().st_size,
                          'quantizeCommand': q2k_cmd}

    # (b) Q8_0 with one tensor perturbed (written with gguf-py)
    pert = planted_dir / 'LFM3-1.7B-Q8_0-perturbed.gguf'
    if not pert.is_file():
        gguf_mod(models['Q8_0'], pert, perturb_tensor=PERTURB_TENSOR)
    cases.append(run_planted(
        'q8-perturbed', f'Q8_0 copy with tensor {PERTURB_TENSOR} perturbed (int8 signs flipped)',
        ['run', '--reference', rel(bf16), '--quant', f'Q8_0-perturbed={rel(pert)}', '--out',
         rel(RUNS / 'planted-perturbed'), '--noise-floor', rel(noise_path)] + common,
        RUNS / 'planted-perturbed'))
    cases[-1]['model'] = {'path': rel(pert), 'sha256': sha256(pert), 'bytes': pert.stat().st_size,
                          'perturbedTensor': PERTURB_TENSOR,
                          'source': {'path': rel(models['Q8_0']), 'sha256': sha256(models['Q8_0'])}}

    # (c) Q8_0 with a wrong chat template
    tpl = planted_dir / 'LFM3-1.7B-Q8_0-wrongtemplate.gguf'
    if not tpl.is_file():
        gguf_mod(models['Q8_0'], tpl, new_template=WRONG_TEMPLATE)
    cases.append(run_planted(
        'wrong-template', 'Q8_0 copy with a wrong chat_template (no <think> prefill, no tools block)',
        ['run', '--reference', rel(bf16), '--quant', f'Q8_0-wrongtemplate={rel(tpl)}', '--out',
         rel(RUNS / 'planted-wrongtemplate'), '--noise-floor', rel(noise_path), '--chat'] + common,
        RUNS / 'planted-wrongtemplate'))
    cases[-1]['model'] = {'path': rel(tpl), 'sha256': sha256(tpl), 'bytes': tpl.stat().st_size,
                          'wrongTemplate': WRONG_TEMPLATE,
                          'source': {'path': rel(models['Q8_0']), 'sha256': sha256(models['Q8_0'])}}

    # (d) wrong reference model: Q3_K_M reference pack, Q8_0 quant
    cases.append(run_planted(
        'wrong-model', 'wrong reference model: reference pack built from Q3_K_M, Q8_0 scored against it',
        ['run', '--reference', rel(models['Q3_K_M']), '--quant', f'Q8_0={rel(models["Q8_0"])}',
         '--out', rel(RUNS / 'planted-wrongmodel')] + common,
        RUNS / 'planted-wrongmodel'))
    cases[-1]['reference'] = {'path': rel(models['Q3_K_M']), 'sha256': sha256(models['Q3_K_M'])}
    cases[-1]['quant'] = {'path': rel(models['Q8_0']), 'sha256': sha256(models['Q8_0'])}

    return {'cases': cases, 'allCaught': all(c['caught'] for c in cases),
            'thresholdsFile': CONFIG, 'thresholdsSha256': sha256(ROOT / CONFIG)}


# ------------------------------------------------------------ 4. kld agreement

def read_base_logits(path):
    """llama-perplexity --kl-divergence-base file -> (n_ctx, n_vocab, n_chunk, tokens)."""
    with open(path, 'rb') as f:
        magic = f.read(8)
        if magic != b'_logits_':
            raise SystemExit(f'{path}: not a _logits_ file (magic {magic!r})')
        n_ctx = struct.unpack('<i', f.read(4))[0]
        n_vocab = struct.unpack('<i', f.read(4))[0]
        n_chunk = struct.unpack('<i', f.read(4))[0]
        raw = f.read(n_chunk * n_ctx * 4)
    tokens = np.frombuffer(raw, dtype='<i4').reshape(n_chunk, n_ctx)
    return n_ctx, n_vocab, n_chunk, tokens


def parse_kl_stats(text):
    def grab(pattern):
        m = re.search(pattern, text)
        return float(m.group(1)) if m else None
    return {
        'meanKld': grab(r'Mean\s+KLD:\s+([-0-9.eE+]+)'),
        'maxKld': grab(r'Maximum KLD:\s+([-0-9.eE+]+)'),
        'medianKld': grab(r'Median\s+KLD:\s+([-0-9.eE+]+)'),
        'sameTopPct': grab(r'Same top p:\s+([-0-9.eE+]+)'),
        'pplRatio': grab(r'Mean PPL\(Q\)/PPL\(base\)\s*:\s+([-0-9.eE+]+)'),
    }


def step_kld_agreement(bf16, models, gpu):
    out = RUNS / 'kl'
    out.mkdir(parents=True, exist_ok=True)
    base_bin = out / 'base.bin'
    base_argv = [PERPLEXITY, '-m', bf16, '-f', KL_TEXT, '-c', KL_CTX, '-b', KL_BATCH,
                 '-t', THREADS, '-ngl', '99', '--kl-divergence-base', base_bin]
    rc, so, se = run_cmd(base_argv)
    if rc != 0 or not base_bin.is_file():
        raise SystemExit(f'llama-perplexity base failed ({rc}): {se[-800:]}')
    n_ctx, n_vocab, n_chunk, tokens = read_base_logits(base_bin)
    first = n_ctx // 2
    positions_per_chunk = n_ctx - 1 - first
    prompts = {'prompts': [{'id': f'c{c}', 'prompt_ids': [int(t) for t in tokens[c][:first + 1]],
                            'reference': [int(t) for t in tokens[c][first + 1:]]}
                           for c in range(n_chunk)]}
    prompts_path = out / 'kl.force.json'
    prompts_path.write_text(json.dumps(prompts), encoding='utf-8')

    ours = {}
    ref_engine = None
    for k in (K, KL_K_TIGHT):
        ref_parsed = engine.run(BIN, 'force', bf16, prompts_path, out / f'bf16-k{k}.jsonl', k=k,
                                chat=False, threads=THREADS, ngl=99)
        if ref_engine is None:
            ref_engine = engine.provenance(ref_parsed['header'], THREADS, 99, gpu=gpu)
        ref_arr = engine.positions_to_arrays(ref_parsed)
        n = ref_arr['token'].size
        for name in ('Q4_K_M', 'Q8_0'):
            q_parsed = engine.run(BIN, 'force', models[name], prompts_path,
                                  out / f'{name}-k{k}.jsonl', k=k, chat=False, threads=THREADS, ngl=99)
            q_arr = engine.positions_to_arrays(q_parsed)
            if not np.array_equal(q_arr['token'], ref_arr['token']):
                raise SystemExit(f'KL run: {name} force tokens differ from the reference tokens')
            kld = [metrics.position_kld(ref_arr['topk_ids'][i], ref_arr['topk_logprobs'][i],
                                        q_arr['topk_ids'][i], q_arr['topk_logprobs'][i])
                   for i in range(n)]
            agree = float(np.mean(ref_arr['topk_ids'][:, 0] == q_arr['topk_ids'][:, 0]))
            ours.setdefault(name, {})[str(k)] = {
                'meanKld': float(np.mean(kld)), 'maxKld': float(np.max(kld)),
                'top1Pct': 100.0 * agree, 'positions': int(n)}

    llama = {}
    for name in ('Q4_K_M', 'Q8_0'):
        argv = [PERPLEXITY, '-m', models[name], '-f', KL_TEXT, '-c', KL_CTX, '-b', KL_BATCH,
                '-t', THREADS, '-ngl', '99', '--kl-divergence', '--kl-divergence-base', base_bin]
        rc, so, se = run_cmd(argv)
        if rc != 0:
            raise SystemExit(f'llama-perplexity kl {name} failed ({rc}): {se[-800:]}')
        stats = parse_kl_stats(so + '\n' + se)
        if stats['meanKld'] is None or stats['sameTopPct'] is None:
            raise SystemExit(f'cannot parse llama-perplexity KL stats for {name}')
        stats['command'] = cmd_str(argv)
        llama[name] = stats

    comparison = {}
    for name in ('Q4_K_M', 'Q8_0'):
        lp = llama[name]
        comparison[name] = {
            'llamaPerplexity': {'meanKld': lp['meanKld'], 'maxKld': lp['maxKld'],
                                'sameTopPct': lp['sameTopPct']},
            'oursK32': {'meanKld': ours[name][str(K)]['meanKld'],
                        'top1Pct': ours[name][str(K)]['top1Pct'],
                        'meanKldGap': ours[name][str(K)]['meanKld'] - lp['meanKld'],
                        'top1PctGap': ours[name][str(K)]['top1Pct'] - lp['sameTopPct']},
            'oursKTight': {'k': KL_K_TIGHT, 'meanKld': ours[name][str(KL_K_TIGHT)]['meanKld'],
                           'top1Pct': ours[name][str(KL_K_TIGHT)]['top1Pct'],
                           'meanKldGap': ours[name][str(KL_K_TIGHT)]['meanKld'] - lp['meanKld'],
                           'top1PctGap': ours[name][str(KL_K_TIGHT)]['top1Pct'] - lp['sameTopPct']},
        }
    tight_ok = all(abs(c['oursKTight']['meanKldGap']) <= max(0.002, 0.1 * c['llamaPerplexity']['meanKld'])
                   and abs(c['oursKTight']['top1PctGap']) <= 1.0
                   for c in comparison.values())
    ordered = (comparison['Q8_0']['llamaPerplexity']['meanKld']
               < comparison['Q4_K_M']['llamaPerplexity']['meanKld'])
    return {
        'text': {'file': rel(KL_TEXT), 'sha256': sha256(KL_TEXT), 'bytes': KL_TEXT.stat().st_size},
        'context': {'nCtx': n_ctx, 'nBatch': KL_BATCH, 'nVocab': n_vocab, 'chunks': n_chunk,
                    'positionsPerChunk': positions_per_chunk,
                    'positions': n_chunk * positions_per_chunk,
                    'layout': 'force prompt = chunk tokens[0..n_ctx/2], reference = tokens[n_ctx/2+1..n_ctx-1]'},
        'base': {'model': rel(bf16), 'sha256': sha256(bf16), 'command': cmd_str(base_argv)},
        'llamaPerplexity': llama,
        'ours': ours,
        'comparison': comparison,
        'orderedQ8BetterThanQ4': ordered,
        'agrees': bool(tight_ok and ordered),
        'engine': ref_engine,
        'gapExplanation': [
            'Our mean KLD is a lower bound from the stored top-k (coarsened lumped tail); '
            'llama-perplexity sums the full vocabulary. Raising k from 32 to 512 closes most of the gap.',
            'llama-perplexity sums only base tokens with log p_base > -16 (p_base > 1.1e-7); '
            'our top-k includes the largest base tokens without that cut.',
            'Context/batching differs slightly: llama-perplexity decodes each 512-token chunk with '
            'logits requested from position 256 on, and the base log-probs are stored as uint16; '
            'our force pass decodes 511 tokens in one batch (one token shorter) and keeps float64 '
            'top-k log-probs, so rounding differs at the 1e-4 level.',
            'Same-top-token % agrees because both compare the full-vocab argmax with the reference argmax.',
        ],
    }


# --------------------------------------------------------------------- 5. speed

def make_speed_prompts():
    """Write workloads/speed-200.json (200 prompts) deterministically when missing."""
    if SPEED_PROMPTS.is_file():
        return
    base = json.loads(PROMPTS.read_text(encoding='utf-8'))['prompts']
    pool = [p['prompt'] if isinstance(p, dict) else str(p) for p in base]
    for wl in WORKLOADS:
        for line in (ROOT / wl).read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            case = json.loads(line)
            if isinstance(case.get('prompt'), str):
                pool.append(case['prompt'])
            else:
                users = [m.get('content', '') for m in case.get('messages') or []
                         if m.get('role') == 'user']
                if users:
                    pool.append(users[-1])
    entries = [{'id': f's{i:03d}', 'prompt': pool[i % len(pool)]} for i in range(SPEED_COUNT)]
    SPEED_PROMPTS.write_text(json.dumps({'prompts': entries}, ensure_ascii=False, indent=1),
                             encoding='utf-8')


def step_speed(bf16, models, gpu):
    make_speed_prompts()
    out = RUNS / 'speed'
    out.mkdir(parents=True, exist_ok=True)
    pack_dir = out / 'refpack'
    t0 = time.monotonic()
    manifest = refpack.build_refpack(bf16, SPEED_PROMPTS, pack_dir, k=K, steps=SPEED_STEPS,
                                     threads=THREADS, ngl=99, reference_logits='force', gpu=gpu)
    refpack_wall = time.monotonic() - t0
    rows = {}
    for name in ('Q8_0', 'Q4_K_M', 'Q3_K_M'):
        rows[name] = {}
        for backend, ngl in (('cuda', 99), ('cpu', 0)):
            t0 = time.monotonic()
            res = scorer.score(pack_dir, models[name], workdir=out / f'score-{name}-{backend}',
                               threads=THREADS, ngl=ngl, gpu=gpu)
            wall = time.monotonic() - t0
            positions = res['metrics']['positions']
            rows[name][backend] = {
                'wallSeconds': round(wall, 1),
                'positions': positions,
                'positionsPerSecond': round(positions / wall, 1),
                'withinThreeMinutes': wall < 180.0,
                'kldMean': res['metrics']['kld']['mean'],
                'engine': {'backend': res['engine']['backend'], 'threads': res['engine']['threads'],
                           'n_gpu_layers': res['engine']['n_gpu_layers'],
                           'gpu': res['engine']['gpu'], 'driver': res['engine']['driver']},
            }
    return {
        'prompts': {'file': rel(SPEED_PROMPTS), 'sha256': sha256(SPEED_PROMPTS),
                    'count': manifest['workload']['promptCount'],
                    'promptsSha256': manifest['workload']['promptsSha256'],
                    'steps': SPEED_STEPS, 'k': K,
                    'positions': manifest['workload']['positions']},
        'criterion': '200 prompts per quant in minutes on a laptop (teacher-forced force scoring)',
        'refpackWallSeconds': round(refpack_wall, 1),
        'quants': rows,
        'allWithinThreeMinutes': all(v['withinThreeMinutes'] for q in rows.values() for v in q.values()),
        'engine': manifest['engine'],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description='Validate the quant check tool itself (roadmap 6).')
    ap.add_argument('--out', default='docs/results/quant-check/validation.json')
    ap.add_argument('--only', default=None,
                    help='comma list of steps to re-run (ref, noise, planted, kld, speed); '
                         'the other steps are reused from --out when it exists')
    args = ap.parse_args(argv)
    only = {s.strip() for s in args.only.split(',') if s.strip()} if args.only else None
    step_keys = {'ref': 'refVsRef', 'noise': 'noiseFloor', 'planted': 'planted',
                 'kld': 'kldAgreement', 'speed': 'speed'}
    if only and not only <= set(step_keys):
        raise SystemExit(f'--only: unknown step(s) {sorted(only - set(step_keys))}')
    gpu = engine.gpu_info()
    if gpu is None:
        raise SystemExit('no GPU found (nvidia-smi failed); CUDA is required for this validation')
    for exe in (BIN, QUANTIZE, PERPLEXITY):
        if not exe.is_file():
            raise SystemExit(f'build first: {exe} not found (run scripts\\build_windows.cmd)')
    models_doc, models = load_models()
    bf16 = models['BF16']
    RUNS.mkdir(parents=True, exist_ok=True)
    created = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

    previous = None
    out_path = ROOT / args.out
    if only and out_path.is_file():
        previous = json.loads(out_path.read_text(encoding='utf-8'))
        if previous.get('format') != 'quantcheck-validation/1':
            raise SystemExit(f'{out_path}: not a quantcheck-validation/1 file')
    if previous is not None and 'ref' not in only:
        ref_doc = previous['steps']['refVsRef']
    else:
        print('== 1. reference vs reference', flush=True)
        ref_doc = step_ref_vs_ref(bf16, gpu)
    print(f"   identical={ref_doc['ok']} flips={ref_doc['flips']['total']} "
          f"kld={ref_doc['kld']['mean']}", flush=True)

    noise_path = RUNS / 'noise-floor.json'
    if previous is not None and 'noise' not in only:
        noise_doc = previous['steps']['noiseFloor']
    else:
        print('== 2. noise floor (threads 4/8/16/24, CPU vs CUDA, gen vs force)', flush=True)
        noise_doc = noise.measure(bf16, PROMPTS, noise_path, k=K, steps=STEPS,
                                  threads_list=(4, 8, 16, 24), include_cuda=True,
                                  base_backend='cuda', base_threads=THREADS, binary=BIN, gpu=gpu,
                                  workdir=RUNS / 'noise')
        print(f"   floor: kldMeanMax={noise_doc['floor']['kldMeanMax']:.6g} "
              f"flipMaxMargin={noise_doc['floor']['flipMaxMargin']:.4g} "
              f"confidentFlipRateMax={noise_doc['floor']['confidentFlipRateMax']:.5g}", flush=True)

    if previous is not None and 'planted' not in only:
        planted = previous['steps']['planted']
    else:
        print('== 3. planted degradations', flush=True)
        planted = step_planted(bf16, models, noise_path, gpu)
        for c in planted['cases']:
            print(f"   {c['name']}: exit={c['exitCode']} caught={c['caught']} "
                  f"failures={[f['metric'] for f in (c.get('verdict') or {}).get('failures', [])]}",
                  flush=True)

    if previous is not None and 'kld' not in only:
        kl = previous['steps']['kldAgreement']
    else:
        print('== 4. KLD agreement with llama-perplexity', flush=True)
        kl = step_kld_agreement(bf16, models, gpu)
        for name, c in kl['comparison'].items():
            print(f"   {name}: llama-perplexity KLD={c['llamaPerplexity']['meanKld']:.6f} "
                  f"top={c['llamaPerplexity']['sameTopPct']:.2f}% | ours k32 KLD={c['oursK32']['meanKld']:.6f} "
                  f"top={c['oursK32']['top1Pct']:.2f}% | ours k{KL_K_TIGHT} "
                  f"KLD={c['oursKTight']['meanKld']:.6f} top={c['oursKTight']['top1Pct']:.2f}%", flush=True)
        print(f"   agrees={kl['agrees']}", flush=True)

    if previous is not None and 'speed' not in only:
        speed = previous['steps']['speed']
    else:
        print('== 5. speed (200 prompts per quant)', flush=True)
        speed = step_speed(bf16, models, gpu)
        for name, rows in speed['quants'].items():
            print(f"   {name}: cuda {rows['cuda']['wallSeconds']}s, cpu {rows['cpu']['wallSeconds']}s",
                  flush=True)

    checks = {
        'refVsRef': bool(ref_doc['ok']),
        'noiseFloor': bool(noise_doc['selfCheck']['identical'] and len(noise_doc['configs']) >= 6),
        'plantedCaught': bool(planted['allCaught']),
        'kldAgreement': bool(kl['agrees']),
        'speedWithinMinutes': bool(speed['allWithinThreeMinutes']),
    }
    doc = {
        'format': 'quantcheck-validation/1',
        'createdUtc': created,
        'host': {'os': platform.platform(), 'machine': platform.machine(),
                 'cpu': platform.processor() or platform.machine(),
                 'python': platform.python_version(), 'gpu': gpu['name'], 'driver': gpu['driver']},
        'model': {'name': models_doc.get('model'), 'repo': models_doc.get('repo'),
                  'revision': models_doc.get('revision')},
        'provenance': {
            'weights': {name: {'path': rel(p), 'sha256': sha256(p), 'bytes': p.stat().st_size}
                        for name, p in models.items()},
            'llamaCommit': engine.llama_commit(),
            'buildFlags': engine.read_build_flags('build'),
            'backend': 'CUDA (n_gpu_layers=99) and CPU (n_gpu_layers=0)',
            'threads': THREADS,
            'gpu': gpu['name'], 'driver': gpu['driver'],
            'promptsFile': rel(PROMPTS), 'promptsSha256': sha256(PROMPTS),
            'thresholdsFile': CONFIG, 'thresholdsSha256': sha256(ROOT / CONFIG),
            'binary': {'path': rel(BIN), 'sha256': sha256(BIN)},
            'noiseFloorFile': rel(noise_path),
        },
        'checks': checks,
        'passed': all(checks.values()),
        'steps': {'refVsRef': ref_doc, 'noiseFloor': noise_doc, 'planted': planted,
                  'kldAgreement': kl, 'speed': speed},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8')
    print(f"checks: {checks}")
    print(f'wrote {out_path}')
    return 0 if doc['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())

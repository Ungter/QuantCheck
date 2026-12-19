"""Phase 2 run: BF16 reference pack(s) for tools/lfm3_prompts.json, score the quant set.

  python tools/qc_run.py [--k 32] [--steps 64] [--threads 8] [--ngl 99]
         [--chat both|off|on] [--out docs/results/quant-check/fidelity-lfm3.json]

Builds a BF16 reference pack (chat template off and on) under runs/quant-check/,
scores Q8_0, Q6_K, Q5_K_M, Q4_K_M and Q3_K_M with qc_logits force mode and
writes the fidelity summary with provenance and the expected KLD ranking
(Q8_0 < Q6_K < Q5_K_M < Q4_K_M < Q3_K_M). Exits non-zero on any failure.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import metrics, refpack, scorer  # noqa: E402

EXPECTED_ORDER = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M']
MAX_FLIP_EXAMPLES = 10


def trim_metrics(m):
    """Keep the committed summary small: cap flip examples, keep everything else."""
    out = dict(m)
    examples = m.get('flipExamples', [])
    confident = [e for e in examples if e['class'] == metrics.CONFIDENT]
    near = [e for e in examples if e['class'] == metrics.NEAR_TIE]
    out['flipExamples'] = (confident + near)[:MAX_FLIP_EXAMPLES]
    out['flipExamplesTotal'] = len(examples)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='docs/results/quant-check/models.json')
    ap.add_argument('--prompts', default='tools/lfm3_prompts.json')
    ap.add_argument('--out', default='docs/results/quant-check/fidelity-lfm3.json')
    ap.add_argument('--runs-dir', default='runs/quant-check')
    ap.add_argument('--bin', default='build/bin/qc_logits.exe')
    ap.add_argument('--k', type=int, default=32)
    ap.add_argument('--steps', type=int, default=64)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--ngl', type=int, default=99)
    ap.add_argument('--chat', choices=('both', 'off', 'on'), default='both')
    ap.add_argument('--llama-repo', default='third_party/llama.cpp')
    ap.add_argument('--build-dir', default='build')
    args = ap.parse_args()

    models = json.loads(Path(args.models).read_text(encoding='utf-8'))
    quants = models['quants']
    missing = [q for q in ['BF16'] + EXPECTED_ORDER if q not in quants]
    if missing:
        raise SystemExit(f'models manifest lacks {missing}')
    runs = Path(args.runs_dir)
    runs.mkdir(parents=True, exist_ok=True)
    chats = [False, True] if args.chat == 'both' else [args.chat == 'on']
    common = dict(binary=args.bin, threads=args.threads, ngl=args.ngl,
                  llama_repo=args.llama_repo, build_dir=args.build_dir)

    variants = []
    for chat in chats:
        tag = 'chat' if chat else 'plain'
        pack_dir = runs / f'refpack-bf16-{tag}'
        print(f'[{tag}] building BF16 reference pack -> {pack_dir}', flush=True)
        manifest = refpack.build_refpack(quants['BF16']['path'], args.prompts, pack_dir,
                                         k=args.k, steps=args.steps, chat=chat, **common)
        print(f"[{tag}] refpack: {manifest['workload']['positions']} positions, "
              f"k={manifest['workload']['k']}, backend={manifest['engine']['backend']}, "
              f"gpu={manifest['engine']['gpu']}", flush=True)
        quant_results = {}
        kld_by_quant = {}
        for name in EXPECTED_ORDER:
            t0 = time.monotonic()
            work = runs / f'score-{name}-{tag}'
            print(f'[{tag}] scoring {name}', flush=True)
            res = scorer.score(pack_dir, quants[name]['path'], workdir=work, **common)
            m = res['metrics']
            kld_by_quant[name] = m['kld']['mean']
            quant_results[name] = {
                'quant': res['quant'],
                'engine': res['engine'],
                'metrics': trim_metrics(m),
            }
            print(f"[{tag}] {name}: KLD={m['kld']['mean']:.6f} "
                  f"top1={m['top1Agreement']['agree']}/{m['top1Agreement']['total']} "
                  f"flips={m['flips']['total']} (near {m['flips']['nearTie']}, "
                  f"confident {m['flips']['confident']}) "
                  f"refLogprob={m['meanRefLogprob']['quant']:.4f} ({time.monotonic() - t0:.1f}s)",
                  flush=True)
        ranking = metrics.check_ranking(kld_by_quant, EXPECTED_ORDER)
        print(f"[{tag}] ranking holds={ranking['holds']} observed={ranking['observedOrder']}", flush=True)
        variants.append({
            'chat': chat,
            'referencePack': {
                'dir': pack_dir.as_posix(),
                'format': manifest['format'],
                'tool': manifest['tool'],
                'model': manifest['model'],
                'workload': manifest['workload'],
                'engine': manifest['engine'],
                'data': manifest['data'],
                'nVocab': manifest['nVocab'],
                'chatTemplate': manifest['chatTemplate'],
            },
            'quants': quant_results,
            'kldRanking': ranking,
        })

    overall = {}
    for name in EXPECTED_ORDER:
        vals = [v['quants'][name]['metrics']['kld']['mean'] for v in variants]
        overall[name] = sum(vals) / len(vals)
    out = {
        'format': 'quantcheck-fidelity/1',
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': models['model'],
        'repo': models['repo'],
        'revision': models['revision'],
        'llamaCommit': models['llamaCommit'],
        'promptsFile': args.prompts,
        'k': args.k,
        'steps': args.steps,
        'marginThreshold': metrics.DEFAULT_MARGIN_THRESHOLD,
        'kldMethod': metrics.KLD_METHOD,
        'expectedOrder': EXPECTED_ORDER,
        'overallMeanKld': overall,
        'overallRanking': metrics.check_ranking(overall, EXPECTED_ORDER),
        'variants': variants,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(f'wrote {out_path} ({out_path.stat().st_size} bytes); '
          f"overall ranking holds={out['overallRanking']['holds']} observed={out['overallRanking']['observedOrder']}")


if __name__ == '__main__':
    main()

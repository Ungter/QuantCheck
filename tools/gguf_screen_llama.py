"""Run stock llama.cpp and the CertHead-screened build on the same GGUF prompts.

Requires the patched llama.cpp checkout (tools/llama_patch/, CERTHEAD_SCREEN=1)
and build/llama_greedy linked against it. Runs the same prompts twice — dense
(screening off) and screened — compares the greedy token IDs, records per-run
wall time, and writes cache/gguf/screen_llama.json.

Validation (tools/llama_greedy_check.py) runs before anything is written: both
runs must cover every prompt with the expected prompt IDs and step count; the
dense run's step-0 marker must be a full logits row and the screened run's
exactly one finite logit (so stock llama.cpp never passes as screened), with a
finite score equal to the dense one, and the greedy token IDs must be identical
at every step. Failure exits 1 with `validation failed: …` and leaves --out
untouched; --validation-out writes the JSON report either way (including
`checks.pair.differingPositions`), and the result file carries it under
`validation`. Threads: CERTHEAD_THREADS (inherited by llama_greedy, default 24);
the result file's `threads` = {requested, explicit, effective}, effective being
the count the binary reported on stderr.

Usage: python tools/gguf_screen_llama.py [--gguf PATH] [--prompts N] [--steps 24]
                                         [--validation-out PATH]
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import llama_greedy_check as check


def parse(text):
    """llama_greedy stdout -> runs (check.parse_greedy also returns parse problems)."""
    return check.parse_greedy(text)[0]


def run(bin_path, gguf, steps, prompts, screen):
    """One llama_greedy run -> (stdout, stderr, seconds, returncode)."""
    t0 = time.perf_counter()
    res = subprocess.run(check.greedy_command(bin_path, gguf, steps, prompts), capture_output=True,
                         env=check.greedy_env(screen))
    dt = time.perf_counter() - t0
    return (res.stdout.decode('utf-8', errors='replace'), res.stderr.decode('utf-8', errors='replace'),
            dt, res.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--meta', default='cache/lfm3/meta.json')
    ap.add_argument('--bin', default='build/llama_greedy')
    ap.add_argument('--prompts', type=check.positive_int, default=16)
    ap.add_argument('--steps', type=check.steps_arg, default=24)
    ap.add_argument('--out', default='cache/gguf/screen_llama.json')
    ap.add_argument('--validation-out', help='write the JSON validation report here (pass or fail)')
    args = ap.parse_args()
    try:
        threads, meta, prompts, prompt_ids = check.prepare(args)
    except ValueError as exc:
        ap.error(str(exc))
    d_out, d_err, dt_dense, rc1 = run(args.bin, args.gguf, args.steps, prompts, screen=False)
    s_out, s_err, dt_screen, rc2 = run(args.bin, args.gguf, args.steps, prompts, screen=True)
    common = dict(steps=args.steps, prompts=prompts, prompt_ids=prompt_ids, vocab=meta.get('v'),
                  threads=threads['requested'], threads_explicit=threads['explicit'])
    dense, dense_rep = check.check_greedy_output(d_out, rc1, mode='dense', stderr_text=d_err, **common)
    screen, screen_rep = check.check_greedy_output(s_out, rc2, mode='screen', stderr_text=s_err, **common)
    # any greedy ID divergence (step 0 or later) fails; details stay in --validation-out
    pair = (check.compare_pair(dense, screen, require_identical=True)
            if dense_rep['ok'] and screen_rep['ok'] else None)
    report = check.combine(dense=dense_rep, screen=screen_rep, pair=pair)
    report['threads'] = check.thread_summary(threads, dense_rep, screen_rep)
    check.require(report, args.validation_out)
    positions = sum(len(r['tokens']) for r in dense)
    out = {
        'prompts': len(prompts), 'steps': args.steps, 'positions': positions,
        'denseSeconds': dt_dense, 'screenSeconds': dt_screen,
        'denseTokensPerSec': float(positions / dt_dense),
        'screenTokensPerSec': float(sum(len(r['tokens']) for r in screen) / dt_screen),
        'tokensIdentical': pair['tokensIdentical'],
        'differingPositions': pair['differingPositions'],
        'screenFiniteLogits': [r['step0']['finite'] for r in screen],
        'step0ScoreMatchesDense': pair['step0ScoreMatchesDense'],
        'denseRuns': dense, 'screenRuns': screen,
    }
    print(json.dumps({k: v for k, v in out.items() if k not in ('denseRuns', 'screenRuns')}, indent=1))
    Path(args.out).write_text(json.dumps(dict(out, threads=report['threads'], validation=report)),
                              encoding='utf-8')


if __name__ == '__main__':
    main()

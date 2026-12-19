"""Audit the certified bounds inside the patched llama.cpp run (CERTHEAD_SCREEN=1 CERTHEAD_AUDIT=1).

Runs the patched llama.cpp greedy binary on the prompts and aggregates the
`certhead:` stderr lines emitted per decoded token: interval violations against
llama.cpp's own Q6_K x Q8_K kernel score, worst bound use, survivors, fallbacks.

Validation (tools/llama_greedy_check.py): exactly prompts x steps audit lines,
zero interval violations AND zero pick mismatches, audited picks equal to the
stdout tokens, and the stdout must be a valid screened run (expected prompt IDs,
step count, one finite step-0 logit with a finite score) — a stock binary fails.
Failure exits 1 with `validation failed: …` and leaves --out untouched;
--validation-out writes the JSON report either way, and the result file carries
it under `validation`. Threads: CERTHEAD_THREADS (inherited, default 24).

Usage: python tools/gguf_audit_llama.py [--gguf PATH] [--prompts 16] [--steps 24]
                                        [--validation-out PATH]
"""
import argparse
import json
import subprocess
from pathlib import Path

import llama_greedy_check as check

LINE = check.AUDIT_LINE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--meta', default='cache/lfm3/meta.json')
    ap.add_argument('--bin', default='build/llama_greedy')
    ap.add_argument('--prompts', type=check.positive_int, default=16)
    ap.add_argument('--steps', type=check.steps_arg, default=24)
    ap.add_argument('--out', default='cache/gguf/audit_llama.json')
    ap.add_argument('--validation-out', help='write the JSON validation report here (pass or fail)')
    args = ap.parse_args()
    try:
        threads, meta, prompts, prompt_ids = check.prepare(args)
    except ValueError as exc:
        ap.error(str(exc))
    res = subprocess.run(check.greedy_command(args.bin, args.gguf, args.steps, prompts), capture_output=True,
                         env=check.greedy_env(screen=True, audit=True))
    err = res.stderr.decode('utf-8', errors='replace')
    runs, screen_rep = check.check_greedy_output(
        res.stdout.decode('utf-8', errors='replace'), res.returncode, mode='screen', steps=args.steps,
        prompts=prompts, prompt_ids=prompt_ids, vocab=meta.get('v'), stderr_text=err,
        threads=threads['requested'], threads_explicit=threads['explicit'])
    rows, problems = check.parse_audit(err)
    audit = check.check_audit(rows, prompts=len(prompts), steps=args.steps, parse_problems=problems,
                              tokens=[t for r in runs for t in (r['tokens'] or [])])
    report = check.combine(screen=screen_rep, audit=audit)
    report['threads'] = check.thread_summary(threads, screen_rep)
    check.require(report, args.validation_out)
    out = audit['summary']
    print(json.dumps(out, indent=1))
    Path(args.out).write_text(json.dumps(dict(out, validation=report), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

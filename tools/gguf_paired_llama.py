"""Paired llama.cpp trials: stock (dense) vs CertHead screening on the same GGUF (roadmap step 7).

Runs the same prompts and generation length in both modes, alternating the order
per round to cancel drift. Records wall time, tokens per second, peak RSS
(VmHWM sampled every 0.25 s, KiB) and the token IDs of every run.

Energy is opt-in: --energy-meter none (default, no meter read) or --energy-meter
rapl (Linux /sys/class/powercap CPU-package counters, see tools/energy.py).
Requesting rapl when no meter is available fails with a clear error.

Validation (tools/llama_greedy_check.py) runs on every run before anything is
written: each run must cover every prompt with the expected prompt IDs and step
count, the dense run must print a full logits row and the screened run exactly
one finite logit (so a stock build never passes as screened), an explicit
CERTHEAD_THREADS must be echoed by the binary, and in every round the screened
greedy token IDs must equal the dense ones at every step. Failure exits 1 with
`validation failed: …` and leaves --out untouched; --validation-out writes the
JSON report either way, and the result file carries it under `validation`.

Usage: python tools/gguf_paired_llama.py [--gguf PATH] [--prompts 4] [--steps 24] [--rounds 3]
                                          [--energy-meter none|rapl] [--validation-out PATH]
"""
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

import energy
import llama_greedy_check as check


def peak_rss_kb(pid):
    try:
        with open(f'/proc/{pid}/status', 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith('VmHWM:'):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def run(bin_path, gguf, steps, prompts, screen, meter=None):
    """One timed llama_greedy run; stdout and stderr are both captured for validation."""
    t0 = time.perf_counter()
    start_uj = meter.start() if meter is not None else None
    proc = subprocess.Popen(check.greedy_command(bin_path, gguf, steps, prompts), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=check.greedy_env(screen))
    streams = {'stdout': [], 'stderr': []}

    def reader(stream, chunks):
        while True:
            data = stream.read(65536)
            if not data:
                break
            chunks.append(data)

    readers = [threading.Thread(target=reader, args=(getattr(proc, k), v), daemon=True)
               for k, v in streams.items()]
    for th in readers:
        th.start()
    peak = 0
    try:
        while proc.poll() is None:
            peak = max(peak, peak_rss_kb(proc.pid))
            if meter is not None:
                meter.sample()
            time.sleep(0.25)
    except Exception:
        proc.kill()
        proc.wait()
        raise
    for th in readers:
        th.join(timeout=30)
    dt = time.perf_counter() - t0
    rc = proc.wait()
    joules = meter.stop(start_uj) if meter is not None else None
    text = {k: b''.join(v).decode('utf-8', errors='replace') for k, v in streams.items()}
    return {'seconds': dt, 'peakRssKb': peak, 'returncode': rc, 'energyJoules': joules, **text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--meta', default='cache/lfm3/meta.json')
    ap.add_argument('--bin', default='build/llama_greedy')
    ap.add_argument('--prompts', type=check.positive_int, default=4)
    ap.add_argument('--steps', type=check.steps_arg, default=24)
    ap.add_argument('--rounds', type=check.positive_int, default=3)
    ap.add_argument('--out', default='cache/gguf/paired_llama.json')
    ap.add_argument('--validation-out', help='write the JSON validation report here (pass or fail)')
    ap.add_argument('--energy-meter', choices=energy.METER_KINDS, default=energy.METER_NONE,
                    help='energy meter sampled around each run (default: none; '
                         'rapl = Linux /sys/class/powercap CPU-package counters)')
    args = ap.parse_args()
    try:
        meter = energy.open_meter(args.energy_meter)
    except energy.MeterError as exc:
        raise SystemExit(f'--energy-meter {args.energy_meter}: {exc}')
    try:
        threads, meta, prompts, prompt_ids = check.prepare(args)
    except ValueError as exc:
        ap.error(str(exc))
    common = dict(steps=args.steps, prompts=prompts, prompt_ids=prompt_ids, vocab=meta.get('v'),
                  threads=threads['requested'], threads_explicit=threads['explicit'])
    expected = args.steps * len(prompts)
    runs = {'dense': [], 'screen': []}
    checks, greedy_reports = {}, []

    def report():
        rep = check.combine(**checks)
        rep['threads'] = check.thread_summary(threads, *greedy_reports)
        return rep

    for r in range(args.rounds):
        order = ['dense', 'screen'] if r % 2 == 0 else ['screen', 'dense']
        greedy = {}
        for mode in order:
            res = run(args.bin, args.gguf, args.steps, prompts, screen=(mode == 'screen'), meter=meter)
            greedy[mode], rep = check.check_greedy_output(res.pop('stdout'), res['returncode'], mode=mode,
                                                          stderr_text=res.pop('stderr'), **common)
            checks[f'round{r}_{mode}'] = rep
            greedy_reports.append(rep)
            if not rep['ok']:
                check.require(report(), args.validation_out)
            toks = [t for g in greedy[mode] for t in g['tokens']]
            res.update(tokens=toks, tokensPerSec=len(toks) / res['seconds'] if res['seconds'] > 0 else 0.0,
                       joulesPerToken=energy.joules_per_token(res['energyJoules'], len(toks)))
            runs[mode].append(res)
            energy_note = ''
            if res['energyJoules'] is not None:
                energy_note = f' {res["energyJoules"]:.3f} J {res["joulesPerToken"]:.4f} J/tok'
            print(f'round {r} {mode}: {res["seconds"]:.1f}s {res["tokensPerSec"]:.3f} tok/s peak {res["peakRssKb"]} kB{energy_note}', flush=True)
        checks[f'round{r}_pair'] = check.compare_pair(greedy['dense'], greedy['screen'], require_identical=True)
        if not checks[f'round{r}_pair']['ok']:
            check.require(report(), args.validation_out)
    validation = report()
    check.require(validation, args.validation_out)
    gains = [(s['tokensPerSec'] / d['tokensPerSec'] - 1.0) * 100.0
             for d, s in zip(runs['dense'], runs['screen'])]
    fields = ('seconds', 'tokensPerSec', 'peakRssKb', 'tokens', 'energyJoules', 'joulesPerToken')
    out = {
        'prompts': len(prompts), 'steps': args.steps, 'rounds': args.rounds,
        'positionsPerRun': expected,
        'roundsWithIdenticalTokens': sum(checks[f'round{r}_pair']['tokensIdentical'] for r in range(args.rounds)),
        'roundGainPercent': gains,
        'energyMeter': energy.describe_meter(meter),
        'dense': {k: [x[k] for x in runs['dense']] for k in fields},
        'screen': {k: [x[k] for x in runs['screen']] for k in fields},
    }
    dm = float(np.median(out['dense']['tokensPerSec']))
    sm = float(np.median(out['screen']['tokensPerSec']))
    out['medianTokensPerSec'] = {'dense': dm, 'screen': sm, 'ratio': sm / dm}
    out['medianRoundGainPercent'] = float(np.median(gains))
    out['maxPeakRssKb'] = {'dense': max(out['dense']['peakRssKb']),
                           'screen': max(out['screen']['peakRssKb'])}
    out['medianEnergy'] = energy.paired_median_energy(runs['dense'], runs['screen'])
    out['threads'] = validation['threads']
    print(json.dumps({k: v for k, v in out.items() if k not in ('dense', 'screen')}, indent=1))
    Path(args.out).write_text(json.dumps(dict(out, validation=validation)), encoding='utf-8')


if __name__ == '__main__':
    main()

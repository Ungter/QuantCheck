"""Acceptance checks for Quant check on this machine (CUDA).

Runs the Python suite, the viewer tests and build, a small real CLI run
(one preset, Q8_0 + Q3_K_M) with the expected exit codes 0 / 1 / 2,
verify-receipt on the new and the committed receipt, the TUI (headless replay of
the committed demo with its recorded exit code, exit 2 without a TTY) and a
provenance scan of docs/results/quant-check/**/*.json. Writes runs/accept/summary.json and prints
a compact summary. Exit 0 when every check matches its expected exit code.

Usage: python tools/qc_accept.py [--out runs/accept] [--skip-viewer] [--skip-gpu]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
NPM = 'npm.cmd' if os.name == 'nt' else 'npm'
TUI_DEMO = 'docs/results/quant-check/tui/run-lfm3'
PROVENANCE = {
    'sha256': ('sha256',),
    'llamaCommit': ('llamacommit', 'llama_commit', 'commit'),
    'buildFlags': ('buildflags', 'build_flags', 'build'),
    'backend': ('backend',),
    'threads': ('threads',),
    'gpu': ('gpu', 'device'),
    'driver': ('driver',),
}


def run_check(name, argv, expect, cwd=ROOT, tail=12):
    t0 = time.perf_counter()
    try:
        res = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, encoding='utf-8',
                             errors='replace', env={**os.environ, 'CI': '1'})
        code, out = res.returncode, (res.stdout or '') + (res.stderr or '')
    except OSError as e:
        code, out = None, f'failed to start: {e}'
    lines = [ln for ln in out.splitlines() if ln.strip()]
    return {'name': name, 'cmd': ' '.join(str(a) for a in argv), 'cwd': str(Path(cwd).relative_to(ROOT)) or '.',
            'exit': code, 'expect': expect, 'ok': code == expect,
            'seconds': round(time.perf_counter() - t0, 1), 'tail': lines[-tail:]}


def recorded_exit(run_dir):
    """Exit code a recorded run ended with (last event of its events.jsonl; 2 without a verdict)."""
    try:
        lines = (Path(run_dir) / 'events.jsonl').read_text(encoding='utf-8').splitlines()
        last = json.loads(lines[-1])
    except (OSError, ValueError, IndexError):
        return 2
    return last.get('exitCode', 2) if last.get('type') == 'verdict' else 2


def keys_of(obj, acc):
    if isinstance(obj, dict):
        for k, v in obj.items():
            acc.add(str(k).lower())
            keys_of(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            keys_of(v, acc)
    return acc


def provenance_scan(results_dir):
    """Per-file provenance check. Keys are matched anywhere in the document (flat or nested).

    A document may list fields that do not apply to it in a top-level `provenanceNa` array
    (e.g. a weights manifest has no backend/threads/gpu/driver); those fields are skipped."""
    rows = []
    for path in sorted(results_dir.rglob('*.json')):
        try:
            doc = json.loads(path.read_text(encoding='utf-8'))
            keys = keys_of(doc, set())
        except (OSError, ValueError) as e:
            rows.append({'file': path.relative_to(ROOT).as_posix(), 'error': str(e), 'missing': list(PROVENANCE)})
            continue
        na = doc.get('provenanceNa') if isinstance(doc, dict) else None
        na = {str(x).lower() for x in na} if isinstance(na, list) else set()
        missing = [field for field, names in PROVENANCE.items()
                   if field.lower() not in na and not any(any(n in k for n in names) for k in keys)]
        rows.append({'file': path.relative_to(ROOT).as_posix(), 'missing': missing})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/accept')
    ap.add_argument('--skip-viewer', action='store_true')
    ap.add_argument('--skip-gpu', action='store_true')
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors='replace')
    out = ROOT / args.out
    run_dir = out / 'run'
    if run_dir.exists():
        shutil.rmtree(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    qc = [PY, '-m', 'quantcheck']
    checks = [run_check('python suite', [PY, '-m', 'unittest', 'discover', '-s', 'test', '-p', 'test_*.py'], 0)]
    if not args.skip_viewer:
        viewer = ROOT / 'web-viewer'
        checks.append(run_check('viewer npm test', [NPM, 'test'], 0, cwd=viewer))
        checks.append(run_check('viewer npm run build', [NPM, 'run', 'build'], 0, cwd=viewer))
    if not args.skip_gpu:
        checks.append(run_check('run: json-extract, Q8_0+Q3_K_M, CUDA, quantcheck.toml (expect pass)', qc + [
            'run', '--models', 'docs/results/quant-check/models.json', '--quants', 'Q8_0,Q3_K_M',
            '--prompts', 'tools/lfm3_prompts.json', '--workloads', 'workloads/json-extract.jsonl',
            '--backend', 'cuda', '--threads', '8', '--out', run_dir.relative_to(ROOT).as_posix(),
            '--config', 'quantcheck.toml'], 0))
        checks.append(run_check('report: same run, strict thresholds (expect fail)', qc + [
            'report', '--run', run_dir.relative_to(ROOT).as_posix(), '--max-kld', '1e-9',
            '--max-confident-flip-rate', '0', '--max-outcome-regressions', '0',
            '--out', (out / 'strict-report.json').relative_to(ROOT).as_posix()], 1))
        checks.append(run_check('verify-receipt: new run', qc + [
            'verify-receipt', '--receipt', (run_dir / 'receipt.json').relative_to(ROOT).as_posix()], 0))
    checks.append(run_check('verify-receipt: committed lfm3-cuda', qc + [
        'verify-receipt', '--receipt', 'docs/results/quant-check/lfm3-cuda/receipt.json'], 0))
    checks.append(run_check('report: missing run dir (expect usage error)', qc + [
        'report', '--run', (out / 'does-not-exist').relative_to(ROOT).as_posix(), '--config', 'quantcheck.toml'], 2))
    checks.append(run_check(f'tui: headless replay of {TUI_DEMO} (expect the recorded exit code)', qc + [
        'tui', '--replay', TUI_DEMO, '--exit-on-done', '--headless'], recorded_exit(ROOT / TUI_DEMO)))
    checks.append(run_check('tui: no TTY (expect usage error)', qc + ['tui', '--replay', TUI_DEMO], 2))
    prov = provenance_scan(ROOT / 'docs' / 'results' / 'quant-check')
    summary = {'format': 'quantcheck-accept/1', 'ok': all(c['ok'] for c in checks), 'checks': checks,
               'provenance': prov}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    for c in checks:
        print(f"{'OK  ' if c['ok'] else 'FAIL'} {c['name']}: exit {c['exit']} (expect {c['expect']}), {c['seconds']}s")
        if not c['ok']:
            for ln in c['tail']:
                print(f'      {ln}')
    for row in prov:
        if row['missing']:
            print(f"PROV {row['file']}: missing {', '.join(row['missing'])}")
    print(f"summary: {(out / 'summary.json').relative_to(ROOT).as_posix()}: {'all checks OK' if summary['ok'] else 'some checks FAILED'}")
    return 0 if summary['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())

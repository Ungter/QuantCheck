"""Package a recorded run as a committed, GPU-free TUI demo replay.

Copies <run>/events.jsonl with replay.trim_tops (agreeing positions keep the
reference top-1 and quant top-2, flips keep their top-5; every number the TUI
shows is unchanged and checked), the run's report.json and receipt.json and the
recorded noise floor file, and writes a short README.md. Fails (exit 1) when
the folded replay differs from the recorded run or the directory exceeds
--max-bytes.

    python tools/qc_tui_demo.py --run runs/quant-check/tui-demo \
        --out docs/results/quant-check/tui/run-lfm3
    python -m quantcheck tui --replay docs/results/quant-check/tui/run-lfm3
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from quantcheck import replay  # noqa: E402
from quantcheck.events import EVENTS_FILE, EventError  # noqa: E402
from quantcheck.tui.state import RunState  # noqa: E402

MAX_BYTES = 2_000_000
COPIED = ('report.json', 'receipt.json')


def fold(evs):
    st = RunState()
    for ev in evs:
        st.apply(ev)
    return st


def shown(st):
    """What the TUI shows of a run, for the before/after check."""
    rows = {k: (r.summary, r.positions, r.agree, r.near, r.confident, r.regressions, r.passed, r.failures)
            for k, r in st.rows.items()}
    return rows, {k: st.flips_for(k) for k in st.rows}, {k: st.cases_for(k) for k in st.rows}, st.verdict


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--run', required=True, help='recorded run directory (events.jsonl, report.json, receipt.json)')
    ap.add_argument('--out', required=True, help='demo replay directory to write')
    ap.add_argument('--max-bytes', type=int, default=MAX_BYTES)
    ap.add_argument('--note', action='append', default=[], help='extra README bullet (repeatable)')
    args = ap.parse_args(argv)
    run, out = Path(args.run), Path(args.out)
    try:
        evs = replay.load_events(run / EVENTS_FILE)
    except EventError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    missing = [n for n in COPIED if not (run / n).is_file()]
    if missing:
        print(f"error: {run} has no {', '.join(missing)} (run with --config writes them)", file=sys.stderr)
        return 2
    trimmed = replay.trim_tops(evs)
    if shown(fold(trimmed)) != shown(fold(evs)):
        print('error: the trimmed replay would show different numbers', file=sys.stderr)
        return 1
    prov = evs[0]['provenance']
    out.mkdir(parents=True, exist_ok=True)
    text = replay.dump_events(trimmed)
    (out / EVENTS_FILE).write_text(text, encoding='utf-8', newline='\n')
    for name in COPIED:
        shutil.copyfile(run / name, out / name)
    floor = prov.get('noiseFloor')
    if floor:
        if not Path(floor).is_file():
            print(f'error: recorded noise floor {floor} not found', file=sys.stderr)
            return 2
        shutil.copyfile(floor, out / Path(floor).name)
    if replay.load_events(out / EVENTS_FILE) != trimmed:
        print('error: written events.jsonl does not read back', file=sys.stderr)
        return 1
    full = len(replay.dump_events(evs).encode('utf-8'))
    positions = sum(1 for e in evs if e['type'] == 'position')
    v = evs[-1]
    verdict = (f"{'PASS' if v.get('passed') else 'FAIL'}, smallest passing quant {v.get('smallestQuant')}, "
               f"exit {v.get('exitCode')}") if v['type'] == 'verdict' else f"{v['type']}, exit 2"
    readme = (
        '# TUI demo replay (LFM3-1.7B)\n\n'
        '`python -m quantcheck tui --replay docs/results/quant-check/tui/run-lfm3` plays this run without a '
        'GPU or models (`--speed 10` faster, `--headless --exit-on-done` for CI).\n\n'
        f"- Recorded (the equivalent `run` command a live `tui` stores): `{prov.get('command')}` "
        f"({prov.get('createdUtc')}, "
        f"{(prov.get('gpu') or {}).get('name')}, driver {(prov.get('gpu') or {}).get('driver')}, "
        f"llama.cpp `{(prov.get('llamaCommit') or '')[:12]}`).\n"
        f"- {len(evs):,} events, {positions:,} scored positions; verdict {verdict}.\n"
        f"- `events.jsonl` trimmed by `tools/qc_tui_demo.py` ({full:,} → {len(text.encode('utf-8')):,} bytes): "
        'positions where forced token, reference top-1 and quant top-1 agree keep the reference top-1 and '
        'quant top-2 only; flips keep their top-5. Every other field is as recorded.\n'
        '- `report.json`, `receipt.json`: the first backend\'s report and receipt as `run` wrote them '
        '(receipt paths point at the recording machine). '
        + (f'`{Path(floor).name}`: the noise floor the run used.\n' if floor else '\n')
        + ''.join(f'- {note}\n' for note in args.note))
    (out / 'README.md').write_text(readme, encoding='utf-8', newline='\n')
    sizes = {p.name: p.stat().st_size for p in sorted(out.iterdir()) if p.is_file()}
    total = sum(sizes.values())
    for name, n in sizes.items():
        print(f'{n:>10,}  {(out / name).as_posix()}')
    print(f'{total:>10,}  total (limit {args.max_bytes:,}); events {full:,} -> {sizes[EVENTS_FILE]:,} bytes')
    if total > args.max_bytes:
        print(f'error: {out} is {total:,} bytes, over --max-bytes {args.max_bytes:,}; record a smaller scope '
              '(fewer --steps or quants)', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

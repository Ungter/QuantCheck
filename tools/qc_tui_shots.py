"""Regenerate the TUI screenshots from the committed demo replay (no GPU, no models).

Scripted Textual pilot sessions over docs/results/quant-check/tui/run-lfm3, saved
with Textual's SVG export, plus PNG copies through headless Chrome. The PNGs are
committed; the SVGs are local intermediates (gitignored):

  tui-grid      the grid mid-run (replay held during CPU scoring) above the final verdict
  tui-flip      confident flip drill-down: reference vs quant top-5, margin, context
  tui-outcome   outcome regression drill-down with the first divergence
  tui-devices   CUDA vs CPU comparison judged against the noise floor

    python tools/qc_tui_shots.py [--replay DIR] [--out docs/results/quant-check/tui] [--size 150x40]
                                 [--chrome PATH] [--no-png]

Exit 1 when a file is over --max-kb or a scene is missing from the replay.
"""
import argparse
import asyncio
import io
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from quantcheck import cli, tui  # noqa: E402
from quantcheck.tui.sources import ReplaySource  # noqa: E402

REPLAY = 'docs/results/quant-check/tui/run-lfm3'
OUT = 'docs/results/quant-check/tui'
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
MAX_KB = 500
PNG_SCALES = (1.0, 0.85, 0.75, 0.6)
SETTLE = 0.3             # seconds before an export: pushed screens finish their first render
ROOT_TAG = re.compile(r'<svg class="rich-terminal" viewBox="0 0 ([\d.]+) ([\d.]+)" '
                      r'xmlns="http://www.w3.org/2000/svg">')


class ShotError(RuntimeError):
    pass


class HeldReplay(ReplaySource):
    """Replay without pauses that holds after `hold_at` events until resume():
    a frozen mid-run frame of the recorded run."""

    def __init__(self, events, hold_at, **kw):
        super().__init__(events, **kw)
        self.hold_at = hold_at
        self._resume = threading.Event()

    def resume(self):
        self._resume.set()

    def _play(self, q, stop):
        try:
            for i, ev in enumerate(self.events):
                if i == self.hold_at:
                    while not self._resume.wait(0.05):
                        if stop.is_set():
                            return
                if stop.is_set():
                    return
                q.put(ev)
        finally:
            q.put(None)


def make_app(replay_dir, hold_at=None):
    from quantcheck.tui.app import QuantCheckApp
    argv = ['tui', '--replay', str(replay_dir), '--speed', '0']
    args = cli.build_parser().parse_args(argv)
    evs, opts = tui._replay_options(args, argv)
    opts.update(exportDir=Path(tempfile.gettempdir()) / 'qc-tui-shots-export', exitOnDone=False, exitHold=0)
    if hold_at is None:
        source = ReplaySource(evs, speed=None, origin=opts['origin'])
    else:
        source = HeldReplay(evs, hold_at, speed=None, origin=opts['origin'])
    app = QuantCheckApp(source, opts)
    app._original_stdout = app._original_stderr = io.StringIO()    # headless echo off
    return evs, source, app


async def wait_for(pilot, cond, what, timeout=60):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise ShotError(f'timed out waiting for {what}')
        await pilot.pause(0.05)
    await pilot.pause()


async def snap(pilot, app, title):
    """Export the screen once a pushed screen and its footer have rendered."""
    await pilot.pause(SETTLE)
    await pilot.pause()
    return app.export_screenshot(title=title)


async def select(pilot, app, key, prompt=None):
    from textual.widgets import DataTable
    app.query_one('#grid', DataTable).move_cursor(row=app.state.order.index(key))
    await pilot.pause()
    if prompt is not None:
        app.strip_prompt = prompt
        app._render_strip()
        await pilot.pause()


def busiest_prompt(state, key):
    """Prompt of a row with the most confident (then near-tie) flips."""
    def score(p):
        pos = state.positions_of(key, p)
        return (sum(x['flip'] == 'confident' for x in pos), sum(x['flip'] == 'near_tie' for x in pos), -p)
    return max(state.prompts_of(key), key=score)


def mid_title(backend):
    """Window title of the held mid-run frame: it is a replay (header says REPLAY)."""
    return f'quant check · replay, mid-run ({backend.upper()} scoring)'


def hold_index(evs):
    """Event index of the mid-run frame: the middle quant on the second backend,
    halfway through its prompts and through that prompt's positions."""
    start = evs[0]
    backend = start['backends'][-1]
    quant = start['quants'][len(start['quants']) // 2]
    pos = [i for i, e in enumerate(evs) if e['type'] == 'position'
           and (e['quant'], e['backend']) == (quant, backend)]
    if not pos:
        raise ShotError(f'no positions of {quant} on {backend} in the replay')
    return pos[len(pos) // 2], (quant, backend)


async def scene_grid(replay_dir, size):
    from quantcheck.events import EVENTS_FILE
    from quantcheck.replay import load_events
    hold, key = hold_index(load_events(Path(replay_dir) / EVENTS_FILE))
    evs, source, app = make_app(replay_dir, hold_at=hold)
    async with app.run_test(size=size) as pilot:
        await wait_for(pilot, lambda: len(app.state.events) == hold, 'the mid-run frame')
        await select(pilot, app, key)
        mid = await snap(pilot, app, mid_title(key[1]))
        source.resume()
        await wait_for(pilot, lambda: app.finished, 'the end of the replay')
        st = app.state
        failing = [k for k in st.order if k[1] == st.backends[0] and st.rows[k].passed is False]
        final_key = failing[0] if failing else st.order[0]
        await select(pilot, app, final_key, busiest_prompt(st, final_key))
        final = await snap(pilot, app, 'quant check · final verdict and exit code')
        await pilot.press('q')
    return {'tui-grid.svg': stack([mid, final])}


async def scene_flip(replay_dir, size):
    evs, source, app = make_app(replay_dir)
    async with app.run_test(size=size) as pilot:
        await wait_for(pilot, lambda: app.finished, 'the end of the replay')
        st = app.state
        rows = [k for k in st.order if k[1] == st.backends[0] and st.rows[k].confident]
        if not rows:
            raise ShotError('no confident flip in the replay')
        key = next((k for k in rows if k[0] == 'Q4_K_M'), rows[0])
        await select(pilot, app, key)
        await pilot.press('f')
        await pilot.press('f')                    # filter: confident
        await pilot.pause()
        await pilot.press('enter')
        await pilot.pause()
        shot = await snap(pilot, app, 'quant check · confident flip')
        await pilot.press('q')
    return {'tui-flip.svg': shot}


async def scene_outcome(replay_dir, size):
    evs, source, app = make_app(replay_dir)
    async with app.run_test(size=size) as pilot:
        await wait_for(pilot, lambda: app.finished, 'the end of the replay')
        st = app.state
        keys = sorted(st.order, key=lambda k: st.backends.index(k[1]))
        key = next((k for k in keys if any(c['firstDivergence'] is not None
                                           for c in st.cases_for(k, 'regressions'))), None)
        if key is None:
            raise ShotError('no outcome regression with a divergence in the replay')
        await select(pilot, app, key)
        await pilot.press('o')
        await pilot.pause()
        await pilot.press('enter')                # regressions sort first
        await pilot.pause()
        shot = await snap(pilot, app, 'quant check · outcome regression')
        await pilot.press('q')
    return {'tui-outcome.svg': shot}


async def scene_devices(replay_dir, size):
    from textual.widgets import DataTable
    evs, source, app = make_app(replay_dir)
    async with app.run_test(size=size) as pilot:
        await wait_for(pilot, lambda: app.finished, 'the end of the replay')
        if len(app.state.backends) < 2:
            raise ShotError('single-backend replay: no device comparison')
        await pilot.press('d')
        await pilot.pause()
        screen = app.screen
        counts = [len(d['disagreements']) for d in screen.quant_rows]
        screen.query_one('#devq', DataTable).move_cursor(row=counts.index(max(counts)))
        await pilot.pause()
        shot = await snap(pilot, app, 'quant check · CUDA vs CPU')
        await pilot.press('q')
    return {'tui-devices.svg': shot}


def stack(svgs, gap=16):
    """One SVG with the given Textual exports one below the other."""
    parts, y, width = [], 0.0, 0.0
    for svg in svgs:
        m = ROOT_TAG.search(svg)
        if m is None:
            raise ShotError('unexpected SVG export (no rich-terminal root)')
        w, h = float(m[1]), float(m[2])
        parts.append(svg.replace(m[0], f'<svg class="rich-terminal" x="0" y="{y:g}" width="{w:g}" '
                                       f'height="{h:g}" viewBox="0 0 {w:g} {h:g}">', 1))
        y += h + gap
        width = max(width, w)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:g} {y - gap:g}">\n'
            + '\n'.join(parts) + '\n</svg>\n')


def svg_size(svg):
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    return math.ceil(float(m[1])), math.ceil(float(m[2]))


def to_png(svg_path, chrome, max_kb=MAX_KB):
    """PNG copy through headless Chrome; renders smaller (down to 0.6x) until it fits max_kb."""
    w, h = svg_size(svg_path.read_text(encoding='utf-8'))
    png = svg_path.with_suffix('.png').resolve()
    for scale in PNG_SCALES:
        png.unlink(missing_ok=True)
        res = subprocess.run([chrome, '--headless=new', '--disable-gpu', '--hide-scrollbars',
                              f'--force-device-scale-factor={scale:g}', f'--window-size={w},{h}',
                              f'--screenshot={png}', svg_path.resolve().as_uri()],
                             capture_output=True, text=True, errors='replace', timeout=180)
        if not png.is_file():
            raise ShotError(f'chrome wrote no {png.name} (exit {res.returncode}): {res.stderr.strip()[-300:]}')
        if png.stat().st_size <= max_kb * 1024:
            break
    return png


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--replay', default=REPLAY)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--size', default='150x40', help='terminal columns x rows')
    ap.add_argument('--chrome', default=CHROME)
    ap.add_argument('--no-png', action='store_true')
    ap.add_argument('--max-kb', type=int, default=MAX_KB)
    args = ap.parse_args(argv)
    cols, rows = (int(x) for x in args.size.lower().split('x'))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        for scene in (scene_grid, scene_flip, scene_outcome, scene_devices):
            for name, svg in asyncio.run(scene(args.replay, (cols, rows))).items():
                path = out / name
                path.write_text(svg, encoding='utf-8', newline='\n')
                written.append(path)
                if not args.no_png:
                    written.append(to_png(path, args.chrome, args.max_kb))
    except (ShotError, cli.CliError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    over = []
    for path in written:
        kb = path.stat().st_size / 1024
        shown = path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path
        print(f'{kb:7.1f} KB  {shown.as_posix()}')
        if kb > args.max_kb:
            over.append(path.name)
    if over:
        print(f"error: over {args.max_kb} KB: {', '.join(over)}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

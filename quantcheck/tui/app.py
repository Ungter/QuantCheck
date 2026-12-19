"""Textual app of the quant check TUI (imported only when Textual is installed).

Main screen: header (model, devices, llama.cpp commit, gate), activity line,
live grid (one row per quant and backend), token strip of the selected row,
verdict bar and key footer; drill-downs live in screens.py. Events arrive on
the source's queue and are folded into a RunState on a timer, so a live run
and a replay look the same.
"""
import json
import queue
import threading
import time
from pathlib import Path

from rich.console import Group
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.widgets import DataTable, Footer, Static

from .. import checks as qchecks
from .. import outcomes as qoutcomes
from .. import workloads as qworkloads
from ..events import TEXT_CLIP, EventError
from . import render as R
from .export import ExportError, backend_dirs, export_run
from .screens import DevicesScreen, FlipsScreen, OutcomesScreen
from .sources import ReplaySource
from .state import RunState, preset_name

POLL_SECONDS = 0.05
MAX_BATCH = 5000
SCREEN_REFRESH_SECONDS = 0.5
WIDE_COLUMNS = 130
EXIT_USAGE = 2

CSS = """
Screen { background: $background; }
#header { height: auto; padding: 0 1; background: $panel; }
#activity { height: 1; padding: 0 1; }
#grid { height: auto; max-height: 70%; min-height: 3; }
TokenStrip { height: 1fr; min-height: 4; padding: 0 1; border-top: solid $panel-lighten-2; }
TokenStrip:focus { border-top: solid $accent; background: $boost; }
#verdict { height: 1; padding: 0 1; background: $panel; }
.title { height: auto; padding: 0 1; background: $panel; }
.summary { height: auto; padding: 0 1; }
.hint { height: 1; padding: 0 1; color: $text-muted; }
.body { height: auto; padding: 1 2; }
#detail-scroll { height: 1fr; }
#flips, #cases { height: 1fr; }
#devq { height: auto; max-height: 14; }
#devpos { height: 1fr; }
"""


def _rk(key):
    return f'{key[0]}|{key[1]}'


class TokenStrip(Static):
    """Selected row: summary, gate result and its reference continuation coloured by flip class."""
    can_focus = True
    BINDINGS = [Binding('left', 'step(-1)', 'Prev prompt'), Binding('right', 'step(1)', 'Next prompt'),
                Binding('enter', 'app.flips', 'Flips', show=False)]

    def action_step(self, delta: int) -> None:
        self.app.step_prompt(delta)


class QuantCheckApp(App):
    TITLE = 'Quant check'
    CSS = CSS
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding('f', 'flips', 'Flips'),
        Binding('o', 'outcomes', 'Outcomes'),
        Binding('d', 'devices', 'Devices'),
        Binding('e', 'export', 'Export'),
        Binding('r', 'replay', 'Replay'),
        Binding('tab', 'focus_next', 'Panel'),
        Binding('q', 'quit_app', 'Quit'),
    ]

    def __init__(self, source, opts):
        super().__init__()
        self.source = source
        self.live_source = source if source.kind == 'live' else None
        self.opts = opts
        self.state = RunState()
        self.selected = None
        self.strip_prompt = None
        self.export_result = None
        self.export_error = None
        self.exporting = False
        self.stream_failure = None
        self._queue = None
        self._finished = False
        self._built = -1
        self._wide = None
        self._keys = {}
        self._exit_code = None
        self._exiting = False
        self._auto_exit = bool(opts.get('exitOnDone'))
        self._screen_refreshed = 0.0
        self._workload_cache = {}
        self._outcomes_cache = {}

    # -------------------------------------------------------------- layout
    def compose(self) -> ComposeResult:
        yield Static(id='header')
        yield Static(id='activity')
        yield DataTable(id='grid', cursor_type='row')
        yield TokenStrip(id='strip')
        yield Static(id='verdict')
        yield Footer()

    def on_mount(self):
        self._queue = self.source.start()
        self._update(set())
        self.query_one('#grid', DataTable).focus()
        self.set_interval(POLL_SECONDS, self._drain)

    def on_resize(self, event):
        if self._wide is not None and (self.size.width >= WIDE_COLUMNS) != self._wide:
            self._built = -1
            self._update(set())

    @property
    def finished(self):
        return self._finished

    def mode_label(self):
        if self.source.kind == 'live':
            return 'LIVE'
        speed = self.source.speed
        label = 'REPLAY ' + ('×max' if speed is None else f'×{speed:g}')
        return label + (' of the live run' if self.live_source is not None else '')

    def mode_note(self):
        if self.source.kind == 'live':
            return 'live run · q cancels' if not self._finished else 'live run · r replays it'
        origin = self.source.origin
        where = Path(str(origin)).parent.name if isinstance(origin, Path) else str(origin or '')
        return f"replay of {where}" + (' · r again' if self._finished else '')

    # --------------------------------------------------------------- events
    def _drain(self):
        q = self._queue
        if q is None:
            return
        dirty, n, ended = set(), 0, False
        try:
            while n < MAX_BATCH:
                try:
                    ev = q.get_nowait()
                except queue.Empty:
                    break
                if ev is None:
                    ended = True
                    break
                key = self.state.apply(ev)
                n += 1
                if key is not None:
                    dirty.add(key)
        except (EventError, KeyError, TypeError, ValueError) as exc:
            self.stream_failure = f'bad event stream: {exc}'
            self.source.stop()
            ended = True
        if ended:
            self._queue = None
            self._finished = True
        if n or ended:
            self._update(dirty, force_screen=ended)
        if ended:
            self._on_finished()

    def _on_finished(self):
        failure = self.stream_failure or getattr(self.source, 'failure', None)
        if failure and self.state.error is None:
            self.stream_failure = failure
            self._update(set(), force_screen=True)
        v = self.state.verdict
        if v is not None:
            word = 'PASS' if v['passed'] else ('FAIL' if v['gated'] else 'no gate')
            self.notify(f"{word} · exit {v['exitCode']}", title='Run finished', timeout=4)
        else:
            self.notify(self.state.error['message'] if self.state.error else (failure or 'no verdict'),
                        title='Run ended without a verdict · exit 2', severity='error', timeout=6)
        if self._auto_exit:
            self._auto_exit = False
            hold = float(self.opts.get('exitHold') or 0)
            if hold > 0:
                self.set_timer(hold, self.action_quit_app)
            else:
                self.call_after_refresh(self.action_quit_app)

    # -------------------------------------------------------------- drawing
    def _update(self, dirty, force_screen=False):
        state = self.state
        wide = self.size.width >= WIDE_COLUMNS
        table = self.query_one('#grid', DataTable)
        if state.structure != self._built or wide != self._wide:
            self._build_grid(table, wide)
            dirty = set(state.order)
        else:
            cols = [k for k, _ in R.grid_columns(state, wide)]
            for key in dirty:
                if key in state.rows:
                    cells = R.row_cells(state.rows[key], state, wide)
                    for c in cols:
                        table.update_cell(_rk(key), c, cells[c], update_width=True)
            if state.finished or self.stream_failure:
                for key in state.order:                    # every badge changes at the end
                    if key not in dirty:
                        table.update_cell(_rk(key), 'gate', R.row_badge(state.rows[key], state),
                                          update_width=True)
        self.query_one('#header', Static).update(R.header(state, self.mode_label()))
        self.query_one('#activity', Static).update(R.activity(state, self.mode_note(), self._finished))
        self.query_one('#verdict', Static).update(
            R.verdict_bar(state, self._finished, self.stream_failure))
        if self.selected is None or self.selected in dirty or force_screen:
            self._render_strip()
        now = time.monotonic()
        if len(self.screen_stack) > 1 and (force_screen or now - self._screen_refreshed > SCREEN_REFRESH_SECONDS):
            refresh = getattr(self.screen, 'refresh_data', None)
            if refresh is not None:
                self._screen_refreshed = now
                refresh()

    def _build_grid(self, table, wide):
        state = self.state
        cols = R.grid_columns(state, wide)
        table.clear(columns=True)
        for key, label in cols:
            table.add_column(label, key=key)
        self._keys = {}
        for key in state.order:
            cells = R.row_cells(state.rows[key], state, wide)
            table.add_row(*[cells[c] for c, _ in cols], key=_rk(key))
            self._keys[_rk(key)] = key
        self._built, self._wide = state.structure, wide
        if self.selected not in state.rows:
            self.selected = state.order[0] if state.order else None
            self.strip_prompt = None
        if self.selected is not None:
            table.move_cursor(row=state.order.index(self.selected))

    def strip_view(self):
        """(row key, prompt) the token strip shows: the chosen prompt, else the latest one."""
        key = self.selected
        prompts = self.state.prompts_of(key) if key else []
        if not prompts:
            return key, None
        prompt = self.strip_prompt if self.strip_prompt in prompts else \
            self.state.last_prompt.get(key, prompts[-1])
        return key, prompt

    def _render_strip(self):
        strip = self.query_one('#strip', TokenStrip)
        key, prompt = self.strip_view()
        if key is None or key not in self.state.rows:
            strip.update(Text('token strip · waiting for the first scored positions', style=R.MUTED))
            return
        row = self.state.rows[key]
        parts = [R.row_summary(row, self.state)]
        gate = R.gate_line(row)
        if gate is not None:
            parts.append(gate)
        if prompt is None:
            parts.append(R.strip_title(row, None, 0, 0, []))
        else:
            prompts = self.state.prompts_of(key)
            positions = self.state.positions_of(key, prompt)
            parts.append(R.strip_title(row, self.state.labels.get(prompt, f'p{prompt}'),
                                       prompts.index(prompt), len(prompts), positions))
            parts.append(R.token_strip(positions))
            if len(prompts) > 1:
                parts.append(Text(''))
                parts.append(R.prompt_overview(
                    [(self.state.labels.get(p, f'p{p}'), self.state.positions_of(key, p), p == prompt)
                     for p in prompts]))
        strip.update(Group(*parts))

    def step_prompt(self, delta):
        key, prompt = self.strip_view()
        if prompt is None:
            return
        prompts = self.state.prompts_of(key)
        self.strip_prompt = prompts[(prompts.index(prompt) + delta) % len(prompts)]
        self._render_strip()

    def on_data_table_row_highlighted(self, event):
        if event.data_table.id != 'grid' or event.row_key is None:
            return
        key = self._keys.get(event.row_key.value)
        if key is not None and key != self.selected:
            self.selected = key
            self.strip_prompt = None
            self._render_strip()

    def on_data_table_row_selected(self, event):
        if event.data_table.id == 'grid':
            self.action_flips()

    # -------------------------------------------------------------- helpers
    def noise_floor(self):
        doc = self.opts.get('noiseFloor')
        return doc.get('floor') if isinstance(doc, dict) else None

    def backend_dir(self, backend):
        backends = (self.state.start or {}).get('backends') or [backend]
        return dict(backend_dirs(self.opts['runDir'], backends)).get(backend)

    def case_info(self, case):
        """(check spec, {'ref', 'quant'} reasons, note, recomputed sides) of an outcome
        case: the check from the recorded workload file (sha256 must still match),
        reasons from the run's outcomes.json, else re-evaluated on the event text when
        it was not clipped (those sides are listed in `recomputed`)."""
        check, note = None, None
        wl = next((w for w in self.state.provenance.get('workloads') or []
                   if isinstance(w, dict) and preset_name(w.get('file', '')) == case['preset']), None)
        if wl is None:
            note = 'workload file not recorded in the run'
        else:
            path = wl['file']
            if path not in self._workload_cache:
                try:
                    self._workload_cache[path] = qworkloads.load_workload(path)
                except (qworkloads.WorkloadError, OSError) as exc:
                    self._workload_cache[path] = str(exc)
            loaded = self._workload_cache[path]
            if isinstance(loaded, str):
                note = f'cannot read {path}: {loaded}'
            elif loaded['sha256'] != wl.get('sha256'):
                note = f'{path} changed since the run (sha256 differs), check not shown'
            else:
                spec = next((c for c in loaded['cases'] if c['id'] == case['id']), None)
                check = spec['check'] if spec else None
                note = None if spec else f"case {case['id']} not in {path}"
        reasons = {}
        bdir = self.backend_dir(case['backend'])
        doc = None
        if bdir is not None:
            path = Path(bdir) / 'outcomes.json'
            if path not in self._outcomes_cache:
                try:
                    self._outcomes_cache[path] = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    self._outcomes_cache[path] = None
            doc = self._outcomes_cache[path]
        if isinstance(doc, dict):
            try:
                preset = next(p for p in doc['presets'] if preset_name(p['file']) == case['preset'])
                for c in preset['reference']['cases']:
                    if c['id'] == case['id']:
                        reasons['ref'] = c['reason']
                q = preset['quants'][case['quant']]
                for item in list(q.get('regressions') or []) + list(q.get('improvements') or []):
                    if item['id'] == case['id']:
                        reasons['quant'] = item.get('quantReason')
                        reasons['ref'] = item.get('refReason', reasons.get('ref'))
            except (KeyError, TypeError, StopIteration):
                pass
        recomputed = []
        if check is not None and check.get('type') != 'unit_test':
            for side, text, passed in (('ref', case['refText'], case['refPass']),
                                       ('quant', case['quantText'], case['quantPass'])):
                if reasons.get(side) or len(text) > TEXT_CLIP:     # clipped text: no recompute
                    continue
                try:
                    res = qchecks.evaluate(check, qoutcomes.answer_text(text))
                except (qchecks.ChecksError, qoutcomes.OutcomesError):
                    continue
                if bool(res['passed']) == passed:
                    reasons[side] = res['reason']
                    recomputed.append(side)
        return check, reasons, note, tuple(recomputed)

    def _open(self, screen):
        while len(self.screen_stack) > 1:
            self.pop_screen()
        self.push_screen(screen)

    # -------------------------------------------------------------- actions
    def action_flips(self):
        if self.selected is None:
            self.notify('no rows yet', severity='warning')
            return
        self._open(FlipsScreen(self.selected))

    def action_outcomes(self):
        if self.selected is None:
            self.notify('no rows yet', severity='warning')
            return
        self._open(OutcomesScreen(self.selected))

    def action_devices(self):
        if len(self.state.backends) < 2:
            self.notify('single-backend run: start it with --backends cuda,cpu to compare devices',
                        severity='warning')
            return
        self._open(DevicesScreen())

    def action_export(self):
        if self.exporting:
            self.notify('export is already running')
            return
        if self.state.verdict is None:
            self.notify('export needs a finished run with a verdict', severity='warning')
            return
        self.exporting = True
        self.export_result = self.export_error = None
        out = self.opts['exportDir']
        self.notify(f'writing report.json, report.html, receipt.json to {Path(out).as_posix()}…',
                    title='Export')
        threading.Thread(target=self._export_worker, name='qc-tui-export', daemon=True).start()

    def _export_worker(self):
        try:
            res = export_run(self.opts['runDir'], list(self.state.start['backends']), self.opts['exportDir'],
                             self.opts.get('thresholds'), binary=self.opts.get('binary'),
                             noise_floor=self.opts.get('noiseFloor'),
                             noise_floor_path=self.opts.get('noiseFloorPath'))
            err = None
        except ExportError as exc:
            res, err = None, str(exc)
        except Exception as exc:   # never take the UI down
            res, err = None, f'{type(exc).__name__}: {exc}'
        try:
            self.call_from_thread(self._export_done, res, err)
        except RuntimeError:       # app already closed
            self._export_done(res, err)

    def _export_done(self, res, err):
        self.export_result, self.export_error = res, err
        self.exporting = False
        if err is not None:
            self.notify(err, title='Export failed', severity='error', timeout=8)
            return
        lines = [f"{r['backend']}: {'PASS' if r['passed'] else 'FAIL'} → {Path(r['dir']).as_posix()}"
                 for r in res]
        self.notify('\n'.join(lines), title='Exported report + receipt', timeout=8)

    def action_replay(self):
        if self.source.kind == 'live' and not self.source.done:
            self.notify('the live run is still going; r replays it once it has finished',
                        severity='warning')
            return
        if isinstance(self.source, ReplaySource):
            source = self.source
        else:
            if not self.state.events:
                self.notify('nothing to replay', severity='warning')
                return
            source = ReplaySource(self.state.events, speed=self.opts.get('rerunSpeed'),
                                  origin='live run')
        source.stop()
        self.source = source
        self.state = RunState()
        self._built = -1
        self._finished = False
        self.stream_failure = None
        self.strip_prompt = None
        while len(self.screen_stack) > 1:
            self.pop_screen()
        self._queue = source.start()
        self._update(set(), force_screen=True)
        self.notify(f"replaying {self.mode_label().split(' ', 1)[1]}", title='Replay')

    def _compute_exit_code(self):
        if self.state.verdict is not None:
            return self.state.verdict['exitCode']
        if self.state.error is not None or self.stream_failure:
            return EXIT_USAGE
        if isinstance(self.source, ReplaySource):
            return self.source.exit_code       # recorded result; the replay was cut short
        return EXIT_USAGE                      # live run quit before its verdict

    def action_quit_app(self):
        if self._exiting:
            return
        self._exiting = True
        self._exit_code = self._compute_exit_code()
        self.source.stop()
        if self.live_source is not None:
            self.live_source.stop()
        self.exit(return_code=self._exit_code)

    async def action_quit(self):
        self.action_quit_app()

    def final_exit_code(self):
        """Exit code of the tui command: what `run` returned (2 if the app crashed)."""
        return EXIT_USAGE if self._exit_code is None else self._exit_code

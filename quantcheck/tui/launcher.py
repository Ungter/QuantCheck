"""Interactive setup. The CLI and the launcher share preflight and event sources."""
from pathlib import Path
from tempfile import mkdtemp

from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (Button, Checkbox, Collapsible, Input, Log, Select, Static,
                             TabbedContent, TabPane)

from .. import cli, engine, paths
from . import build_session
from .datasets import DatasetsPane
from .dependencies import DependenciesPane
from .models import ModelsPane
from .hub import HubPane
from .picker import PathInput

DEMO = paths.resource_str('docs/results/quant-check/tui/run-lfm3/events.jsonl')
PLATFORMS = [('CPU', 'cpu'), ('CUDA', 'cuda'), ('Compare CPU and CUDA', 'cpu,cuda')]


class JobDialog(ModalScreen):
    """Keep installation and download logs out of the setup form."""
    BINDINGS = [('escape', 'close', 'Cancel')]
    DEFAULT_CSS = '''
    JobDialog { align: center middle; }
    JobDialog > Vertical { width: 85%; max-width: 96; height: auto; padding: 1 2;
                           background: $surface; border: round $primary; }
    JobDialog #job-title { text-style: bold; margin-bottom: 1; }
    JobDialog Log { display: none; height: 45vh; margin-bottom: 1; }
    JobDialog Horizontal { height: 3; align-horizontal: right; }
    JobDialog Button { margin-left: 1; }
    '''

    def __init__(self, title, task):
        super().__init__()
        self.description = title
        self.operation = task
        self.running = False
        self.result = None

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self.description + '?', id='job-title', markup=False)
            yield Log(max_lines=400, auto_scroll=True)
            with Horizontal():
                yield Button('Cancel', id='job-close')
                yield Button('Continue', variant='primary', id='job-start')

    def action_close(self):
        if not self.running:
            self.dismiss(self.result)

    def on_button_pressed(self, event):
        if event.button.id == 'job-close':
            self.action_close()
        elif not self.running:
            self.running = True
            event.button.display = False
            self.query_one('#job-close').disabled = True
            self.query_one('#job-title').update(self.description + '…')
            log = self.query_one(Log)
            log.display = True
            self._execute(log)

    @work(thread=True)
    def _execute(self, log):
        try:
            value = self.operation(lambda line: self.app.call_from_thread(log.write_line, str(line)))
        except Exception as exc:
            self.app.call_from_thread(self._complete, None, str(exc) or type(exc).__name__)
        else:
            self.app.call_from_thread(self._complete, (value,), None)

    def _complete(self, result, error):
        self.running = False
        self.result = result
        self.query_one('#job-title').update('Action failed' if error else 'Complete')
        if error:
            self.query_one(Log).write_line(error)
        close = self.query_one('#job-close', Button)
        close.disabled = False
        close.label = 'Close'
        close.focus()


class RunPane(VerticalScroll):
    DEFAULT_CSS = '''
    RunPane #settings { height: 4; }
    RunPane #settings > Vertical { width: 1fr; margin-right: 1; }
    RunPane #settings > #platform-field { width: 2fr; min-width: 28; }
    RunPane Collapsible { margin-top: 1; }
    RunPane #review { height: auto; }
    '''

    def compose(self) -> ComposeResult:
        yield Static('Benchmark', classes='section-title')
        yield Static(id='review', markup=False)
        yield Static('Execution', classes='section-title')
        with Horizontal(id='settings'):
            with Vertical(id='platform-field'):
                yield Static('Platform')
                yield Select(PLATFORMS, allow_blank=False, value='cpu', id='platform')
            with Vertical():
                yield Static('Threads')
                yield Input('8', type='integer', id='threads')
            with Vertical():
                yield Static('Steps')
                yield Input('64', type='integer', id='steps')
        yield Static('Steps per fidelity prompt. Problem sets use their own token limits.', classes='hint')
        with Collapsible(title='Reports and advanced options'):
            yield Static('Results folder  ·  a new subfolder for each run')
            yield Input('runs/quant-check', id='results')
            yield Static('Thresholds  ·  clear to skip pass/fail and reporting')
            yield PathInput('quantcheck.toml', id='config')
            yield Static('Noise floor  ·  optional')
            yield PathInput(placeholder='noise-floor.json', id='noise')
            yield Checkbox('Apply the chat template to fidelity prompts', id='chat')
            yield Static('Trusted qc_logits executable  ·  GGUF only')
            yield PathInput(engine.DEFAULT_BIN, id='engine')

    def settings(self, *, checkpoint=False):
        platform = self.query_one('#platform', Select).value
        args = ['--backends', platform]
        for field, limit in [('threads', engine.MAX_THREADS), ('steps', engine.MAX_STEPS)]:
            value = self.query_one('#' + field, Input).value.strip()
            if not value.isdecimal() or not 1 <= int(value) <= limit:
                raise ValueError(f'{field.title()} must be a number from 1 to {limit}.')
            args.extend(['--' + field, value])
        if self.query_one('#chat', Checkbox).value:
            args.append('--chat')
        for field, flag in [('config', '--config'), ('noise', '--noise-floor')]:
            path = self.query_one('#' + field, PathInput).value.strip()
            if path:
                args.extend([flag, str(Path(path).expanduser())])
        if not checkpoint:
            binary = Path(self.query_one('#engine', PathInput).value.strip()).expanduser()
            if not binary.is_file():
                raise ValueError('Engine not found. Build qc_logits in Dependencies or choose it in advanced options.')
            binary = binary.absolute()
            args.extend(['--bin', str(binary)])
            if (binary.parent.parent / 'CMakeCache.txt').is_file():
                args.extend(['--build-dir', str(binary.parent.parent)])
        folder = self.query_one('#results', Input).value.strip()
        if not folder:
            raise ValueError('Choose a results folder in advanced options.')
        return args, Path(folder).expanduser()


class Launcher(ModalScreen):
    """An installed screen retains the user's choices between benchmarks."""
    BINDINGS = [Binding('escape', 'back', 'Back'), Binding('f6', 'advance', 'Continue'),
                Binding('ctrl+r', 'start', 'Start')]
    DEFAULT_CSS = '''
    Launcher { background: $background; align-horizontal: center; }
    Launcher > Vertical { max-width: 104; padding: 0 2; }
    Launcher #setup-title { padding: 1 1; text-style: bold; color: $text; }
    Launcher TabbedContent, Launcher ContentSwitcher, Launcher TabPane { height: 1fr; }
    Launcher TabPane { padding: 0 1; }
    Launcher .section-title { margin-top: 1; height: auto; color: $accent; text-style: bold; }
    Launcher .hint { height: auto; padding: 0; color: $text-muted; }
    Launcher #actions { height: 4; padding-top: 1; }
    Launcher #actions Button { min-width: 12; }
    Launcher #advance { width: 22; }
    Launcher #nav-hint { width: 1fr; padding: 1 2 0 2; color: $text-muted; text-align: right; }
    Launcher #problem { height: auto; max-height: 3; color: $error; padding: 0 1; }
    Launcher #recording { margin: 1 0; }
    '''
    NEXT = {'models': ('data', 'Next: Datasets'), 'data': ('run', 'Next: Run'),
            'dependencies': ('models', 'Choose models'), 'run': (None, 'Start benchmark'),
            'replay': (None, 'Open replay'), 'hub': ('models', 'Back to models')}

    def __init__(self):
        super().__init__()
        self.busy = False

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static('QUANT CHECK     [dim]New benchmark[/]', id='setup-title')
            with TabbedContent(initial='models'):
                with TabPane('Models', id='models'):
                    yield ModelsPane()
                with TabPane('Hugging Face', id='hub'):
                    yield HubPane()
                with TabPane('Datasets', id='data'):
                    yield DatasetsPane()
                with TabPane('Run', id='run'):
                    yield RunPane()
                with TabPane('Dependencies', id='dependencies'):
                    yield DependenciesPane()
                with TabPane('Replay', id='replay'):
                    with VerticalScroll():
                        yield Static('Recorded benchmark', classes='section-title')
                        yield Static('Try the included LFM3 demo or open your own events.jsonl. No engine required.',
                                     classes='hint')
                        yield PathInput(DEMO, id='recording')
                        yield Static('Playback speed')
                        yield Select([('Recorded', '1'), ('10×', '10'), ('Instant', '0')],
                                     allow_blank=False, value='10', id='playback')
            yield Static('', id='problem', markup=False)
            with Horizontal(id='actions'):
                yield Button('Esc  Quit', id='back')
                yield Static('F6', id='nav-hint')
                yield Button('Next: Datasets', variant='primary', id='advance')

    @property
    def tabs(self):
        return self.query_one(TabbedContent)

    def on_screen_resume(self):
        self.query_one('#back', Button).label = 'Esc  Back' if self.app.source else 'Esc  Quit'
        self._refresh_step()

    @on(TabbedContent.TabActivated)
    def _refresh_step(self):
        tab = self.tabs.active or 'models'
        if tab == 'run':
            summary = [self.query_one(pane).summary() for pane in (ModelsPane, DatasetsPane)]
            self.query_one('#review', Static).update('\n'.join(summary))
        self.query_one('#advance', Button).label = self.NEXT[tab][1]
        self.query_one('#nav-hint', Static).update('F6' if self.NEXT[tab][0] else 'Ctrl+R')
        self.query_one('#problem', Static).update('')

    def use_download(self, role, label, path):
        if role == 'save':
            return
        self.query_one(ModelsPane).use_download(role, label, path)
        self.tabs.active = 'models'
        self.notify(f'{label} added as {role}', title='Hugging Face')

    def run_job(self, title, task, done):
        def complete(result):
            if result is not None:
                done(*result)
        self.app.push_screen(JobDialog(title, task), complete)

    @on(Button.Pressed, '#back')
    def action_back(self):
        if not self.busy:
            if self.app.source is None:
                self.app.action_quit_app()
            else:
                self.dismiss()

    @on(Button.Pressed, '#advance')
    def action_advance(self):
        if self.busy:
            return
        target, _ = self.NEXT[self.tabs.active]
        if target:
            self.tabs.active = target
        else:
            self.action_start()

    def action_start(self):
        if self.busy:
            return
        try:
            if self.tabs.active == 'replay':
                path = self.query_one('#recording', PathInput).value.strip()
                if not path:
                    raise ValueError('Choose a recorded run or events.jsonl file.')
                argv = ['tui', '--replay', str(Path(path).expanduser()), '--speed',
                        self.query_one('#playback', Select).value]
            else:
                models = self.query_one(ModelsPane).arguments()
                checkpoint = Path(models[models.index('--reference') + 1]).is_dir()
                settings, base = self.query_one(RunPane).settings(checkpoint=checkpoint)
                base.mkdir(parents=True, exist_ok=True)
                out = Path(mkdtemp(prefix='bench-', dir=base))
                data = self.query_one(DatasetsPane).arguments(out)
                argv = ['tui', *models, *settings, *data, '--out', str(out)]
        except (ValueError, OSError, RuntimeError) as exc:
            self._error(str(exc))
            return
        self._set_busy(True)
        self._prepare(argv)

    def _set_busy(self, busy):
        self.busy = busy
        self.tabs.disabled = busy
        self.query_one('#actions').disabled = busy
        self._refresh_step()
        if busy:
            self.query_one('#nav-hint', Static).update('Checking inputs…')

    def _error(self, message):
        self._set_busy(False)
        self.query_one('#problem', Static).update(message)

    @work(thread=True)
    def _prepare(self, argv):
        try:
            args = cli.build_parser().parse_args(argv)
            session = build_session(args, argv)
            source, _ = session
            if source.kind == 'live':
                # Check the exact cases the engine will consume, even if files changed during setup.
                if any(case['check']['type'] == 'unit_test' for wl in source.ctx['loaded'] for case in wl['cases']):
                    raise ValueError('Command-based unit tests are not allowed in interactive datasets.')
                if 'cuda' in source.ctx['backends'] and not source.ctx['gpu']:
                    raise ValueError('No NVIDIA GPU detected. Check the driver or choose CPU.')
        except SystemExit:
            self.app.call_from_thread(self._error, 'Invalid input. Check the selected file names and settings.')
        except Exception as exc:
            self.app.call_from_thread(self._error, str(exc) or type(exc).__name__)
        else:
            self.app.call_from_thread(self._launch, session)

    def _launch(self, session):
        self._set_busy(False)
        self.dismiss(session)

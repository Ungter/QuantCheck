"""Dependencies pane: toolchain status plus user-initiated install/fetch/build.

The probes and fixed-argv actions live in quantcheck.setup (shared with the
headless `setup` commands); this module re-exports them and adds the Textual
widget. Every action runs only on a button press, goes through the screen's
run_job confirmation, and runs fixed argv lists without a shell. An existing
llama.cpp checkout is never modified or deleted.
"""
import subprocess  # noqa: F401  (tests patch dep.subprocess)
import sys
from pathlib import Path

from rich.markup import escape
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Button, Collapsible, Static

from .. import deps as qdeps
from .. import paths as qpaths
from .. import setup as _setup
from ..setup import (  # noqa: F401  (re-exported for the pane and tests)
    CHECKPOINT_PACKAGES, DependencyError, build_argv, build_engine, build_script,
    collect_status, cuda_hint, engine_binary, fetch_llama, git_head, install_argv,
    install_python, install_transformers, nvcc_path, package_version, run_tool,
    tool_path, tool_version,
)

# Mocks patched on this module (dep.package_version, dep.run_tool, ...) must
# affect the shared setup functions.
_setup._NS = sys.modules[__name__]

STATUS_STYLE = {'ok': 'green', 'warn': 'yellow', 'missing': 'red'}


# ---------------------------------------------------------------- widget
class DependenciesPane(VerticalScroll):
    """Toolchain status with confirmed install, fetch and build actions."""

    DEFAULT_CSS = """
    DependenciesPane { height: 1fr; }
    DependenciesPane #dep-status { height: auto; margin-top: 1; }
    DependenciesPane .dep-row { height: auto; margin-top: 1; }
    DependenciesPane .dep-row Button {
        height: 1; min-width: 0; margin-right: 1; padding: 0 1;
        border: none; background: $boost; color: $text;
    }
    DependenciesPane .dep-row Button:hover { background: $panel-lighten-2; }
    DependenciesPane .dep-row Button:focus { background: $primary; color: $background; }
    DependenciesPane #dep-note { height: auto; margin-bottom: 1; color: $text-muted; }
    DependenciesPane Collapsible { height: auto; }
    DependenciesPane #dep-details-body { height: auto; color: $text-muted; }
    """

    def __init__(self, root=None, **kwargs):
        super().__init__(**kwargs)
        self.root = Path(root) if root is not None else qpaths.engine_dir()
        self.last_result = None

    def compose(self) -> ComposeResult:
        yield Static('Environment', classes='section-title')
        yield Static('Checking dependencies…', id='dep-status')
        yield Static('Setup', classes='section-title')
        yield Horizontal(
            Button('Install packages', id='dep-install'),
            Button('Install Transformers', id='dep-hf'),
            Button('Fetch llama.cpp', id='dep-fetch'),
            classes='dep-row')
        yield Horizontal(
            Button('Build CPU', id='dep-build-cpu'),
            Button('Build Metal' if sys.platform == 'darwin' else 'Build CUDA', id='dep-build-cuda'),
            Button('Refresh', id='dep-refresh'),
            classes='dep-row')
        yield Static(id='dep-note')
        yield Collapsible(Static(id='dep-details-body'), title='Details', collapsed=True,
                          id='dep-details')

    def on_mount(self):
        self.refresh_status()

    @work(thread=True, exclusive=True)
    def refresh_status(self):
        """Do not hold up the setup screen while running git and cmake probes."""
        try:
            rows = collect_status(self.root)
        except (OSError, ValueError) as exc:
            self.app.call_from_thread(self.set_note, str(exc))
            return
        self.app.call_from_thread(self._show_status, rows)

    def _show_status(self, rows):
        try:
            status = self.query_one('#dep-status', Static)
            details_body = self.query_one('#dep-details-body', Static)
        except NoMatches:
            return []
        lines, details = [], []
        for row in rows:
            style = STATUS_STYLE[row['state']]
            lines.append(f"[b]{escape(row['name']):<12}[/b]  [{style}]{row['state']:<8}[/]  "
                         f"{escape(row['summary'])}")
            details.append(f"[b]{escape(row['name'])}[/b] [{style}]{row['state']}[/] "
                           f"{escape(row['detail'])}")
        versions = [f'{name} {package_version(name) or "not installed"}'
                    for name in (*CHECKPOINT_PACKAGES, 'exllamav3')]
        details.extend(versions)
        details.append(f'\npinned llama.cpp {qdeps.LLAMA_COMMIT}\npython {escape(sys.executable)}')
        status.update('\n'.join(lines))
        details_body.update('\n'.join(details))
        return rows

    def set_note(self, text):
        try:
            note = self.query_one('#dep-note', Static)
        except NoMatches:
            return
        note.update(escape(text) if text else '')

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == 'dep-refresh':
            self.set_note('')
            self.refresh_status()
        elif bid == 'dep-hf':
            self._start('Install torch, transformers, safetensors and accelerate with pip', install_transformers)
        elif bid == 'dep-install':
            self._start('Install Python packages with pip', install_python)
        elif bid == 'dep-fetch':
            self._start(f'Fetch pinned llama.cpp {qdeps.LLAMA_COMMIT[:12]} into {qdeps.LLAMA_DIR}',
                        lambda log: fetch_llama(self.root, log=log))
        elif bid == 'dep-build-cpu':
            self._start('Build qc_logits engine with CMake (CPU)',
                        lambda log: build_engine(self.root, False, log=log))
        elif bid == 'dep-build-cuda':
            metal = ' + Metal' if sys.platform == 'darwin' else ''
            self._start(f'Build qc_logits engine with CMake (CUDA sm_{qdeps.CUDA_ARCH}{metal})',
                        lambda log: build_engine(self.root, True, log=log))

    def _start(self, title, work):
        self.set_note('')
        self.screen.run_job(title, work, self._done)

    def _done(self, result):
        self.last_result = result
        self.set_note(str(result) if result else 'done')
        self.refresh_status()

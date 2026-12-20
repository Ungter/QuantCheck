"""Dependencies pane: toolchain status plus user-initiated install/fetch/build.

Status covers the project's Python packages, Git, CMake, the llama.cpp
checkout, the qc_logits engine binary and CUDA. Every action runs only on a
button press, goes through the screen's run_job confirmation, and runs fixed
argv lists without a shell: pip installs the fixed names in quantcheck.deps
through this interpreter, the fetch clones the pinned llama.cpp commit, and
the build runs CMake for CPU or CUDA sm_86 matching scripts/build_windows.cmd.
An existing checkout is never modified or deleted: a missing directory is
cloned, a checkout at another commit is reported and left untouched.
"""
import os
import shutil
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path

from rich.markup import escape
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Button, Collapsible, Static

from .. import deps as qdeps
from .. import paths as qpaths

STATUS_STYLE = {'ok': 'green', 'warn': 'yellow', 'missing': 'red'}


class DependencyError(RuntimeError):
    """An action cannot run or failed (message is shown in the TUI)."""


# ---------------------------------------------------------------- probes
def package_version(name):
    """Installed version of a distribution, or None when it is missing."""
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def tool_path(name):
    """Path of a tool on PATH, or None."""
    return shutil.which(name)


def tool_version(name):
    """Short version string of a tool (`<tool> --version`), or None."""
    try:
        res = subprocess.run([name, '--version'], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    first = next((ln.strip() for ln in res.stdout.splitlines() if ln.strip()), '')
    parts = first.split()
    return parts[-1] if parts else None


def git_head(repo):
    """git HEAD of a checkout, or None when git or the checkout fails."""
    try:
        res = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True,
                             text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    head = res.stdout.strip()
    return head if len(head) == 40 else None


def nvcc_path():
    """nvcc on PATH, under CUDA_PATH/CUDA_HOME or the pinned Windows CUDA root, or None."""
    found = shutil.which('nvcc')
    if found:
        return found
    root = os.environ.get('CUDA_PATH') or os.environ.get('CUDA_HOME') or qdeps.CUDA_ROOT
    if not root:
        return None
    exe = Path(root) / 'bin' / ('nvcc.exe' if os.name == 'nt' else 'nvcc')
    return str(exe) if exe.is_file() else None


def cuda_hint():
    """Where nvcc was looked for (for error messages)."""
    return f'nvcc not found on PATH or under {qdeps.CUDA_ROOT}' if qdeps.CUDA_ROOT else 'nvcc not found on PATH'


def build_script():
    """Build script name for this platform."""
    return 'scripts/build_windows.cmd' if os.name == 'nt' else 'scripts/build.sh'


def engine_binary(root):
    """The built qc_logits binary under `root`, or None."""
    path = Path(root) / qdeps.ENGINE_BIN
    return path if path.is_file() else None


def collect_status(root):
    """Status rows [{name, state (ok|warn|missing), summary, detail}]."""
    root = Path(root)
    rows = []
    versions = {name: package_version(name) for name in qdeps.PROJECT_PACKAGES}
    missing = [name for name in qdeps.PROJECT_PACKAGES if not versions[name]]
    detail = ', '.join(f'{n} {v}' if v else f'{n} missing' for n, v in versions.items())
    if missing:
        rows.append({'name': 'Python', 'state': 'missing',
                     'summary': 'missing ' + ', '.join(missing), 'detail': detail})
    else:
        rows.append({'name': 'Python', 'state': 'ok',
                     'summary': f'{len(versions)}/{len(versions)} installed', 'detail': detail})

    git = tool_path('git')
    rows.append({'name': 'Git', 'state': 'ok' if git else 'missing',
                 'summary': (tool_version('git') or 'found') if git else 'not found — install Git',
                 'detail': git or 'install Git for Windows and reopen the terminal'})
    cmake = tool_path('cmake')
    rows.append({'name': 'CMake', 'state': 'ok' if cmake else 'missing',
                 'summary': (tool_version('cmake') or 'found') if cmake else 'not found — install CMake',
                 'detail': cmake or 'install CMake and reopen the terminal'})

    llama = root / qdeps.LLAMA_DIR
    if not (llama / '.git').exists():
        if llama.exists():
            state, summary = 'warn', 'not a git checkout'
            detail = f'{llama} exists but is not a git checkout; move it away and fetch again'
        else:
            state, summary = 'missing', 'not fetched — use Fetch llama.cpp'
            detail = f'{qdeps.LLAMA_DIR} missing; pinned commit {qdeps.LLAMA_COMMIT}'
    else:
        head = git_head(llama)
        if head == qdeps.LLAMA_COMMIT:
            state, summary, detail = 'ok', f'pinned {head[:12]}', f'{llama} at {head}'
        else:
            state = 'warn'
            summary = f'HEAD {(head or "unknown")[:12]} != pinned {qdeps.LLAMA_COMMIT[:12]}'
            detail = f'{llama} at {head or "unknown"}; pinned is {qdeps.LLAMA_COMMIT} (left untouched)'
    rows.append({'name': 'llama.cpp', 'state': state, 'summary': summary, 'detail': detail})

    binary = engine_binary(root)
    rows.append({'name': 'Engine', 'state': 'ok' if binary else 'missing',
                 'summary': qdeps.ENGINE_BIN if binary else 'not built — use Build CPU or Build CUDA',
                 'detail': str(binary or (root / qdeps.ENGINE_BIN))})
    nvcc = nvcc_path()
    if sys.platform == 'darwin':
        rows.append({'name': 'CUDA', 'state': 'ok' if nvcc else 'warn',
                     'summary': 'Metal GPU build available' if nvcc else 'Metal GPU build available (no nvcc)',
                     'detail': nvcc or 'Apple Metal is used instead of CUDA; no nvcc needed'})
    else:
        rows.append({'name': 'CUDA', 'state': 'ok' if nvcc else 'warn',
                     'summary': 'nvcc found' if nvcc else 'no nvcc — CPU build only',
                     'detail': nvcc or cuda_hint()})
    return rows


# ---------------------------------------------------------------- actions
def run_tool(argv, *, cwd=None, log=None, timeout=None):
    """Run a fixed argv list without a shell, streaming output to `log`."""
    argv = [str(a) for a in argv]
    if not argv:
        raise DependencyError('empty command')
    if log:
        log('$ ' + ' '.join(argv))
    try:
        proc = subprocess.Popen(argv, cwd=None if cwd is None else str(cwd), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', bufsize=1)
    except OSError as exc:
        raise DependencyError(f'cannot run {argv[0]}: {exc}') from None
    lines = []
    try:
        for line in proc.stdout:
            line = line.rstrip('\r\n')
            lines.append(line)
            if log:
                log(line)
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise DependencyError(f'{argv[0]} timed out after {timeout}s') from None
    if rc != 0:
        tail = '\n'.join(lines[-5:])
        raise DependencyError(f'{argv[0]} failed (exit {rc})' + (f':\n{tail}' if tail else ''))
    return '\n'.join(lines)


def install_argv(names):
    """pip argv for this interpreter; only fixed trusted package names."""
    if isinstance(names, str) or not names:
        raise DependencyError('no packages to install')
    names = list(names)
    bad = [n for n in names if n not in qdeps.INSTALLABLE + CHECKPOINT_PACKAGES]
    if bad:
        raise DependencyError(f'refusing to install {bad[0]!r}: only '
                              f'{", ".join(qdeps.INSTALLABLE)} may be installed here')
    return [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', *names]


CHECKPOINT_PACKAGES = ('torch', 'transformers', 'safetensors', 'accelerate')


def install_transformers(log):
    run_tool(install_argv(CHECKPOINT_PACKAGES), log=log)
    return 'Installed Transformers dependencies. Use a CUDA build of PyTorch for GPU runs.'


def install_python(log=None):
    """Install the missing fixed Python packages with this interpreter's pip."""
    missing = [name for name in qdeps.INSTALLABLE if package_version(name) is None]
    if not missing:
        if log:
            log('all Python packages are already installed')
        return 'all Python packages already installed'
    if log:
        log('installing ' + ', '.join(missing))
    run_tool(install_argv(missing), log=log)
    still = [name for name in missing if package_version(name) is None]
    if still:
        raise DependencyError('pip finished but still missing: ' + ', '.join(still))
    return 'installed ' + ', '.join(missing)


def fetch_llama(root, log=None):
    """Clone the pinned llama.cpp into third_party/ when it is missing.

    An existing checkout is never changed or deleted: at the pinned commit it
    is a no-op, at another commit it is an error."""
    target = Path(root) / qdeps.LLAMA_DIR
    if target.exists():
        if not (target / '.git').exists():
            raise DependencyError(f'{target} exists but is not a git checkout; '
                                  'move it away to fetch the pinned llama.cpp')
        head = git_head(target)
        if head == qdeps.LLAMA_COMMIT:
            if log:
                log(f'{qdeps.LLAMA_DIR} already at the pinned commit')
            return f'llama.cpp already at pinned {head[:12]}'
        raise DependencyError(f'{target} is at {head or "unknown"}, pinned is {qdeps.LLAMA_COMMIT}; '
                              'leaving the existing checkout untouched — check it out manually '
                              f'or run {build_script()}')
    if tool_path('git') is None:
        raise DependencyError('git not found on PATH: install Git to fetch llama.cpp')
    target.parent.mkdir(parents=True, exist_ok=True)
    run_tool(['git', 'clone', qdeps.LLAMA_REPO, str(target)], log=log)
    run_tool(['git', '-C', str(target), 'checkout', '--detach', qdeps.LLAMA_COMMIT], log=log)
    head = git_head(target)
    if head != qdeps.LLAMA_COMMIT:
        raise DependencyError(f'fetched llama.cpp HEAD is {head or "unknown"}, '
                              f'expected {qdeps.LLAMA_COMMIT}')
    return f'llama.cpp at pinned {qdeps.LLAMA_COMMIT[:12]}'


def build_argv(root, cuda):
    """(configure argv, build argv) for the root CMakeLists.txt."""
    root = Path(root)
    build = root / qdeps.BUILD_DIR
    configure = ['cmake', '-S', str(root), '-B', str(build),
                 f'-DGGML_CUDA={"ON" if cuda else "OFF"}']
    if sys.platform == 'darwin':
        configure.append(f'-DGGML_METAL={"ON" if cuda else "OFF"}')
    if cuda:
        configure.append(f'-DCMAKE_CUDA_ARCHITECTURES={qdeps.CUDA_ARCH}')
    return configure, ['cmake', '--build', str(build), '--config', 'Release', '--parallel']


def build_engine(root, cuda, log=None):
    """Configure and build qc_logits with CMake (CPU or CUDA sm_86)."""
    root = Path(root)
    target = root / qdeps.LLAMA_DIR
    if not (target / 'CMakeLists.txt').is_file():
        raise DependencyError('third_party/llama.cpp is missing: fetch the pinned llama.cpp first')
    head = git_head(target)
    if head != qdeps.LLAMA_COMMIT:
        raise DependencyError(f'third_party/llama.cpp is at {head or "unknown"}, pinned is '
                              f'{qdeps.LLAMA_COMMIT}; building the pinned engine needs the pinned '
                              'checkout (not changing it here)')
    if tool_path('cmake') is None:
        raise DependencyError('cmake not found on PATH: install CMake and reopen the terminal')
    if cuda and sys.platform != 'darwin' and nvcc_path() is None:
        raise DependencyError(f'CUDA build needs nvcc ({cuda_hint()}); use Build CPU instead')
    configure, build = build_argv(root, cuda)
    run_tool(configure, log=log)
    run_tool(build, log=log)
    if engine_binary(root) is None:
        raise DependencyError(f'build finished but {qdeps.ENGINE_BIN} is missing')
    if cuda:
        kind = f'CUDA sm_{qdeps.CUDA_ARCH}' + (' + Metal' if sys.platform == 'darwin' else '')
    else:
        kind = 'CPU'
    return f'built {qdeps.ENGINE_BIN} ({kind})'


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

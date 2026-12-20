"""Pure toolchain setup helpers shared by the TUI dependencies pane and `setup`.

Status covers the project's Python packages, Git, CMake, the llama.cpp
checkout, the qc_logits engine binary and CUDA. Every action runs fixed argv
lists without a shell: pip installs the fixed names in quantcheck.deps through
this interpreter, the fetch clones the pinned llama.cpp commit, and the build
runs CMake for CPU or CUDA sm_86 matching scripts/build_windows.cmd. An
existing checkout is never modified or deleted.

No Textual import: headless `setup` commands (quantcheck/cmd_setup.py) use
this module directly.
"""
import os
import shutil
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path

from . import deps as qdeps

CHECKPOINT_PACKAGES = ('torch', 'transformers', 'safetensors', 'accelerate')

# Optional namespace proxy: the TUI points this at its dependencies module so
# mocks patched on that module (package_version, run_tool, ...) still apply.
_NS = None


def _ns():
    return _NS if _NS is not None else sys.modules[__name__]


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
    ns = _ns()
    root = Path(root)
    rows = []
    versions = {name: ns.package_version(name) for name in qdeps.PROJECT_PACKAGES}
    missing = [name for name in qdeps.PROJECT_PACKAGES if not versions[name]]
    detail = ', '.join(f'{n} {v}' if v else f'{n} missing' for n, v in versions.items())
    if missing:
        rows.append({'name': 'Python', 'state': 'missing',
                     'summary': 'missing ' + ', '.join(missing), 'detail': detail})
    else:
        rows.append({'name': 'Python', 'state': 'ok',
                     'summary': f'{len(versions)}/{len(versions)} installed', 'detail': detail})

    git = ns.tool_path('git')
    rows.append({'name': 'Git', 'state': 'ok' if git else 'missing',
                 'summary': (ns.tool_version('git') or 'found') if git else 'not found — install Git',
                 'detail': git or 'install Git for Windows and reopen the terminal'})
    cmake = ns.tool_path('cmake')
    rows.append({'name': 'CMake', 'state': 'ok' if cmake else 'missing',
                 'summary': (ns.tool_version('cmake') or 'found') if cmake else 'not found — install CMake',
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
        head = ns.git_head(llama)
        if head == qdeps.LLAMA_COMMIT:
            state, summary, detail = 'ok', f'pinned {head[:12]}', f'{llama} at {head}'
        else:
            state = 'warn'
            summary = f'HEAD {(head or "unknown")[:12]} != pinned {qdeps.LLAMA_COMMIT[:12]}'
            detail = f'{llama} at {head or "unknown"}; pinned is {qdeps.LLAMA_COMMIT} (left untouched)'
    rows.append({'name': 'llama.cpp', 'state': state, 'summary': summary, 'detail': detail})

    binary = ns.engine_binary(root)
    rows.append({'name': 'Engine', 'state': 'ok' if binary else 'missing',
                 'summary': qdeps.ENGINE_BIN if binary else 'not built — use Build CPU or Build CUDA',
                 'detail': str(binary or (root / qdeps.ENGINE_BIN))})
    nvcc = ns.nvcc_path()
    if sys.platform == 'darwin':
        rows.append({'name': 'CUDA', 'state': 'ok' if nvcc else 'warn',
                     'summary': 'Metal GPU build available' if nvcc else 'Metal GPU build available (no nvcc)',
                     'detail': nvcc or 'Apple Metal is used instead of CUDA; no nvcc needed'})
    else:
        rows.append({'name': 'CUDA', 'state': 'ok' if nvcc else 'warn',
                     'summary': 'nvcc found' if nvcc else 'no nvcc — CPU build only',
                     'detail': nvcc or ns.cuda_hint()})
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


def install_transformers(log):
    ns = _ns()
    ns.run_tool(ns.install_argv(CHECKPOINT_PACKAGES), log=log)
    return 'Installed Transformers dependencies. Use a CUDA build of PyTorch for GPU runs.'


def install_python(log=None):
    """Install the missing fixed Python packages with this interpreter's pip."""
    ns = _ns()
    missing = [name for name in qdeps.INSTALLABLE if ns.package_version(name) is None]
    if not missing:
        if log:
            log('all Python packages are already installed')
        return 'all Python packages already installed'
    if log:
        log('installing ' + ', '.join(missing))
    ns.run_tool(ns.install_argv(missing), log=log)
    still = [name for name in missing if ns.package_version(name) is None]
    if still:
        raise DependencyError('pip finished but still missing: ' + ', '.join(still))
    return 'installed ' + ', '.join(missing)


def fetch_llama(root, log=None):
    """Clone the pinned llama.cpp into third_party/ when it is missing.

    An existing checkout is never changed or deleted: at the pinned commit it
    is a no-op, at another commit it is an error."""
    ns = _ns()
    target = Path(root) / qdeps.LLAMA_DIR
    if target.exists():
        if not (target / '.git').exists():
            raise DependencyError(f'{target} exists but is not a git checkout; '
                                  'move it away to fetch the pinned llama.cpp')
        head = ns.git_head(target)
        if head == qdeps.LLAMA_COMMIT:
            if log:
                log(f'{qdeps.LLAMA_DIR} already at the pinned commit')
            return f'llama.cpp already at pinned {head[:12]}'
        raise DependencyError(f'{target} is at {head or "unknown"}, pinned is {qdeps.LLAMA_COMMIT}; '
                              'leaving the existing checkout untouched — check it out manually '
                              f'or run {ns.build_script()}')
    if ns.tool_path('git') is None:
        raise DependencyError('git not found on PATH: install Git to fetch llama.cpp')
    target.parent.mkdir(parents=True, exist_ok=True)
    ns.run_tool(['git', 'clone', qdeps.LLAMA_REPO, str(target)], log=log)
    ns.run_tool(['git', '-C', str(target), 'checkout', '--detach', qdeps.LLAMA_COMMIT], log=log)
    head = ns.git_head(target)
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
    ns = _ns()
    root = Path(root)
    target = root / qdeps.LLAMA_DIR
    if not (target / 'CMakeLists.txt').is_file():
        raise DependencyError('third_party/llama.cpp is missing: fetch the pinned llama.cpp first')
    head = ns.git_head(target)
    if head != qdeps.LLAMA_COMMIT:
        raise DependencyError(f'third_party/llama.cpp is at {head or "unknown"}, pinned is '
                              f'{qdeps.LLAMA_COMMIT}; building the pinned engine needs the pinned '
                              'checkout (not changing it here)')
    if ns.tool_path('cmake') is None:
        raise DependencyError('cmake not found on PATH: install CMake and reopen the terminal')
    if cuda and sys.platform != 'darwin' and ns.nvcc_path() is None:
        raise DependencyError(f'CUDA build needs nvcc ({ns.cuda_hint()}); use Build CPU instead')
    configure, build = ns.build_argv(root, cuda)
    ns.run_tool(configure, log=log)
    ns.run_tool(build, log=log)
    if ns.engine_binary(root) is None:
        raise DependencyError(f'build finished but {qdeps.ENGINE_BIN} is missing')
    if cuda:
        kind = f'CUDA sm_{qdeps.CUDA_ARCH}' + (' + Metal' if sys.platform == 'darwin' else '')
    else:
        kind = 'CPU'
    return f'built {qdeps.ENGINE_BIN} ({kind})'

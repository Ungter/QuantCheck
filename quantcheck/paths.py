"""Where quantcheck finds its bundled data, cache and engine on any install.

From a git checkout (editable install or `python -m quantcheck` in the repo)
every path is repo-relative, exactly as before. From an installed wheel the
bundled data comes from the package (quantcheck/data) and mutable state
(cache, llama.cpp checkout, build) lives in the user cache directory:

    QUANTCHECK_CACHE  overrides the cache root
    checkout          <repo>/cache
    Windows           %LOCALAPPDATA%\\quantcheck
    macOS             ~/Library/Caches/quantcheck
    Linux/other       $XDG_CACHE_HOME/quantcheck or ~/.cache/quantcheck
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_BIN_REL = Path('build') / 'bin' / ('qc_logits' + ('.exe' if os.name == 'nt' else ''))
LLAMA_REL = Path('third_party') / 'llama.cpp'
BUILD_REL = Path('build')


def is_checkout():
    """True when the package runs from the quant check repository itself."""
    return (REPO_ROOT / 'workloads').is_dir() and (REPO_ROOT / 'CMakeLists.txt').is_file()


def user_cache_dir():
    """Writable cache root (repo cache/ in a checkout, else the platform cache)."""
    env = os.environ.get('QUANTCHECK_CACHE')
    if env:
        return Path(env).expanduser()
    if is_checkout():
        return REPO_ROOT / 'cache'
    if sys.platform == 'win32':
        base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
        return Path(base) / 'quantcheck'
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Caches' / 'quantcheck'
    base = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    return Path(base) / 'quantcheck'


def engine_dir():
    """Root holding third_party/llama.cpp and build/ (repo root in a checkout)."""
    env = os.environ.get('QUANTCHECK_ENGINE_DIR')
    if env:
        return Path(env).expanduser()
    return REPO_ROOT if is_checkout() else user_cache_dir() / 'engine'


def engine_binary():
    """Default qc_logits binary: repo-relative in a checkout, absolute when installed."""
    if is_checkout():
        return ENGINE_BIN_REL.as_posix()
    return str(engine_dir() / ENGINE_BIN_REL)


def llama_repo():
    """Default llama.cpp checkout path."""
    if is_checkout():
        return LLAMA_REL.as_posix()
    return str(engine_dir() / LLAMA_REL)


def build_dir():
    """Default CMake build directory."""
    if is_checkout():
        return BUILD_REL.as_posix()
    return str(engine_dir() / BUILD_REL)


def resource(name):
    """Bundled asset by repo-relative name: repo file first, then package data."""
    rel = Path(name)
    repo = REPO_ROOT / rel
    if repo.exists():
        return repo
    from importlib.resources import files
    pkg = files('quantcheck') / 'data'
    for part in rel.parts:
        pkg = pkg / part
    if not pkg.is_file():
        raise FileNotFoundError(f'bundled quantcheck resource missing: {name}')
    return Path(str(pkg))


def resource_str(name):
    """Like resource(), but keeps the repo-relative name when it exists there."""
    if (REPO_ROOT / name).exists():
        return Path(name).as_posix()
    return str(resource(name))


def exists_resource(name):
    try:
        resource(name)
    except FileNotFoundError:
        return False
    return True

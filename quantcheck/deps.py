"""Fixed dependency names and toolchain pins of the quant check (stdlib only).

The TUI dependencies pane may install only the packages listed here, through
this interpreter's pip, and may clone/build only the pinned llama.cpp commit.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

PROJECT_PACKAGES = ('numpy', 'huggingface_hub', 'jinja2')
TUI_PACKAGES = ('textual',)
INSTALLABLE = PROJECT_PACKAGES + TUI_PACKAGES

LLAMA_REPO = 'https://github.com/ggml-org/llama.cpp'
LLAMA_COMMIT = 'e922afc6eaafefa3aafe1ef5a806643171b46841'   # scripts/build_windows.cmd
LLAMA_DIR = 'third_party/llama.cpp'
BUILD_DIR = 'build'
ENGINE_BIN = 'build/bin/qc_logits' + ('.exe' if os.name == 'nt' else '')
CUDA_ARCH = '86'
CUDA_ROOT = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'


def project_root():
    """Repository root (the parent of the quantcheck package)."""
    return Path(__file__).resolve().parents[1]


def bootstrap_tui():
    """Offer a first-run install before loading the CLI or Textual. Never prompt scripts."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return True
    missing = [name for name in ('numpy', 'jinja2', *TUI_PACKAGES)
               if importlib.util.find_spec(name) is None]
    if not missing:
        return True
    print('Quant check needs ' + ', '.join(missing) + f' for {sys.executable}.')
    try:
        if input('Install with pip now? [y/N] ').strip().lower() not in ('y', 'yes'):
            return False
        return subprocess.call([sys.executable, '-m', 'pip', 'install', *missing]) == 0
    except (KeyboardInterrupt, EOFError, OSError):
        return False

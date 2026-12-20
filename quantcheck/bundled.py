"""Bundled LiquidAI LFM3-1.7B weights: manifest helpers and download/derive logic.

Pure Python (no Textual): shared by the TUI Models pane (quantcheck/tui/models.py)
and the headless `quantcheck models` command.
"""
import json
import math
import os
import re
from pathlib import Path

from . import gguf_download as gguf_dl
from . import paths

BUNDLED_REL = Path('docs/results/quant-check/models.json')
CACHE_DIR = 'cache/gguf'
REFERENCE = 'BF16'
DEFAULT_QUANT = 'Q4_K_M'
MODES = ('bundled', 'manifest', 'local')
_LABEL_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._+-]*$')
_UNITS = ('B', 'KiB', 'MiB', 'GiB', 'TiB')


# ---------------------------------------------------------------- pure helpers
def fmt_bytes(n):
    """Human-readable size (`3.23 GiB`), or `?` when unknown or not a sane number."""
    try:
        n = float(n)
    except (TypeError, ValueError, OverflowError):
        return '?'
    if not math.isfinite(n) or n < 0:
        return '?'
    for unit in _UNITS:
        if n < 1024 or unit == _UNITS[-1]:
            return f'{int(n)} B' if unit == 'B' else f'{n:.2f} {unit}'
        n /= 1024


def safe_label(name, what='quant name'):
    """Validate a quant label: no whitespace, path separators, `..`, `=` or leading dash."""
    if not isinstance(name, str):
        raise ValueError(f'{what} must be a string')
    label = name.strip()
    if not label:
        raise ValueError(f'{what} is empty')
    if '..' in label or '/' in label or '\\' in label:
        raise ValueError(f'{what} {name!r} must not be a path (no "/", "\\" or "..")')
    if label.upper() in (REFERENCE, 'REFERENCE'):
        raise ValueError(f'{what} {label!r} is reserved for the reference (BF16)')
    if not _LABEL_RE.match(label):
        raise ValueError(f'{what} {name!r} is unsafe: use letters, digits and . _ + - only, '
                         'starting with a letter or digit (no whitespace, "=" or leading "-")')
    return label


def model_path(text, what):
    if isinstance(text, str) and text.strip():
        path = Path(text.strip()).expanduser()
        if path.is_dir():
            if not (path / 'config.json').is_file():
                raise ValueError(f'{what}: choose a checkpoint folder containing config.json and safetensors weights')
            return path
        if path.suffix.lower() == '.safetensors':
            raise ValueError(f'{what}: choose the checkpoint folder, not a single shard')
    return checked_path(text, what)


def checked_path(text, what):
    """An existing file from user text (expanded), else ValueError."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'{what}: enter a path')
    path = Path(text.strip()).expanduser()
    if not path.is_file():
        raise ValueError(f'{what} not found: {path}')
    return path


def build_arguments(reference, quants):
    """`run` CLI tokens for a reference GGUF and (name, path) quants; fail closed."""
    ref = model_path(reference, 'reference GGUF or checkpoint')
    if not quants:
        raise ValueError('select at least one quant')
    out = ['--reference', ref.as_posix()]
    seen = set()
    for name, path in quants:
        label = safe_label(name)
        if label.lower() in seen:
            raise ValueError(f'duplicate quant name {label!r}')
        seen.add(label.lower())
        quant = model_path(path, f"quant '{label}'")
        out += ['--quant', f'{label}={quant.as_posix()}']
    return out


def load_manifest(path):
    """Read and minimally validate a models manifest JSON; ValueError on bad input."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f'model manifest not found: {p}')
    try:
        doc = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'cannot read model manifest {p}: {exc}') from None
    quants = doc.get('quants') if isinstance(doc, dict) else None
    if not isinstance(quants, dict) or not quants:
        raise ValueError(f'model manifest {p} has no "quants" mapping')
    for name, entry in quants.items():
        if not isinstance(entry, dict) or not isinstance(entry.get('path'), str) or not entry['path'].strip():
            raise ValueError(f"model manifest {p}: quant {name!r} has no 'path'")
    return doc


def manifest_entries(manifest, root=None, bases=()):
    """{quant: entry} with resolved paths, bytes, derived_from and present flag."""
    base_dirs = [Path(b) for b in bases] or [Path(root) if root is not None else paths.engine_dir()]
    out = {}
    for name, raw in manifest['quants'].items():
        rel = Path(str(raw['path']))
        if rel.is_absolute():
            resolved = rel
        else:
            resolved = next((b / rel for b in base_dirs if (b / rel).is_file()), base_dirs[0] / rel)
        derived = gguf_dl.DERIVED_QUANTS.get(name, REFERENCE if raw.get('derivation') else None)
        out[name] = {'name': name, 'path': resolved, 'bytes': raw.get('bytes'),
                     'derived_from': derived, 'present': resolved.is_file() or resolved.is_dir()}
    return out


def quant_prompt(name, entry):
    """SelectionList label: name, size, derived base and missing state."""
    bits = [fmt_bytes(entry.get('bytes'))]
    if entry.get('derived_from'):
        bits.append(f"derived from {entry['derived_from']}")
    if not entry.get('present'):
        bits.append('missing')
    return f'{name} — ' + ', '.join(bits)


def selected_text(selected):
    """Short review fragment for the selected quant names."""
    if not selected:
        return 'no quant selected'
    return f'{len(selected)} quant' + ('s' if len(selected) != 1 else '') + ': ' + ', '.join(selected)


def quantize_bin(root):
    """Default llama-quantize path (same as tools/gguf_download.py --quantize-bin)."""
    return Path(root) / 'build' / 'bin' / ('llama-quantize' + ('.exe' if os.name == 'nt' else ''))


def bundled_path(root=None):
    """Path of the bundled models manifest (checkout docs/ or packaged resource)."""
    if root is not None:
        return Path(root) / BUNDLED_REL
    return paths.resource(BUNDLED_REL)


def load_bundled(root=None, bases=()):
    """(manifest, entries) for the bundled manifest; ValueError when missing/bad."""
    path = bundled_path(root)
    manifest = load_manifest(path)
    base_root = Path(root) if root is not None else paths.engine_dir()
    if bases:
        base_dirs = tuple(bases)
    elif root is None:
        base_dirs = (base_root, path.parent)
    else:
        base_dirs = (base_root,)
    return manifest, manifest_entries(manifest, base_root, base_dirs)


def download_bundled(manifest, selected, root, *, bases=(), log=None, hub=None, quantize=None,
                     quantize_bin_path=None):
    """Download only the selected missing bundled quants plus BF16, then derive missing derived ones.

    Never downloads unselected quants or derived quants (they are derived locally).
    Returns a short result string; raises RuntimeError (never SystemExit) on failure.
    A missing llama-quantize binary or a failed derivation is logged and reported,
    not raised, so the completed downloads stay usable."""
    say = log or (lambda msg: None)
    entries = manifest_entries(manifest, root, bases)
    unknown = [n for n in selected if n not in entries]
    if unknown:
        raise ValueError(f'unknown quant in selection: {unknown[0]!r}')
    if REFERENCE not in entries:
        raise ValueError('bundled manifest has no BF16 entry for the reference')
    fetch, derive_names = [], []
    if not entries[REFERENCE]['present']:
        fetch.append(REFERENCE)
    for name in dict.fromkeys(selected):
        if name == REFERENCE or entries[name]['present']:
            continue
        if name in gguf_dl.DERIVED_QUANTS:
            derive_names.append(name)
        else:
            fetch.append(name)
    if not fetch and not derive_names:
        return 'nothing to download — every selected weight is present'
    results = []
    if fetch:
        repo = manifest.get('repo') or gguf_dl.REPO
        revision = manifest.get('revision') or gguf_dl.REVISION
        say(f"downloading {', '.join(fetch)} from {repo} @ {revision[:12]}")
        try:
            gguf_dl.download_quants(Path(root) / CACHE_DIR, quants=fetch, repo=repo,
                                    revision=revision, hub=hub)
        except SystemExit as exc:
            raise RuntimeError(f'download failed: {exc}') from None
        results.append('downloaded ' + ', '.join(fetch))
    if derive_names:
        base_map = {n: gguf_dl.DERIVED_QUANTS[n] for n in derive_names}
        for name, base in base_map.items():
            say(f'{name} is derived from {base} with llama-quantize — deriving locally, not downloading')
        missing_base = [b for b in set(base_map.values()) if not entries[b]['path'].is_file()]
        if missing_base:
            raise RuntimeError(f'cannot derive {", ".join(derive_names)}: base {missing_base[0]} is missing')
        qbin = Path(quantize_bin_path) if quantize_bin_path else quantize_bin(root)
        try:
            made = gguf_dl.derive_quants({b: entries[b]['path'] for b in set(base_map.values())},
                                         Path(root) / CACHE_DIR, qbin, derived=base_map,
                                         quantize=quantize)
            results.append('derived ' + ', '.join(sorted(made)))
        except SystemExit as exc:
            say(f'derivation skipped: {exc}')
            results.append(f'derivation of {", ".join(derive_names)} skipped: {exc}')
    return '; '.join(results)


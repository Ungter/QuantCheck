"""Models pane: pick the reference GGUF and the quants for the interactive run.

Three sources: the bundled LiquidAI manifest (docs/results/quant-check/models.json),
a user manifest with the same schema (loaded from a path), or local files (a
reference GGUF plus named quant GGUF paths). Quants are multi-selected in a
SelectionList that shows size and present/missing; Q4_K_M is the single default.

Weights are never fetched automatically: only the Download button starts a job,
through the screen's run_job confirmation, and it downloads only the selected
missing bundled quants plus BF16 (the reference), then derives missing bundled
derived quants (Q3_K_M from BF16) with llama-quantize. The pinned tools.gguf_download
module does the work; its SystemExit failures are re-raised as normal Exceptions.

`arguments()` returns `run` CLI tokens (--reference, --quant NAME=PATH) and raises
ValueError with a useful message when a file is missing or a label is unsafe
(empty, whitespace, path separators, `..`, `=`, duplicates). `summary()` never
raises, even on an incomplete pane.
"""
import json
import math
import os
import re
from pathlib import Path

from rich.markup import escape
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Button, Collapsible, Input, Select, SelectionList, Static
from textual.widgets.selection_list import Selection

from .. import gguf_download as gguf_dl
from .. import paths
from ..model_files import model_size
from .picker import PathInput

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


# ---------------------------------------------------------------- widget
class ModelsPane(VerticalScroll):
    """Model source and quant selection with an explicit, confirmed bundled download."""

    DEFAULT_CSS = """
    ModelsPane { height: 1fr; }
    ModelsPane > * { height: auto; }
    ModelsPane #models-source { margin-bottom: 1; }
    ModelsPane .models-row { height: auto; margin-bottom: 1; }
    ModelsPane .models-row > Button {
        height: 1; min-width: 0; margin-left: 1; padding: 0 1;
        border: none; background: $boost; color: $text;
    }
    ModelsPane .models-row > Button:hover { background: $panel-lighten-2; }
    ModelsPane .models-row > Button:focus { background: $primary; color: $background; }
    ModelsPane #models-quant-name { width: 14; margin-right: 1; }
    ModelsPane #models-ref { margin-bottom: 1; }
    ModelsPane #models-add, ModelsPane #models-load, ModelsPane #models-remove { margin-top: 1; }
    ModelsPane .models-row PathInput { width: 1fr; min-width: 24; }
    ModelsPane #models-quants { max-height: 10; margin-bottom: 1; }
    ModelsPane #models-ref-line { margin-bottom: 1; }
    ModelsPane #models-note { color: $text-muted; margin-bottom: 1; }
    ModelsPane Collapsible { height: auto; }
    ModelsPane #models-details-body { color: $text-muted; }
    ModelsPane .models-off { display: none; }
    """

    def __init__(self, root=None, **kwargs):
        super().__init__(**kwargs)
        self.root = Path(root) if root is not None else None
        self._mode = None
        self._manifest = None
        self._manifest_path = None
        self._manifest_dir = None
        self._entries = {}
        self._local = {}          # name -> (Path, bytes)
        self.last_result = None

    # ------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        yield Static('Models', classes='section-title')
        yield Select([('Bundled LFM3-1.7B', 'bundled'), ('Own manifest…', 'manifest'),
                      ('Local files', 'local')], prompt='Bundled LFM3-1.7B',
                     allow_blank=False, id='models-source')
        yield Horizontal(
            PathInput(id='models-manifest-path', placeholder='path to models.json'),
            Button('Load', id='models-load'),
            classes='models-row models-off', id='models-manifest-box')
        yield Vertical(
            PathInput(id='models-ref', placeholder='Reference GGUF or checkpoint folder', folders=True),
            Horizontal(
                Input(placeholder='name', id='models-quant-name'),
                PathInput(id='models-quant-path', placeholder='Quant file or folder', folders=True),
                Button('Add', id='models-add'),
                Button('Remove', id='models-remove'),
                classes='models-row'),
            id='models-local-box', classes='models-off')
        yield Static('Quants  ·  Space to toggle', classes='section-title')
        yield Static(id='models-ref-line')
        yield SelectionList(id='models-quants')
        yield Horizontal(
            Button('Download selected', id='models-download'),
            Button('Refresh', id='models-refresh'),
            classes='models-row')
        yield Static(id='models-note')
        yield Collapsible(Static(id='models-details-body'), title='Details', collapsed=True,
                          id='models-details')

    def on_mount(self):
        self.set_source('bundled')

    # ------------------------------------------------------------ public API
    def set_source(self, mode):
        """Switch source: 'bundled', 'manifest' or 'local'."""
        if mode not in MODES:
            raise ValueError(f'unknown source {mode!r}')
        if self._mode != mode:
            self._manifest = self._manifest_path = self._manifest_dir = None
            self._entries = {}
        self._mode = mode
        self.set_note('')
        for widget_id, visible in (('#models-manifest-box', mode == 'manifest'),
                                   ('#models-local-box', mode == 'local')):
            try:
                box = self.query_one(widget_id)
            except NoMatches:
                continue
            (box.remove_class('models-off') if visible else box.add_class('models-off'))
        if mode == 'bundled':
            self._load_manifest(self._bundled_path())
        self._refresh()

    def arguments(self):
        """`run` CLI tokens: --reference <gguf> --quant NAME=PATH ...; ValueError if invalid."""
        mode = self._mode
        if mode in ('bundled', 'manifest'):
            if self._manifest is None:
                if mode == 'bundled':
                    raise ValueError(f'bundled manifest missing or unreadable: {self._bundled_path()}')
                raise ValueError('no model manifest loaded: choose Own manifest, enter a path and press Load')
            if mode == 'manifest':
                path = checked_path(self.query_one('#models-manifest-path', PathInput).value, 'manifest path')
                if path != self._manifest_path:
                    raise ValueError('Press Load to use the selected manifest.')
            entries = self._entries
            if REFERENCE not in entries:
                raise ValueError(f'manifest {self._manifest_path} has no BF16 entry for --reference')
            ref = str(entries[REFERENCE]['path'])
            selected = self._selected()
            names = [n for n in entries if n != REFERENCE and n in selected]
            if not names:
                raise ValueError('select at least one quant in the list')
            items = [(n, str(entries[n]['path'])) for n in names]
            hint = (' — download bundled weights with Download selected' if mode == 'bundled'
                    else ' — fetch the file or fix its path in the manifest')
        elif mode == 'local':
            try:
                ref = self.query_one('#models-ref', PathInput).value
                selected = self._selected()
            except NoMatches:
                raise ValueError('pane is not mounted yet') from None
            items = [(n, str(path)) for n, (path, _size) in self._local.items() if n in selected]
            if not items:
                raise ValueError('select at least one quant (add local quant files first)')
            hint = ' — add the file or fix the path'
        else:
            raise ValueError('no source selected yet')
        for name, path in items:
            if not Path(path).exists():
                raise ValueError(f"quant '{name}' file is missing: {path}{hint}")
        return build_arguments(ref, items)

    def summary(self):
        """One short review line; never raises, even when the pane is incomplete."""
        try:
            mode = self._mode
            if mode in ('bundled', 'manifest') and self._manifest is not None:
                tag = 'bundled' if mode == 'bundled' else 'manifest'
                model = self._manifest.get('model') or self._manifest.get('repo') or 'model'
                entries = self._entries
                ref = 'BF16 present' if entries.get(REFERENCE, {}).get('present') else 'BF16 missing'
                selected = [n for n in entries if n != REFERENCE and n in self._selected()]
                missing = [n for n in selected if not entries[n]['present']]
                quants = selected_text(selected)
                tail = f' ({len(missing)} missing)' if missing else ''
                return f'{model} ({tag}) · {ref} · {quants}{tail}'
            if mode == 'local':
                ref = self.query_one('#models-ref', PathInput).value.strip()
                ref_state = 'ref present' if ref and Path(ref).expanduser().exists() else 'ref missing'
                selected = [n for n in self._local if n in self._selected()]
                return f'local files · {ref_state} · {selected_text(selected)}'
            return 'no model selected yet'
        except (NoMatches, OSError, RuntimeError, ValueError):
            return 'models: summary unavailable'

    def set_note(self, text):
        """Muted note line under the actions (action results and inline errors)."""
        try:
            self.query_one('#models-note', Static).update(escape(text) if text else '')
        except NoMatches:
            pass

    # ------------------------------------------------------------ actions
    def on_select_changed(self, event: Select.Changed) -> None:
        if event.control.id == 'models-source':
            self.set_source(event.value)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == 'models-refresh':
            self.set_note('')
            self._refresh()
        elif bid == 'models-load':
            self._load_from_input()
        elif bid == 'models-add':
            self._add_local()
        elif bid == 'models-remove':
            self._remove_local()
        elif bid == 'models-download':
            self._start_download()

    def _load_from_input(self):
        self._load_manifest(self.query_one('#models-manifest-path', PathInput).value.strip())
        self._refresh()
        if self._manifest:
            self.set_note(f'Loaded {self._manifest_path.name}')

    def _load_manifest(self, path):
        """Load a manifest into the pane; a failure clears the state and sets a note."""
        try:
            path = Path(path).expanduser()
            doc = load_manifest(path)
        except (ValueError, RuntimeError, OSError) as exc:
            self._manifest, self._manifest_path, self._manifest_dir = None, None, None
            self._entries = {}
            self.set_note(f'error: {exc}')
            return
        self._manifest, self._manifest_path = doc, path
        self._manifest_dir = path.parent
        self._entries = manifest_entries(doc, self.root, self._bases())

    def use_download(self, role, label, path):
        """Assign a Hub result to the local form, preserving earlier selections."""
        path = model_path(str(path), 'downloaded model')
        if role == 'quant':
            label = safe_label(label)
            if any(n.casefold() == label.casefold() and p != path for n, (p, _) in self._local.items()):
                raise ValueError(f'{label} already exists. Choose another quant name.')
            self._local[label] = (path, model_size(path))
        self.query_one('#models-source', Select).value = 'local'
        self.set_source('local')
        if role == 'reference':
            self.query_one('#models-ref', PathInput).value = str(path)
        else:
            self._refresh(select_names=self._selected() | {label})

    def _add_local(self):
        name_input = self.query_one('#models-quant-name', Input)
        path_input = self.query_one('#models-quant-path', PathInput)
        try:
            label = safe_label(name_input.value)
            if label.lower() in {n.lower() for n in self._local}:
                raise ValueError(f'duplicate quant name {label!r}')
            path = model_path(path_input.value, f"quant '{label}'")
            self._local[label] = (path, model_size(path))
        except (ValueError, RuntimeError, OSError) as exc:
            self.set_note(f'error: {exc}')
            return
        name_input.value = ''
        path_input.value = ''
        self._refresh(select_names=self._selected() | {label})
        self.set_note(f'added {label} ({fmt_bytes(self._local[label][1])})')

    def _remove_local(self):
        selected = self._selected()
        names = [n for n in self._local if n in selected]
        if not names:
            self.set_note('select local quants to remove')
            return
        for name in names:
            del self._local[name]
        self._refresh()
        self.set_note('removed ' + ', '.join(names))

    def _start_download(self):
        if self._mode != 'bundled' or self._manifest is None:
            self.set_note('downloads are only available for the bundled manifest')
            return
        entries = self._entries
        selected = [n for n in entries if n != REFERENCE and n in self._selected()]
        fetch, derive_names = [], []
        if REFERENCE in entries and not entries[REFERENCE]['present']:
            fetch.append(REFERENCE)
        for name in selected:
            if entries[name]['present']:
                continue
            (derive_names if name in gguf_dl.DERIVED_QUANTS else fetch).append(name)
        if not fetch and not derive_names:
            self.set_note('nothing to download — every selected weight is present')
            return
        repo = self._manifest.get('repo') or gguf_dl.REPO
        if fetch and derive_names:
            title = f'Download {", ".join(fetch)} and derive {", ".join(derive_names)} from {repo}'
        elif fetch:
            title = f'Download {", ".join(fetch)} from {repo} (bundled weights)'
        else:
            title = f'Derive {", ".join(derive_names)} with llama-quantize (from bundled BF16)'
        manifest, root, bases = self._manifest, self._base(), self._bases()
        self.set_note('')
        self.screen.run_job(title,
                            lambda log: download_bundled(manifest, selected, root, bases=bases, log=log),
                            self._download_done)

    def _download_done(self, result):
        self.last_result = result
        self.set_note(str(result) if result else 'done')
        self._refresh()

    # ------------------------------------------------------------ internals
    def _base(self):
        return self.root if self.root is not None else paths.engine_dir()

    def _bases(self):
        return (self._base(),) if self._manifest_dir is None else (self._base(), self._manifest_dir)

    def _bundled_path(self):
        if self.root is not None:
            return self.root / BUNDLED_REL
        return paths.resource(BUNDLED_REL)

    def _current_entries(self):
        if self._mode == 'local':
            return {n: {'name': n, 'path': p, 'bytes': size, 'derived_from': None,
                        'present': p.exists()} for n, (p, size) in self._local.items()}
        return {n: dict(e, present=e['path'].exists()) for n, e in self._entries.items()}

    def _selected(self):
        try:
            return set(self.query_one('#models-quants', SelectionList).selected)
        except NoMatches:
            return set()

    def _refresh(self, select_names=None):
        try:
            quants = self.query_one('#models-quants', SelectionList)
            download = self.query_one('#models-download', Button)
        except NoMatches:
            return
        entries = self._current_entries()
        names = [n for n in entries if n != REFERENCE]
        keep = set(self._selected()) & set(names)
        if select_names:
            keep = set(select_names)
        elif not keep and names:
            keep = {DEFAULT_QUANT} if DEFAULT_QUANT in names else {names[0]}
        quants.clear_options()
        for name in names:
            entry = entries[name]
            quants.add_option(Selection(escape(quant_prompt(name, entry)), name,
                                        initial_state=name in keep))
        download.display = self._mode == 'bundled'
        download.disabled = self._mode != 'bundled' or self._manifest is None
        self._update_ref_line(entries)
        self._update_details(entries)

    def on_input_changed(self, event):
        if self._mode == 'local' and event.input.parent.id == 'models-ref':
            self._update_ref_line({})

    def _update_ref_line(self, entries):
        try:
            line = self.query_one('#models-ref-line', Static)
        except NoMatches:
            return
        if self._mode in ('bundled', 'manifest') and self._manifest:
            ref = entries.get(REFERENCE, {'bytes': None, 'present': False})
            state = f'{fmt_bytes(ref["bytes"])} · present' if ref['present'] else \
                f'{fmt_bytes(ref["bytes"])} · missing — ' + \
                ('use Download selected' if self._mode == 'bundled' else 'fetch it or fix the manifest')
            line.update(f'BF16 (reference) — {state}')
        elif self._mode == 'local':
            try:
                path = self.query_one('#models-ref', PathInput).value.strip()
            except NoMatches:
                path = ''
            try:
                present = bool(path) and Path(path).expanduser().exists()
            except (OSError, RuntimeError, ValueError):
                present = False
            line.update('Reference — ' + ('present' if present else 'select a file or folder'))
        else:
            line.update('BF16 (reference) — no manifest loaded')

    def _update_details(self, entries):
        try:
            body = self.query_one('#models-details-body', Static)
        except NoMatches:
            return
        lines = []
        if self._manifest:
            rev = str(self._manifest.get('revision') or '')
            lines.append(f"repo {self._manifest.get('repo', '?')} @ {rev[:12]}")
            if self._manifest.get('llamaCommit'):
                lines.append(f"llama.cpp {str(self._manifest['llamaCommit'])[:12]}")
        if self._mode != 'bundled':
            lines.extend(f"{name}: {entry['path']}" for name, entry in entries.items())
            body.update('\n'.join(escape(line) for line in lines))
            return
        lines.append(f'cache {CACHE_DIR} (nothing is downloaded automatically)')
        qbin = quantize_bin(self._base())
        lines.append(f'quantize {qbin}' + ('' if qbin.is_file()
                                           else ' (missing — derived quants need scripts/build_windows.cmd or scripts/build.sh)'))
        for name, entry in entries.items():
            if entry.get('derived_from'):
                lines.append(f"{name} = {entry['derived_from']} + llama-quantize "
                             f"({fmt_bytes(entry.get('bytes'))}; derived locally, never downloaded)")
        body.update('\n'.join(escape(line) for line in lines))

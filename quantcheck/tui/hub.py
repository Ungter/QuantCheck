"""Hub pane: inspect and download a Hugging Face model by link.

Paste a huggingface.co model, tree, blob or resolve link (or bare owner/name).
Inspect is a read-only metadata lookup in a worker thread, without confirmation,
and pins the revision to its commit sha. Download only starts on the explicit
run_job confirmation, writes into cache/hub under the repository root, reuses
the cache and re-checks free disk space, then hands the path to
screen.use_download(role, label, path). No token is read or logged and no
remote code is ever executed.
"""
import re
from pathlib import Path

from rich.markup import escape
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Button, DataTable, Input, Select, SelectionList, Static
from textual.widgets.selection_list import Selection

from .. import hub as qhub
from ..deps import project_root
from .models import fmt_bytes, safe_label

ROLES = [('Download only', 'save'), ('Use as reference', 'reference'), ('Add as quant', 'quant')]
MODES = [('Model link', 'inspect'), ('Find quants', 'find')]
_LABEL_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._+-]*$')


def asset_label(asset):
    """Select label: asset description plus its total size."""
    size = fmt_bytes(asset['size']) if asset.get('size') is not None else 'size unknown'
    return f"{asset['label']} — {size}"


def info_lines(info):
    """Markup lines for the inspection summary: pinned commit, sizes and cautions."""
    from_rev = f" (from {escape(info['revision'])})" if info['revision'] != info['sha'] else ''
    sizes = [a['size'] for a in info['assets'].values() if a.get('size') is not None]
    reach = f", up to {fmt_bytes(max(sizes))}" if sizes else ''
    lines = [f"[b]{escape(info['repo'])}[/b] @ [b]{escape(info['sha'])}[/b]{from_rev}",
             f"Pinned commit · {len(info['assets'])} asset(s){reach} · "
             f"{info.get('file_count', 0)} files in scope"]
    if info.get('subdir'):
        lines.append(f"Folder: {escape(info['subdir'])}")
    for caution in info.get('cautions') or []:
        lines.append(f"[yellow]![/] {escape(caution)}")
    return lines


def checked_label(text, asset, role):
    """Validated label for use_download; quant names follow models.safe_label."""
    label = (text or '').strip()
    if role == 'quant':
        return safe_label(label or asset['name'])
    if not label:
        return asset['name']
    if '..' in label or '/' in label or '\\' in label or not _LABEL_RE.match(label):
        raise ValueError(f'name {label!r} is unsafe: use letters, digits and . _ + - only')
    return label


def fmt_count(n):
    """Download count with thousands separators, or a dash when unknown."""
    try:
        return f'{int(n):,}' if n is not None else '—'
    except (TypeError, ValueError):
        return '—'


def sorted_rows(rows):
    """Quant repos by downloads, most downloaded first."""
    def key(row):
        try:
            return -float(row.get('downloads') or 0)
        except (TypeError, ValueError):
            return 0.0
    return sorted(rows or [], key=key)


def quant_name(asset):
    """Short quant name for a GGUF asset, via qhub.gguf_quant_name when available."""
    first = (asset.get('files') or [asset.get('name') or ''])[0].rsplit('/', 1)[-1]
    fn = getattr(qhub, 'gguf_quant_name', None)
    if fn is not None:
        try:
            name = fn(first)
            if name:
                return str(name)
        except Exception:
            pass
    name = asset.get('name') or first
    return name[:-5] if name.lower().endswith('.gguf') else name


class HubPane(VerticalScroll):
    """Inspect a Hugging Face link, then download one asset on confirmation."""

    DEFAULT_CSS = '''
    HubPane { height: 1fr; }
    HubPane > * { height: auto; }
    HubPane #hub-url { margin-bottom: 1; }
    HubPane #hub-actions { height: auto; margin-bottom: 1; }
    HubPane #hub-actions Button { margin-right: 1; min-width: 12; }
    HubPane #hub-info { margin-bottom: 1; }
    HubPane #hub-asset-row { height: auto; margin-bottom: 1; }
    HubPane #hub-asset-row > Vertical { width: 1fr; height: auto; margin-right: 1; }
    HubPane #hub-asset-row > #asset-col { width: 2fr; }
    HubPane #hub-label-row { display: none; }
    HubPane #hub-asset { width: 1fr; }
    HubPane #hub-name { width: 1fr; }
    HubPane #hub-note { color: $text-muted; margin-bottom: 1; }
    HubPane #hub-mode { width: 24; margin-bottom: 1; }
    HubPane #hub-inspect-panel, HubPane #hub-find-panel { height: auto; }
    HubPane #hub-find-panel { display: none; }
    HubPane #hub-find-url { margin-bottom: 1; }
    HubPane #hub-find-actions { height: auto; margin-bottom: 1; }
    HubPane #hub-find-actions Button { min-width: 14; }
    HubPane #hub-find-table { height: 10; margin-top: 1; }
    HubPane #hub-find-note { color: $text-muted; margin-bottom: 1; }
    HubPane #hub-find-row { color: $text-muted; margin-bottom: 1; }
    HubPane #hub-quants { display: none; margin-top: 1; }
    HubPane #hub-quant-list { height: auto; max-height: 8; margin-bottom: 1; }
    HubPane #hub-quants Button { min-width: 12; margin-right: 1; }
    HubPane #hub-ref-row { height: auto; margin-bottom: 1; }
    HubPane #hub-ref-row Static { width: 1fr; height: auto; }
    HubPane #hub-ref-line { color: $text-muted; }
    '''

    def __init__(self, root=None, **kwargs):
        super().__init__(**kwargs)
        self.root = Path(root) if root is not None else project_root()
        self.inspection = None
        self.last_result = None
        self._token = 0
        self._find_token = 0
        self._default_name = ''
        self.find_rows = {}
        self.find_base = None
        self._pending_url = None
        self._ref_action = None
        self.last_results = []

    def compose(self) -> ComposeResult:
        yield Static('Hugging Face model', classes='section-title')
        yield Select(MODES, allow_blank=False, value='inspect', id='hub-mode')
        with Vertical(id='hub-inspect-panel'):
            yield Input(placeholder='https://huggingface.co/owner/name or owner/name', id='hub-url')
            with Horizontal(id='hub-actions'):
                yield Button('Inspect', id='hub-inspect')
                yield Button('Download', variant='primary', id='hub-download', disabled=True)
            yield Static('Inspect checks file sizes. Nothing downloads until you confirm.', classes='hint')
            yield Static('Paste a link and press Inspect.', id='hub-info')
            with Horizontal(id='hub-asset-row'):
                with Vertical(id='asset-col'):
                    yield Static('Asset')
                    yield Select([('Inspect a model first', None)], allow_blank=False, disabled=True,
                                 id='hub-asset')
                with Vertical():
                    yield Static('Assign to')
                    yield Select(ROLES, allow_blank=False, value='save', id='hub-role')
            with Vertical(id='hub-label-row'):
                yield Static('Quant name')
                yield Input(placeholder='name for the quant or reference', id='hub-name')
            yield Static('', id='hub-note')
            with Vertical(id='hub-quants'):
                yield Static('Quant files', classes='section-title')
                yield SelectionList(id='hub-quant-list')
                with Horizontal(id='hub-quants-actions'):
                    yield Button('Download selected as quants', variant='primary',
                                 id='hub-quants-download', disabled=True)
                with Horizontal(id='hub-ref-row'):
                    yield Static('', id='hub-ref-line')
                    yield Button('Use as reference', id='hub-use-ref', disabled=True)
                yield Static("GGUF files and checkpoint folders can't be mixed: a quant run "
                             'uses one or the other.', classes='hint')
        with Vertical(id='hub-find-panel'):
            yield Input(placeholder='Base model link or owner/name, or any quant link', id='hub-find-url')
            with Horizontal(id='hub-find-actions'):
                yield Button('Find quants', variant='primary', id='hub-find')
            yield Static('Lists quantized repos of that base model, most downloaded first. '
                         'Enter a row to inspect it.', classes='hint')
            yield DataTable(id='hub-find-table', cursor_type='row', zebra_stripes=False)
            yield Static('', id='hub-find-row')
            yield Static('', id='hub-find-note')


    # ------------------------------------------------------------ actions
    def on_button_pressed(self, event):
        bid = event.button.id
        if bid == 'hub-inspect':
            self.inspect()
        elif bid == 'hub-download':
            self._start_download()
        elif bid == 'hub-find':
            self.find()
        elif bid == 'hub-quants-download':
            self._start_quants_download()
        elif bid == 'hub-use-ref':
            self._start_reference()

    @on(Select.Changed, '#hub-mode')
    def _mode_changed(self, event):
        find = event.value == 'find'
        try:
            self.query_one('#hub-inspect-panel').display = not find
            self.query_one('#hub-find-panel').display = find
        except NoMatches:
            return

    # ------------------------------------------------------------ find quants
    def find(self):
        """Search Hugging Face for quantized repos of a base model (read-only)."""
        text = self.query_one('#hub-find-url', Input).value.strip()
        if not text:
            self.set_find_note('enter a base model or a quant link first')
            return
        self._find_token += 1
        token = self._find_token
        self.find_rows = {}
        self.find_base = None
        try:
            self.query_one('#hub-find-row', Static).update('')
        except NoMatches:
            pass
        self.query_one('#hub-find', Button).disabled = True
        self.query_one('#hub-find-table', DataTable).clear()
        self.set_find_note('Searching…')
        self._search(text, token)

    @work(thread=True, exclusive=True)
    def _search(self, text, token):
        try:
            result = qhub.find_quants(text)
        except Exception as exc:
            self.app.call_from_thread(self._find_failed, token, str(exc) or type(exc).__name__)
        else:
            self.app.call_from_thread(self._found, token, result)

    def _find_failed(self, token, message):
        if token != self._find_token:
            return
        self.query_one('#hub-find', Button).disabled = False
        self.set_find_note(f'error: {message}')

    def _found(self, token, result):
        if token != self._find_token:
            return
        self.query_one('#hub-find', Button).disabled = False
        rows = sorted_rows((result or {}).get('rows'))
        self.find_rows = {r['repo']: r for r in rows if r.get('repo')}
        self.find_base = (result or {}).get('base')
        table = self.query_one('#hub-find-table', DataTable)
        table.clear()
        if not table.columns:
            table.add_columns('Repository', 'Format', 'Downloads', 'Runs')
        for repo, row in self.find_rows.items():
            table.add_row(repo, str(row.get('format') or '—'), fmt_count(row.get('downloads')),
                          'yes' if row.get('scorable') else 'no', key=repo)
        if rows:
            base = f' for {self.find_base}' if self.find_base else ''
            self.set_find_note(f'{len(rows)} quant repo(s){base} · Enter inspects a row')
        else:
            self.set_find_note('No quant repos found for that model.')

    @on(DataTable.RowHighlighted, '#hub-find-table')
    def _row_highlighted(self, event):
        row = self.find_rows.get(event.row_key.value)
        line = ''
        if row and not row.get('scorable'):
            line = row.get('reason') or 'download only'
        elif row:
            line = 'can be scored here'
        try:
            self.query_one('#hub-find-row', Static).update(escape(line) if line else '')
        except NoMatches:
            return

    @on(Input.Submitted, '#hub-find-url')
    def _find_submitted(self):
        self.find()

    @on(DataTable.RowSelected, '#hub-find-table')
    def _row_selected(self, event):
        repo = event.row_key.value
        if not repo:
            return
        url = f'https://huggingface.co/{repo}'
        self._pending_url = url
        self.query_one('#hub-mode', Select).value = 'inspect'
        self.query_one('#hub-url', Input).value = url

    def set_find_note(self, text):
        try:
            note = self.query_one('#hub-find-note', Static)
        except NoMatches:
            return
        note.update(escape(text) if text else '')

    @on(Input.Changed, '#hub-url')
    def _url_changed(self):
        self._token += 1
        self._clear()
        self.query_one('#hub-inspect', Button).disabled = False
        self.set_note('')
        pending, self._pending_url = self._pending_url, None
        if pending is not None and self.query_one('#hub-url', Input).value == pending:
            self.inspect()

    @on(Select.Changed, '#hub-role')
    def _role_changed(self, event):
        self.query_one('#hub-label-row').display = event.value == 'quant'

    @on(Input.Submitted, '#hub-url')
    def _url_submitted(self):
        self.inspect()

    def inspect(self):
        """Read-only metadata lookup (no confirmation, no download)."""
        text = self.query_one('#hub-url', Input).value
        try:
            qhub.parse_url(text)
        except qhub.HubError as exc:
            self._clear()
            self.set_note(f'error: {exc}')
            return
        self._token += 1
        token = self._token
        self._clear()
        self.query_one('#hub-inspect', Button).disabled = True
        self.set_note('Looking up metadata…')
        self._lookup(text, token)

    @work(thread=True, exclusive=True)
    def _lookup(self, text, token):
        try:
            info = qhub.inspect_url(text)
        except Exception as exc:
            self.app.call_from_thread(self._lookup_failed, token, str(exc) or type(exc).__name__)
        else:
            self.app.call_from_thread(self._show, token, info)

    def _lookup_failed(self, token, message):
        if token != self._token:
            return
        self.query_one('#hub-inspect', Button).disabled = False
        self.set_note(f'error: {message}')

    def _show(self, token, info):
        if token != self._token:
            return
        self.query_one('#hub-inspect', Button).disabled = False
        self.inspection = info
        default = info.get('default') or next(iter(info['assets']))
        self._default_name = info['assets'][default]['name']
        self.query_one('#hub-info', Static).update('\n'.join(info_lines(info)))
        assets = self.query_one('#hub-asset', Select)
        assets.set_options([(escape(asset_label(a)), key) for key, a in info['assets'].items()])
        assets.disabled = False
        assets.value = default
        self.query_one('#hub-name', Input).value = self._default_name
        self.query_one('#hub-download', Button).disabled = False
        self.set_note('')
        self._show_quants(token, info)

    def _show_quants(self, token, info):
        """Multi-select quant files for GGUF repos, or a reference suggestion."""
        box = self.query_one('#hub-quants', Vertical)
        listing = self.query_one('#hub-quant-list', SelectionList)
        button = self.query_one('#hub-quants-download', Button)
        ref_line = self.query_one('#hub-ref-line', Static)
        ref_btn = self.query_one('#hub-use-ref', Button)
        self._ref_action = None
        listing.clear_options()
        assets = info['assets']
        gguf = [k for k, a in assets.items() if a['kind'] == 'gguf']
        ref_key = None
        suggest = getattr(qhub, 'suggest_reference', None)
        if suggest is not None and gguf:
            try:
                ref_key = suggest(info)
            except Exception:
                ref_key = None
            if ref_key not in assets:
                ref_key = None
        candidates = [k for k in gguf if k != ref_key]
        multi = len(candidates) >= 2
        listing.display = multi
        button.display = multi
        button.disabled = True
        if multi:
            listing.add_options([
                Selection(f"{quant_name(assets[k])} — "
                          f"{fmt_bytes(assets[k]['size']) if assets[k].get('size') is not None else 'size unknown'}",
                          k) for k in candidates])
        if ref_key:
            asset = assets[ref_key]
            ref_line.update(escape(f"Suggested reference: {quant_name(asset)} — "
                                   f"{fmt_bytes(asset['size']) if asset.get('size') is not None else 'size unknown'}"))
            ref_btn.label = 'Use as reference'
            ref_btn.disabled = False
            self._ref_action = ('asset', ref_key)
        elif gguf:
            ref_line.update('No BF16/F16/F32 reference in this repo.')
            ref_btn.label = 'Use as reference'
            ref_btn.disabled = True
        elif 'checkpoint' in assets:
            ref_line.update('Reference: the base model checkpoint (safetensors)')
            ref_btn.label = 'Use base as reference'
            ref_btn.disabled = True
            if getattr(qhub, 'find_quants', None) is not None:
                self._find_base(token, info['repo'])
        else:
            ref_line.update('')
            ref_btn.disabled = True
        box.display = multi or bool(ref_key) or bool(gguf) or 'checkpoint' in assets

    @work(thread=True, exclusive=True)
    def _find_base(self, token, repo):
        try:
            found = qhub.find_quants(repo)
            base = (found or {}).get('base')
        except Exception:
            base = None
        self.app.call_from_thread(self._base_found, token, repo, base)

    def _base_found(self, token, repo, base):
        if token != self._token or not self.inspection or self.inspection['repo'] != repo:
            return
        ref_line = self.query_one('#hub-ref-line', Static)
        ref_btn = self.query_one('#hub-use-ref', Button)
        if not base or base == repo:
            ref_line.update('Reference: the base model checkpoint (not listed here)')
            return
        ref_line.update(escape(f'Reference: {base} checkpoint (safetensors)'))
        ref_btn.disabled = False
        self._ref_action = ('base', base)

    @on(SelectionList.SelectedChanged, '#hub-quant-list')
    def _quant_selection_changed(self, event):
        button = self.query_one('#hub-quants-download', Button)
        button.disabled = not bool(event.selection_list.selected)

    def _start_quants_download(self):
        info = self.inspection
        if not info:
            self.set_note('inspect a model first')
            return
        keys = list(self.query_one('#hub-quant-list', SelectionList).selected)
        if not keys:
            self.set_note('select at least one quant file')
            return
        labels, seen = {}, set()
        for key in keys:
            asset = info['assets'].get(key)
            if not asset:
                continue
            base = safe_label(quant_name(asset))
            label, n = base, 2
            while label.casefold() in seen:
                label = f'{base}-{n}'
                n += 1
            seen.add(label.casefold())
            labels[key] = label
        if not labels:
            self.set_note('select at least one quant file')
            return
        cache_dir = self.root / qhub.CACHE_DIR
        title = (f"Download {len(labels)} quant(s) from {info['repo']} @ {info['sha'][:12]}")
        self.set_note('')
        self.screen.run_job(
            title,
            lambda log: qhub.download_many(info, list(labels), cache_dir=cache_dir, log=log),
            lambda results: self._download_many_done(results, labels))

    def _download_many_done(self, results, labels):
        self.last_results = results = list(results or [])
        if not results:
            self.set_note('done')
            return
        added, errors = [], []
        for result in results:
            key = result.get('asset')
            label = labels.get(key) or safe_label(result.get('name') or 'quant')
            path = Path(result['path'])
            try:
                self.screen.use_download('quant', label, path)
            except Exception as exc:
                errors.append(f'{label}: {exc}')
            else:
                added.append(label)
        note = f"added {len(added)} quant(s): {', '.join(added)}" if added else ''
        if errors:
            note = (note + ' · ' if note else '') + 'error: ' + '; '.join(errors)
        self.set_note(note)

    def _start_reference(self):
        info, action = self.inspection, self._ref_action
        if not info or not action:
            self.set_note('no reference suggested for this model')
            return
        kind, value = action
        if kind == 'asset':
            self._download_reference(info, value)
        elif kind == 'base':
            self.query_one('#hub-use-ref', Button).disabled = True
            self.set_note(f'Looking up {value}…')
            self._lookup_base(value, self._token)

    @work(thread=True, exclusive=True)
    def _lookup_base(self, base, token):
        try:
            info = qhub.inspect_url(base)
        except Exception as exc:
            self.app.call_from_thread(self._base_failed, token, str(exc) or type(exc).__name__)
        else:
            self.app.call_from_thread(self._base_ready, token, info)

    def _base_failed(self, token, message):
        if token != self._token:
            return
        self.query_one('#hub-use-ref', Button).disabled = False
        self.set_note(f'error: {message}')

    def _base_ready(self, token, info):
        if token != self._token:
            return
        self.query_one('#hub-use-ref', Button).disabled = False
        keys = [k for k, a in info['assets'].items() if a['kind'] == 'checkpoint']
        if not keys:
            self.set_note(f"error: {info['repo']} has no safetensors checkpoint for a reference")
            return
        self.set_note('')
        self._download_reference(info, keys[0])

    def _download_reference(self, info, key):
        asset = info['assets'][key]
        try:
            cache_dir = self.root / qhub.CACHE_DIR
            plan = qhub.plan_download(info, key, cache_dir=cache_dir)
        except qhub.HubError as exc:
            self.set_note(f'error: {exc}')
            return
        verb = 'Use cached' if plan['cached'] else 'Download'
        title = (f"{verb} reference {asset['label']} ({fmt_bytes(plan['bytes'])}) from "
                 f"{info['repo']} @ {info['sha'][:12]}")
        self.set_note('')
        self.screen.run_job(title,
                            lambda log: qhub.download(info, key, cache_dir=cache_dir, log=log),
                            lambda result: self._download_done(result, 'reference', asset['name']))

    @on(Select.Changed, '#hub-asset')
    def _asset_changed(self, event):
        info = self.inspection
        if not info or event.value not in info['assets']:
            return
        new_default = info['assets'][event.value]['name']
        name = self.query_one('#hub-name', Input)
        if not name.value.strip() or name.value.strip() == self._default_name:
            name.value = new_default
        self._default_name = new_default

    def _start_download(self):
        info = self.inspection
        if not info:
            self.set_note('inspect a model first')
            return
        try:
            key = self.query_one('#hub-asset', Select).value
        except NoMatches:
            key = None
        if not key or key not in info['assets']:
            self.set_note('select an asset first')
            return
        role = self.query_one('#hub-role', Select).value or 'save'
        if role not in ('save', 'reference', 'quant'):
            role = 'save'
        asset = info['assets'][key]
        try:
            label = checked_label(self.query_one('#hub-name', Input).value, asset, role)
            cache_dir = self.root / qhub.CACHE_DIR
            plan = qhub.plan_download(info, key, cache_dir=cache_dir)
        except (ValueError, qhub.HubError) as exc:
            self.set_note(f'error: {exc}')
            return
        verb = 'Use cached' if plan['cached'] else 'Download'
        title = (f"{verb} {asset['label']} ({fmt_bytes(plan['bytes'])}) from "
                 f"{info['repo']} @ {info['sha'][:12]}")
        self.set_note('')
        self.screen.run_job(title,
                            lambda log: qhub.download(info, key, cache_dir=cache_dir, log=log),
                            lambda result: self._download_done(result, role, label))

    def _download_done(self, result, role, label):
        self.last_result = result
        if not result:
            self.set_note('done')
            return
        path = Path(result['path'])
        try:
            self.screen.use_download(role, label, path)
        except Exception as exc:
            self.set_note(f'error: {exc}')
            return
        state = 'cached' if result.get('cached') else 'downloaded'
        self.set_note(f'{state}: {label} — {path}')

    # ------------------------------------------------------------ internals
    def _clear(self):
        self.inspection = None
        self._default_name = ''
        self._ref_action = None
        try:
            self.query_one('#hub-info', Static).update('Paste a link and press Inspect.')
            self.query_one('#hub-download', Button).disabled = True
            assets = self.query_one('#hub-asset', Select)
            assets.set_options([('Inspect a model first', None)])
            assets.disabled = True
            self.query_one('#hub-name', Input).value = ''
            self.query_one('#hub-quants', Vertical).display = False
            self.query_one('#hub-quant-list', SelectionList).clear_options()
            self.query_one('#hub-quants-download', Button).disabled = True
            self.query_one('#hub-use-ref', Button).disabled = True
            self.query_one('#hub-ref-line', Static).update('')
        except NoMatches:
            return

    def set_note(self, text):
        try:
            note = self.query_one('#hub-note', Static)
        except NoMatches:
            return
        note.update(escape(text) if text else '')
        if text:
            note.scroll_visible()

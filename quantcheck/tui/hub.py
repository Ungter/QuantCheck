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
from textual.widgets import Button, Input, Select, Static

from .. import hub as qhub
from ..deps import project_root
from .models import fmt_bytes, safe_label

ROLES = [('Download only', 'save'), ('Use as reference', 'reference'), ('Add as quant', 'quant')]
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
    '''

    def __init__(self, root=None, **kwargs):
        super().__init__(**kwargs)
        self.root = Path(root) if root is not None else project_root()
        self.inspection = None
        self.last_result = None
        self._token = 0
        self._default_name = ''

    def compose(self) -> ComposeResult:
        yield Static('Hugging Face model', classes='section-title')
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

    # ------------------------------------------------------------ actions
    def on_button_pressed(self, event):
        bid = event.button.id
        if bid == 'hub-inspect':
            self.inspect()
        elif bid == 'hub-download':
            self._start_download()

    @on(Input.Changed, '#hub-url')
    def _url_changed(self):
        self._token += 1
        self._clear()
        self.query_one('#hub-inspect', Button).disabled = False
        self.set_note('')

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
        try:
            self.query_one('#hub-info', Static).update('Paste a link and press Inspect.')
            self.query_one('#hub-download', Button).disabled = True
            assets = self.query_one('#hub-asset', Select)
            assets.set_options([('Inspect a model first', None)])
            assets.disabled = True
            self.query_one('#hub-name', Input).value = ''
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

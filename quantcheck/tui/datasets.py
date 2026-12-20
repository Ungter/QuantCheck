"""Select fidelity prompts and checked problem sets without executing dataset hooks."""
import json
import os
from pathlib import Path

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (Button, RadioButton, RadioSet, SelectionList, Static, TextArea)

from .. import refpack, workloads
from ..cli import DEFAULT_WORKLOADS
from .picker import PathInput

BUNDLED_PROMPTS = ('tools/lfm3_prompts.json', 'workloads/speed-200.json')
TYPED_PROMPTS_FILE = 'typed-prompts.json'

_SOURCE_KEYS = {'src-bundled': 'bundled', 'src-path': 'path', 'src-typed': 'typed'}
_SOURCE_HINTS = {
    'bundled': 'Sample prompts for fidelity scoring.',
    'path': 'JSON: a list of strings or objects with a prompt, optional id and steps.',
    'typed': 'One prompt per line. Blank lines are skipped.',
}
_DATASETS_HINT = 'Add JSONL problems with a prompt or messages, id, max_tokens and check.'


def _norm(path):
    """Case-normalized absolute key for duplicate detection."""
    return os.path.normcase(os.path.abspath(os.fspath(Path(path))))


class DatasetsPane(VerticalScroll):
    DEFAULT_CSS = """
    DatasetsPane #typed-prompts {
        height: 6;
    }
    DatasetsPane #workloads {
        height: auto;
        max-height: 8;
    }
    DatasetsPane #add-row {
        margin-top: 1;
        height: 3;
    }
    DatasetsPane #add-row PathInput {
        width: 1fr;
        min-width: 30;
    }
    DatasetsPane #add-row Button {
        margin-left: 1;
    }
    DatasetsPane #src-bundled-box,
    DatasetsPane #src-path-box,
    DatasetsPane #src-typed-box {
        height: auto;
    }
    DatasetsPane #prompt-source,
    DatasetsPane #bundled-pick {
        layout: horizontal;
        height: auto;
    }
    DatasetsPane RadioSet RadioButton {
        margin-right: 2;
    }
    DatasetsPane #note.error {
        color: $error;
    }
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._custom = {}          # _norm(path) -> CLI token, user-added workloads
        self._prompt_counts = {}   # _norm(path) -> int or None (unreadable)
        self._case_counts = {}     # _norm(path) -> int or None (unreadable)
        self.note = ''             # last feedback line shown under the datasets list
        self.status_text = ''      # last counts/preview line rendered into #status

    # ------------------------------------------------------------- composition
    def compose(self) -> ComposeResult:
        yield Static('Prompts', classes='section-title')
        yield RadioSet(RadioButton('Samples', id='src-bundled', value=True),
                       RadioButton('JSON file', id='src-path'),
                       RadioButton('Type prompts', id='src-typed'),
                       id='prompt-source')
        with Vertical(id='src-bundled-box'):
            yield RadioSet(*[RadioButton(Path(p).name, id=f'pick-{i}', value=i == 0)
                             for i, p in enumerate(BUNDLED_PROMPTS)], id='bundled-pick')
        with Vertical(id='src-path-box'):
            yield PathInput(id='prompts-path', placeholder='path/to/prompts.json', value='')
        with Vertical(id='src-typed-box'):
            yield TextArea(id='typed-prompts')
        yield Static('', id='prompts-hint', classes='hint', markup=False)
        yield Static('Datasets', classes='section-title')
        yield SelectionList(*[(f'{Path(w).stem:<18}{self._count_cases(w) or "?"} cases', w, True)
                              for w in DEFAULT_WORKLOADS], id='workloads')
        with Horizontal(id='add-row'):
            yield PathInput(id='workload-path', placeholder='path/to/cases.jsonl (JSONL cases)', value='')
            yield Button('Add', id='add-workload')
        yield Static(_DATASETS_HINT, id='datasets-hint', classes='hint', markup=False)
        yield Static('', id='status', classes='hint', markup=False)
        yield Static('', id='note', classes='hint', markup=False)

    def on_mount(self):
        self._set_source(self._source())
        self.query_one('#note', Static).display = False
        self.call_after_refresh(self.refresh_status)

    # ------------------------------------------------------------------ events
    def on_radio_set_changed(self, event):
        if not self.is_mounted:
            return
        if event.radio_set.id == 'prompt-source':
            self._set_source(_SOURCE_KEYS.get(event.pressed.id, 'bundled'))
            self.refresh_status()
        elif event.radio_set.id == 'bundled-pick':
            self.refresh_status()

    def on_selection_list_selected_changed(self, event):
        self.refresh_status()

    def on_text_area_changed(self, event):
        self.refresh_status()

    def on_input_changed(self, event):
        self.refresh_status()

    def on_button_pressed(self, event):
        if event.button.id == 'add-workload':
            self._add_clicked()

    def _add_clicked(self):
        value = self.query_one('#workload-path', PathInput).value.strip()
        try:
            count = self.add_custom_workload(value)
        except ValueError as exc:
            self._note(str(exc), error=True)
            return
        self.query_one('#workload-path', PathInput).value = ''
        self._note(f'added {Path(value).name} ({count} cases)')

    # ------------------------------------------------------------------ source
    def _source(self):
        if not self.is_mounted:
            return 'bundled'
        pressed = self.query_one('#prompt-source', RadioSet).pressed_button
        return _SOURCE_KEYS.get(pressed.id, 'bundled') if pressed else 'bundled'

    def _set_source(self, key):
        for box, shown in (('src-bundled-box', key == 'bundled'), ('src-path-box', key == 'path'),
                           ('src-typed-box', key == 'typed')):
            self.query_one(f'#{box}').display = shown
        self.query_one('#prompts-hint', Static).update(_SOURCE_HINTS[key])

    def _bundled_path(self):
        pressed = None
        if self.is_mounted:
            pressed = self.query_one('#bundled-pick', RadioSet).pressed_button
        index = 0
        if pressed and pressed.id and pressed.id.startswith('pick-'):
            try:
                index = int(pressed.id[5:])
            except ValueError:
                index = 0
        return BUNDLED_PROMPTS[index if 0 <= index < len(BUNDLED_PROMPTS) else 0]

    def _typed_lines(self):
        if not self.is_mounted:
            return []
        return [ln.strip() for ln in self.query_one('#typed-prompts', TextArea).text.splitlines()
                if ln.strip()]

    # -------------------------------------------------------------- public API
    def add_custom_workload(self, path_str) -> int:
        """Validate a workload JSONL file and add it to the selection -> case count."""
        token = (path_str or '').strip()
        if not token:
            raise ValueError('enter a workload JSONL path to add (one case per line — '
                             'docs/quant-check/workloads.md)')
        key = _norm(token)
        if key in {_norm(w) for w in DEFAULT_WORKLOADS} | set(self._custom):
            raise ValueError(f'workload already added: {token}')
        try:
            doc = workloads.load_workload(token)
        except workloads.WorkloadError as exc:
            raise ValueError(str(exc)) from None
        self._reject_unit_tests(doc, token)
        self._custom[key] = token
        self._case_counts[key] = doc['caseCount']
        self.query_one('#workloads', SelectionList).add_option(
            (Text(f"{Path(token).name:<18}  {doc['caseCount']} cases"), token, True))
        self.refresh_status()
        return doc['caseCount']

    def arguments(self, out_dir: Path) -> list[str]:
        """`run` CLI tokens for the current choice; ValueError until at least one
        prompt and one dataset are selected. Only typed prompts are materialized
        (into out_dir); inputs are read, never written."""
        selected = self._workloads_argument()
        return ['--prompts', self._prompts_argument(Path(out_dir)), '--workloads', *selected]

    def summary(self) -> str:
        """One-line state of the current choice. Never raises and never writes."""
        try:
            return f'prompts: {self._prompts_summary()} · datasets: {self._workloads_summary()}'
        except (OSError, ValueError, RuntimeError):
            return 'prompts: ? · datasets: ?'

    def refresh_status(self):
        if not self.is_mounted:
            return
        preview = self._preview()
        selected = self.query_one('#workloads', SelectionList).selected
        n = len(selected)
        self.status_text = f"{self._prompts_summary()}    ·    {n} problem set{'s' if n != 1 else ''} selected"
        self.query_one('#status', Static).update(self.status_text)
        if self._source() == 'bundled':
            self.query_one('#prompts-hint', Static).update(preview or _SOURCE_HINTS['bundled'])

    # -------------------------------------------------------------- validation
    def _reject_unit_tests(self, doc, where):
        for case in doc['cases']:
            if (case.get('check') or {}).get('type') == 'unit_test':
                raise ValueError(f"{where}: case {case['id']!r} has a unit_test check (it runs an "
                                 'external command) — the wizard only imports data, it never '
                                 'executes code; remove these cases')

    def _prompts_argument(self, out_dir):
        src = self._source()
        if src == 'bundled':
            path = self._bundled_path()
            if not Path(path).is_file():
                raise ValueError(f'bundled prompt set not found: {path} — start from the repo '
                                 'root or pick another source')
            self._check_prompts(path)
            return path
        if src == 'path':
            value = self.query_one('#prompts-path', PathInput).value.strip()
            if not value:
                raise ValueError('no prompts: pick a bundled sample set, enter a JSON path or type '
                                 'prompts — run needs prompts (fidelity) and datasets (outcomes)')
            self._check_prompts(value)
            return value
        lines = self._typed_lines()
        if not lines:
            raise ValueError('no prompts: type at least one prompt (one per line) or pick another '
                             'source — run needs prompts (fidelity) and datasets (outcomes)')
        return str(self._materialize_typed(lines, out_dir))

    def _check_prompts(self, path):
        try:
            refpack.load_prompts_file(path)
        except refpack.RefpackError as exc:
            raise ValueError(str(exc)) from None

    def _materialize_typed(self, lines, out_dir):
        doc = {'prompts': [{'id': f'p{i}', 'prompt': line} for i, line in enumerate(lines)]}
        target = Path(out_dir) / TYPED_PROMPTS_FILE
        payload = json.dumps(doc, ensure_ascii=False, indent=1)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and target.read_text(encoding='utf-8') == payload:
                return target
            with target.open('x', encoding='utf-8') as stream:
                stream.write(payload)
        except OSError as exc:
            raise ValueError(f'cannot write typed prompts to {target}: {exc}') from None
        return target

    def _workloads_argument(self):
        tokens = list(self.query_one('#workloads', SelectionList).selected)
        if not tokens:
            raise ValueError('no datasets: select at least one problem set (built-in presets or '
                             'your own JSONL) — run needs workload cases for the outcome checks')
        names = [Path(token).stem.casefold() for token in tokens]
        if len(set(names)) != len(names):
            raise ValueError('Selected datasets need different file names (preset names must be unique).')
        for token in tokens:
            try:
                doc = workloads.load_workload(token)
            except workloads.WorkloadError as exc:
                raise ValueError(str(exc)) from None
            self._reject_unit_tests(doc, token)
            self._case_counts[_norm(token)] = doc['caseCount']
        return tokens

    # ----------------------------------------------------------------- status
    def _count_prompts(self, path):
        key = _norm(path)
        if key not in self._prompt_counts:
            try:
                self._prompt_counts[key] = len(refpack.load_prompts_file(path))
            except (refpack.RefpackError, OSError):
                self._prompt_counts[key] = None
        return self._prompt_counts[key]

    def _count_cases(self, token):
        key = _norm(token)
        if key not in self._case_counts:
            try:
                self._case_counts[key] = workloads.load_workload(token)['caseCount']
            except (workloads.WorkloadError, OSError):
                self._case_counts[key] = None
        return self._case_counts[key]

    def _prompts_summary(self):
        src = self._source()
        if src == 'typed':
            n = len(self._typed_lines())
            return f'{n} typed' if n else 'none typed'
        path = self.query_one('#prompts-path', PathInput).value.strip() if src == 'path' \
            else self._bundled_path()
        if src == 'path' and not path:
            return 'none'
        count = self._count_prompts(path)
        name = Path(path).name
        return f'{name} ({count} prompts)' if isinstance(count, int) else f'{name} (unreadable)'

    def _workloads_summary(self):
        tokens = self.query_one('#workloads', SelectionList).selected
        if not tokens:
            return 'none selected'
        counts = [self._count_cases(t) for t in tokens]
        names = ', '.join(Path(t).stem for t in tokens[:3])
        if len(tokens) > 3:
            names += f' +{len(tokens) - 3} more'
        if None in counts:
            return f'{names} (unreadable)'
        total = sum(counts)
        return f"{names} — {total} case{'s' if total != 1 else ''}"

    def _preview(self):
        if self._source() != 'bundled':
            return ''
        try:
            first = refpack.load_prompts_file(self._bundled_path())[0]['prompt']
        except (refpack.RefpackError, ValueError):
            return ''
        text = ' '.join(first.split())
        return 'Example: ' + (text[:60] + '…' if len(text) > 60 else text)

    def _note(self, text, error=False):
        self.note = text
        st = self.query_one('#note', Static)
        st.update(text)
        st.display = bool(text)
        st.set_class(error, 'error')
        st.scroll_visible()


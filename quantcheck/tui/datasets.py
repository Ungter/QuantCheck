"""Select fidelity prompts and checked problem sets without executing dataset hooks."""
import json
import os
from pathlib import Path

from rich.markup import escape
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (Button, Collapsible, Input, RadioButton, RadioSet, Select,
                             SelectionList, Static, TextArea)

from .. import hf_datasets, paths, refpack, workloads
from ..cli import DEFAULT_WORKLOADS
from .picker import PathInput

BUNDLED_PROMPTS = tuple(paths.resource_str(n) for n in (
    'tools/lfm3_prompts.json', 'workloads/speed-200.json'))
TYPED_PROMPTS_FILE = 'typed-prompts.json'

_SOURCE_KEYS = {'src-bundled': 'bundled', 'src-path': 'path', 'src-typed': 'typed', 'src-hf': 'hf'}
_SOURCE_HINTS = {
    'bundled': 'Sample prompts for fidelity scoring.',
    'path': 'JSON: a list of strings or objects with a prompt, optional id and steps.',
    'typed': 'One prompt per line. Blank lines are skipped.',
    'hf': 'Prompts imported from Hugging Face.',
}
_DATASETS_HINT = 'Add JSONL problems with a prompt or messages, id, max_tokens and check.'
_HF_HINT = 'Reads rows through the public datasets server. Nothing is fetched until you press Inspect or Add.'
_USE_AS_OPTIONS = [('Prompts (fidelity)', 'prompts'), ('Problem set', 'problems'), ('Both', 'both')]
_CHECK_OPTIONS = [('none (prompts only)', 'none'), ('exact', 'exact'), ('contains', 'contains'),
                  ('number', 'number'), ('choice', 'choice')]
_HF_PRESET_OPTIONS = [('Preset: choose one…', '')] + [
    (escape(p['label']), p['id']) for p in hf_datasets.PRESETS]


def _norm(path):
    """Case-normalized absolute key for duplicate detection."""
    return os.path.normcase(os.path.abspath(os.fspath(Path(path))))


def _clip(text, limit=48):
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1] + '…'


def preview_text(info):
    """Two preview rows as calm, clipped 'field: value' lines."""
    rows = info.get('preview') or []
    if not rows:
        return 'Preview: no rows returned.'
    lines = ['Preview:']
    for item in rows[:2]:
        row = item.get('row') or {}
        cells = [f'{name}: {_clip(hf_datasets.text_value(value))}' for name, value in list(row.items())[:4]]
        lines.append('  ' + ' · '.join(cells))
    return '\n'.join(lines)


def info_text(info):
    """One summary line: dataset, config/split, row count and pinned commit."""
    parts = [info['dataset'], f"{info['config']}/{info['split']}"]
    if info.get('totalRows') is not None:
        parts.append(f"{info['totalRows']} rows")
    if info.get('commit'):
        parts.append(f"commit {info['commit'][:12]}")
    lines = [' · '.join(parts)]
    if info.get('commitNote'):
        lines.append(f"commit not pinned: {info['commitNote']}")
    return '\n'.join(lines)


class DatasetsPane(VerticalScroll):
    DEFAULT_CSS = """
    DatasetsPane #typed-prompts {
        height: 6;
    }
    DatasetsPane #workloads {
        height: auto;
        max-height: 8;
    }
    DatasetsPane #hf-prompts {
        height: auto;
        max-height: 6;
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
    DatasetsPane #src-typed-box,
    DatasetsPane #src-hf-box {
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
    DatasetsPane #note.error,
    DatasetsPane #hf-note.error {
        color: $error;
    }
    DatasetsPane #hf-section {
        height: auto;
        margin-top: 1;
    }
    DatasetsPane #hf-section Contents {
        height: auto;
        padding: 0 1 0 0;
    }
    DatasetsPane #hf-section Select {
        width: 1fr;
    }
    DatasetsPane #hf-link-row,
    DatasetsPane #hf-selects,
    DatasetsPane #hf-fields,
    DatasetsPane #hf-options,
    DatasetsPane #hf-add-row,
    DatasetsPane #hf-choices-col {
        height: auto;
    }
    DatasetsPane .hf-col {
        width: 1fr;
        height: auto;
        margin-right: 1;
    }
    DatasetsPane #hf-link-row Input {
        width: 1fr;
    }
    DatasetsPane #hf-link-row Button {
        margin-left: 1;
        min-width: 10;
    }
    DatasetsPane #hf-rows Input {
        width: 8;
    }
    DatasetsPane #hf-info,
    DatasetsPane #hf-preview,
    DatasetsPane #hf-note {
        height: auto;
        color: $text-muted;
        padding: 0;
    }
    DatasetsPane #hf-add-row Button {
        min-width: 10;
    }
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._custom = {}          # _norm(path) -> CLI token, user-added workloads
        self._prompt_counts = {}   # _norm(path) -> int or None (unreadable)
        self._case_counts = {}     # _norm(path) -> int or None (unreadable)
        self.note = ''             # last feedback line shown under the datasets list
        self.status_text = ''      # last counts/preview line rendered into #status
        self.fetch = None          # tests may inject a datasets-server fetch callable
        self.commit = None         # tests may inject a commit lookup
        self.hf_note = ''          # last Hugging Face import feedback line
        self._imports = {}         # 'hf://<stem>' -> hf_datasets.build_import() output
        self._hf_info = None       # last inspected dataset
        self._hf_token = 0         # stale worker guard
        self._hf_prompts_key = None
        self._hf_prev_selected = set()
        self._hf_updating = False
        self._hf_ignore = None
        self._hf_defaults = {}

    # ------------------------------------------------------------- composition
    def compose(self) -> ComposeResult:
        yield Static('Prompts', classes='section-title')
        yield RadioSet(RadioButton('Samples', id='src-bundled', value=True),
                       RadioButton('JSON file', id='src-path'),
                       RadioButton('Type prompts', id='src-typed'),
                       RadioButton('Hugging Face', id='src-hf'),
                       id='prompt-source')
        with Vertical(id='src-bundled-box'):
            yield RadioSet(*[RadioButton(Path(p).name, id=f'pick-{i}', value=i == 0)
                             for i, p in enumerate(BUNDLED_PROMPTS)], id='bundled-pick')
        with Vertical(id='src-path-box'):
            yield PathInput(id='prompts-path', placeholder='path/to/prompts.json', value='')
        with Vertical(id='src-typed-box'):
            yield TextArea(id='typed-prompts')
        with Vertical(id='src-hf-box'):
            yield SelectionList(id='hf-prompts')
        yield Static('', id='prompts-hint', classes='hint', markup=False)
        yield Static('Datasets', classes='section-title')
        yield SelectionList(*[(f'{Path(w).stem:<18}{self._count_cases(w) or "?"} cases', w, True)
                              for w in DEFAULT_WORKLOADS], id='workloads')
        with Horizontal(id='add-row'):
            yield PathInput(id='workload-path', placeholder='path/to/cases.jsonl (JSONL cases)', value='')
            yield Button('Add', id='add-workload')
        yield Static(_DATASETS_HINT, id='datasets-hint', classes='hint', markup=False)
        with Collapsible(title='Import from Hugging Face', collapsed=True, id='hf-section'):
            yield Select(_HF_PRESET_OPTIONS, allow_blank=False, value='', id='hf-preset')
            with Horizontal(id='hf-link-row'):
                yield Input(placeholder='huggingface.co/datasets/owner/name or owner/name', id='hf-link')
                yield Button('Inspect', id='hf-inspect')
            yield Static(_HF_HINT, classes='hint', markup=False)
            yield Static('', id='hf-info', markup=False)
            with Horizontal(id='hf-selects'):
                with Vertical(classes='hf-col'):
                    yield Static('Config', classes='hint')
                    yield Select([('—', None)], allow_blank=False, disabled=True, id='hf-config')
                with Vertical(classes='hf-col'):
                    yield Static('Split', classes='hint')
                    yield Select([('—', None)], allow_blank=False, disabled=True, id='hf-split')
            with Horizontal(id='hf-fields'):
                with Vertical(classes='hf-col'):
                    yield Static('Prompt field', classes='hint')
                    yield Select([('—', None)], allow_blank=False, disabled=True, id='hf-prompt-field')
                with Vertical(classes='hf-col'):
                    yield Static('Answer field', classes='hint')
                    yield Select([('—', None)], allow_blank=False, disabled=True, id='hf-answer-field')
            with Vertical(id='hf-choices-col'):
                yield Static('Choices field', classes='hint')
                yield Select([('—', None)], allow_blank=False, disabled=True, id='hf-choices-field')
            yield Input(placeholder='Template (optional), e.g. {instruction} {input}', id='hf-template')
            with Horizontal(id='hf-options'):
                with Vertical(classes='hf-col'):
                    yield Static('Use as', classes='hint')
                    yield Select(_USE_AS_OPTIONS, allow_blank=False, value='prompts', id='hf-use-as')
                with Vertical(classes='hf-col'):
                    yield Static('Check', classes='hint')
                    yield Select(_CHECK_OPTIONS, allow_blank=False, value='none', id='hf-check')
                with Vertical(classes='hf-col'):
                    yield Static('Rows', classes='hint')
                    yield Input(value=str(hf_datasets.DEFAULT_ROWS), id='hf-rows')
            yield Static('', id='hf-preview', markup=False)
            with Horizontal(id='hf-add-row'):
                yield Button('Add', variant='primary', id='hf-add')
            yield Static('', id='hf-note', markup=False)
        yield Static('', id='status', classes='hint', markup=False)
        yield Static('', id='note', classes='hint', markup=False)

    def on_mount(self):
        self._set_source(self._source())
        self.query_one('#note', Static).display = False
        self.query_one('#hf-choices-col').display = False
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
        sel = getattr(event, 'selection_list', None)
        if sel is not None and sel.id == 'hf-prompts':
            self._hf_prompt_selected(sel)
        self.refresh_status()

    def on_text_area_changed(self, event):
        self.refresh_status()

    def on_input_changed(self, event):
        self.refresh_status()

    def on_button_pressed(self, event):
        if event.button.id == 'add-workload':
            self._add_clicked()
        elif event.button.id == 'hf-inspect':
            self.inspect()
        elif event.button.id == 'hf-add':
            self._hf_add_clicked()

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
                           ('src-typed-box', key == 'typed'), ('src-hf-box', key == 'hf')):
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

    # ------------------------------------------------------- Hugging Face import
    def inspect(self):
        """Read-only lookup of the pasted dataset link (worker thread, no writes)."""
        text = self.query_one('#hf-link', Input).value
        try:
            hf_datasets.parse_link(text)
        except hf_datasets.HfDatasetsError as exc:
            self._hf_note(f'error: {exc}', error=True)
            return
        self._hf_token += 1
        token = self._hf_token
        self.query_one('#hf-inspect', Button).disabled = True
        self._hf_note('Looking up the dataset…')
        self._hf_lookup(text, token)

    @work(thread=True, exclusive=True, group='hf-inspect')
    def _hf_lookup(self, text, token):
        try:
            info = hf_datasets.inspect_dataset(text, fetch=self.fetch, commit=self.commit)
        except Exception as exc:
            self.app.call_from_thread(self._hf_failed, token, str(exc) or type(exc).__name__)
        else:
            self.app.call_from_thread(self._hf_show, token, info)

    @work(thread=True, exclusive=True, group='hf-preview')
    def _hf_preview_lookup(self, info, config, split, token):
        try:
            fresh = hf_datasets.inspect_split(info, config, split, fetch=self.fetch)
        except Exception as exc:
            self.app.call_from_thread(self._hf_failed, token, str(exc) or type(exc).__name__)
        else:
            self.app.call_from_thread(self._hf_show, token, fresh, True)

    @work(thread=True, exclusive=True, group='hf-add')
    def _hf_fetch(self, info, token, options):
        try:
            total = info.get('totalRows')
            if not isinstance(total, int) or isinstance(total, bool) or total < 1:
                raise hf_datasets.HfDatasetsError('the datasets server did not report the row count '
                                                   'for this split')
            seed = hf_datasets.seed_for(info['dataset'], info['config'], info['split'])
            indices = hf_datasets.sample_indices(total, options['count'], seed, mode='sample')
            rows = hf_datasets.fetch_rows(info['dataset'], info['config'], info['split'], indices,
                                          fetch=self.fetch, features=info.get('features') or [])
            imported = hf_datasets.build_import(
                info, rows, use_as=options['use_as'], prompt_field=options['prompt_field'],
                template=options['template'], answer_field=options['answer_field'],
                choices_field=options['choices_field'], check=options['check'], mode='sample', seed=seed)
        except Exception as exc:
            self.app.call_from_thread(self._hf_add_failed, token, str(exc) or type(exc).__name__)
        else:
            self.app.call_from_thread(self._hf_added, token, imported)

    def _hf_failed(self, token, message):
        if token != self._hf_token:
            return
        self.query_one('#hf-inspect', Button).disabled = False
        self.query_one('#hf-add', Button).disabled = False
        self._hf_note(f'error: {message}', error=True)

    def _hf_show(self, token, info, keep_fields=False):
        if token != self._hf_token:
            return
        self.query_one('#hf-inspect', Button).disabled = False
        self._hf_info = info
        self._hf_ignore = None
        self._hf_apply_info(info, keep_fields=keep_fields)
        self.query_one('#hf-info', Static).update(info_text(info))
        self.query_one('#hf-preview', Static).update(preview_text(info))
        self._hf_note('')

    def _hf_apply_info(self, info, keep_fields=False):
        configs = info.get('configs') or []
        config_select = self.query_one('#hf-config', Select)
        config_select.set_options([(escape(c['config']), c['config']) for c in configs])
        config_select.disabled = not configs
        self._hf_updating = True
        try:
            if configs:
                config_select.value = info['config']
        finally:
            self._hf_updating = False
        self._hf_set_splits(info['config'], info['split'])
        self._hf_set_fields(info.get('features') or [], keep=keep_fields)

    def _hf_set_splits(self, config, split):
        info = self._hf_info or {}
        cfg = next((c for c in info.get('configs') or [] if c['config'] == config), None)
        splits = cfg['splits'] if cfg else []
        select = self.query_one('#hf-split', Select)
        options = [(escape(s['split'] + (f" ({s['rows']})" if s.get('rows') is not None else '')),
                    s['split']) for s in splits]
        select.set_options(options or [('—', None)])
        select.disabled = not options
        if options:
            select.value = split if any(s['split'] == split for s in splits) else splits[0]['split']

    def _hf_set_fields(self, features, keep=False):
        def current(widget_id):
            try:
                return self.query_one(widget_id, Select).value
            except Exception:
                return None

        text_fields = [f['name'] for f in features if f.get('kind') == 'text']
        answer_fields = [f['name'] for f in features if f.get('kind') in ('text', 'number', 'class', 'bool')]
        list_fields = [f['name'] for f in features if f.get('kind') == 'list']
        defaults = self._hf_defaults or {}

        def preferred(wanted, names, usual):
            if wanted in names:
                return wanted
            for name in usual:
                if name in names:
                    return name
            return names[0] if names else None

        def choose(widget_id, names, wanted, usual):
            select = self.query_one(widget_id, Select)
            select.set_options([('(none)', None)] + [(escape(n), n) for n in names])
            select.disabled = not names
            picked = current(widget_id) if keep else None
            if picked not in names:
                picked = preferred(wanted, names, usual)
            select.value = picked

        choose('#hf-prompt-field', text_fields, defaults.get('promptField'),
               ('question', 'prompt', 'instruction', 'text', 'input'))
        choose('#hf-answer-field', answer_fields, defaults.get('answerField'),
               ('answer', 'label', 'target', 'output', 'completion'))
        choose('#hf-choices-field', list_fields, defaults.get('choicesField'),
               ('choices', 'options'))

    def _hf_prompt_selected(self, sel):
        if self._hf_updating:
            return
        selected = list(sel.selected)
        fresh = [k for k in selected if k not in self._hf_prev_selected]
        if len(selected) > 1:
            keep = fresh[-1] if fresh else selected[0]
            self._hf_updating = True
            try:
                for key in selected:
                    if key != keep:
                        sel.deselect(key)
            finally:
                self._hf_updating = False
            selected = [keep]
        self._hf_prompts_key = selected[0] if selected else None
        self._hf_prev_selected = set(selected)

    @on(Select.Changed, '#hf-preset')
    def _hf_preset_changed(self, event):
        preset = hf_datasets.preset(event.value) if event.value else None
        if not preset:
            return
        self.query_one('#hf-link', Input).value = (
            f"{preset['dataset']}/{preset['config']}/{preset['split']}")
        self.query_one('#hf-template', Input).value = preset['template']
        self.query_one('#hf-rows', Input).value = str(hf_datasets.DEFAULT_ROWS)
        self.query_one('#hf-use-as', Select).value = preset['useAs']
        self.query_one('#hf-check', Select).value = preset['check']
        self._hf_sync_check(preset['check'])
        self._hf_defaults = {'promptField': preset['promptField'] or None,
                             'answerField': preset['answerField'] or None,
                             'choicesField': preset['choicesField'] or None}
        self.inspect()

    @on(Select.Changed, '#hf-check')
    def _hf_check_changed(self, event):
        self._hf_sync_check(event.value)

    def _hf_sync_check(self, check):
        self.query_one('#hf-choices-col').display = check == 'choice'

    @on(Select.Changed, '#hf-config')
    def _hf_config_changed(self, event):
        info = self._hf_info
        if not info or not event.value:
            return
        if event.value != self.query_one('#hf-config', Select).value:
            return                       # stale message from a programmatic update
        if event.value == info['config']:
            return
        cfg = next((c for c in info.get('configs') or [] if c['config'] == event.value), None)
        if cfg is None or not cfg['splits']:
            return
        split = cfg['splits'][0]['split']
        self._hf_set_splits(event.value, split)
        self._hf_ignore = (event.value, split)
        self._hf_refresh_preview(event.value, split)

    @on(Select.Changed, '#hf-split')
    def _hf_split_changed(self, event):
        info = self._hf_info
        if not info or not event.value:
            return
        if event.value != self.query_one('#hf-split', Select).value:
            return                       # stale message from a programmatic update
        config = self.query_one('#hf-config', Select).value
        if (config, event.value) == self._hf_ignore:
            return
        if config == info['config'] and event.value == info['split']:
            return
        self._hf_refresh_preview(config, event.value)

    def _hf_refresh_preview(self, config, split):
        if not self._hf_info or not config or not split:
            return
        self._hf_token += 1
        token = self._hf_token
        self._hf_note('Loading preview…')
        self._hf_preview_lookup(self._hf_info, config, split, token)

    def _hf_rows_value(self):
        text = self.query_one('#hf-rows', Input).value.strip()
        if not text.isdecimal() or not 1 <= int(text) <= hf_datasets.MAX_ROWS:
            raise ValueError(f'rows must be a whole number from 1 to {hf_datasets.MAX_ROWS}')
        value = int(text)
        total = (self._hf_info or {}).get('totalRows')
        if isinstance(total, int) and total > 0:
            value = min(value, total)
        return value

    def _hf_add_clicked(self):
        info = self._hf_info
        if not info:
            self._hf_note('error: inspect a dataset first', error=True)
            return
        try:
            count = self._hf_rows_value()
            use_as = self.query_one('#hf-use-as', Select).value or 'prompts'
            check = self.query_one('#hf-check', Select).value or 'none'
            prompt_field = self.query_one('#hf-prompt-field', Select).value
            answer_field = self.query_one('#hf-answer-field', Select).value
            choices_field = self.query_one('#hf-choices-field', Select).value if check == 'choice' else None
            template = self.query_one('#hf-template', Input).value.strip() or None
            if not prompt_field and not template:
                raise ValueError('choose a prompt field or enter a template')
            if use_as in ('problems', 'both') and check == 'none':
                raise ValueError('problem sets need a check preset (exact, contains, number or choice)')
            if use_as in ('problems', 'both') and not answer_field:
                raise ValueError(f'the {check} check needs an answer field')
        except ValueError as exc:
            self._hf_note(f'error: {exc}', error=True)
            return
        self._hf_token += 1
        token = self._hf_token
        self.query_one('#hf-add', Button).disabled = True
        self._hf_note(f'Fetching {count} rows…')
        self._hf_fetch(info, token, {'count': count, 'use_as': use_as, 'check': check,
                                     'prompt_field': prompt_field, 'answer_field': answer_field,
                                     'choices_field': choices_field, 'template': template})

    def _hf_add_failed(self, token, message):
        if token != self._hf_token:
            return
        self.query_one('#hf-add', Button).disabled = False
        self._hf_note(f'error: {message}', error=True)

    def _hf_added(self, token, imported):
        if token != self._hf_token:
            return
        self.query_one('#hf-add', Button).disabled = False
        key = f"hf://{imported['stem']}"
        if key in self._imports:
            self._hf_note(f"already added: {imported['stem']}")
            return
        self._imports[key] = imported
        label = imported['stem']
        if imported.get('prompts'):
            prompts = self.query_one('#hf-prompts', SelectionList)
            prompts.add_option((Text(f"{label}  {imported['promptCount']} prompts"), key, False))
            self._hf_prompts_key = key
            self._hf_prev_selected = {key}
            self._hf_updating = True
            try:
                for other in list(prompts.selected):
                    if other != key:
                        prompts.deselect(other)
                prompts.select(key)
            finally:
                self._hf_updating = False
            self.query_one('#src-hf', RadioButton).value = True
        if imported.get('cases'):
            self.query_one('#workloads', SelectionList).add_option(
                (Text(f"{label:<18}  {imported['caseCount']} cases"), key, True))
        self._hf_note(f"added {label} ({imported['rowCount']} rows)")
        self.refresh_status()

    def _hf_write(self, key, out_dir):
        imported = self._imports.get(key)
        if imported is None:
            raise ValueError('the Hugging Face import is no longer available — add it again')
        try:
            return hf_datasets.write_import(imported, out_dir)
        except hf_datasets.HfDatasetsError as exc:
            raise ValueError(str(exc)) from None

    def _hf_note(self, text, error=False):
        self.hf_note = text
        if not self.is_mounted:
            return
        try:
            st = self.query_one('#hf-note', Static)
        except Exception:
            return
        st.update(text)
        st.set_class(error, 'error')
        if text:
            st.scroll_visible()

    # -------------------------------------------------------------- public API
    def add_custom_workload(self, path_str) -> int:
        """Validate a workload JSONL file and add it to the selection -> case count."""
        token = (path_str or '').strip()
        if not token:
            raise ValueError('enter a workload JSONL path to add (one case per line: '
                             '{"id", "prompt" or "messages", "max_tokens", "check"})')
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
        out = Path(out_dir)
        selected = self._workloads_argument(out)
        return ['--prompts', self._prompts_argument(out), '--workloads', *selected]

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
        if src == 'hf':
            key = self._hf_prompts_key
            if not key or key not in self._imports:
                raise ValueError('no prompts: import a Hugging Face dataset (Add), pick a bundled '
                                 'sample set, enter a JSON path or type prompts — run needs prompts '
                                 '(fidelity) and datasets (outcomes)')
            written = self._hf_write(key, out_dir)
            if written['promptsPath'] is None:
                raise ValueError(f"{self._imports[key]['stem']} was imported without prompts")
            path = str(written['promptsPath'])
            self._check_prompts(path)
            return path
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

    def _workloads_argument(self, out_dir=None):
        tokens = list(self.query_one('#workloads', SelectionList).selected)
        if not tokens:
            raise ValueError('no datasets: select at least one problem set (built-in presets or '
                             'your own JSONL) — run needs workload cases for the outcome checks')
        resolved = []
        for token in tokens:
            if token in self._imports:
                if not self._imports[token].get('cases'):
                    raise ValueError(f"{self._imports[token]['stem']} was imported as prompts only — "
                                     'add it again as a problem set or Both')
                written = self._hf_write(token, out_dir)
                resolved.append(str(written['workloadPath']))
            else:
                resolved.append(token)
        names = [Path(token).stem.casefold() for token in resolved]
        if len(set(names)) != len(names):
            raise ValueError('Selected datasets need different file names (preset names must be unique).')
        for token in resolved:
            try:
                doc = workloads.load_workload(token)
            except workloads.WorkloadError as exc:
                raise ValueError(str(exc)) from None
            self._reject_unit_tests(doc, token)
            self._case_counts[_norm(token)] = doc['caseCount']
        return resolved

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
        if token in self._imports:
            return self._imports[token].get('caseCount') or None
        key = _norm(token)
        if key not in self._case_counts:
            try:
                self._case_counts[key] = workloads.load_workload(token)['caseCount']
            except (workloads.WorkloadError, OSError):
                self._case_counts[key] = None
        return self._case_counts[key]

    def _display_name(self, token):
        if token in self._imports:
            return self._imports[token]['stem']
        return Path(token).stem

    def _prompts_summary(self):
        src = self._source()
        if src == 'typed':
            n = len(self._typed_lines())
            return f'{n} typed' if n else 'none typed'
        if src == 'hf':
            key = self._hf_prompts_key
            if not key or key not in self._imports:
                return 'none'
            imported = self._imports[key]
            return f"{imported['stem']} ({imported['promptCount']} prompts)"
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
        names = ', '.join(self._display_name(t) for t in tokens[:3])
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


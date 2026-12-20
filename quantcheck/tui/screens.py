"""Drill-down screens of the TUI: flips -> flip detail, outcomes -> case detail,
devices. Each reads the app's RunState; refresh_data() is called by the app
while events keep arriving."""
from rich.cells import cell_len
from rich.console import Group
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Static

from . import diff as D
from . import render as R
from .state import CASE_FILTERS, FILTER_LABELS, FILTERS, token_text

FLIP_COLUMNS = ('Class', 'Prompt', 'Pos', 'Reference', 'Quant', 'Ref margin', 'KLD')
CASE_COLUMNS = ('Outcome', 'Preset', 'Case', 'Ref', 'Quant', 'First divergence', 'Ref margin')


def _cell_width(cell):
    return cell.cell_len if isinstance(cell, Text) else cell_len(str(cell))


def fill_table(table, columns, rows):
    """Replace a table's columns and rows; widths fit the widest cell of each column."""
    table.clear(columns=True)
    widths = [cell_len(c) for c in columns]
    for row in rows:
        widths = [max(w, _cell_width(c)) for w, c in zip(widths, row)]
    table.cell_padding = 2 if sum(widths) + len(columns) * 4 + 6 <= table.app.size.width else 1
    table.zebra_stripes = True
    for label, width in zip(columns, widths):
        table.add_column(label, width=width)
    height = 2 if table.app.size.height >= 32 else 1
    for i, row in enumerate(rows):
        table.add_row(*[Text(c) if isinstance(c, str) else c for c in row], key=str(i), height=height)


def _same(a, b):
    return a is not None and [id(x) for x in a] == [id(x) for x in b]


class FlipsScreen(Screen):
    BINDINGS = [Binding('escape', 'app.pop_screen', 'Back'), Binding('f', 'cycle', 'Filter')]

    def __init__(self, key, kind='all'):
        super().__init__()
        self.key, self.kind = key, kind
        self.items = None

    def compose(self) -> ComposeResult:
        yield Static(id='title', classes='title')
        yield DataTable(id='flips', cursor_type='row')
        yield Static('Enter   Inspect tokens and context',
                     classes='hint')
        yield Footer()

    def on_mount(self):
        self.refresh_data()
        self.query_one('#flips', DataTable).focus()

    def refresh_data(self):
        state = self.app.state
        items = state.flips_for(self.key, self.kind)
        if _same(self.items, items):
            return
        self.items = items
        fill_table(self.query_one('#flips', DataTable), FLIP_COLUMNS, [R.flip_row(f) for f in items])
        everything = state.flips_for(self.key, 'all')
        counts = {k: sum(1 for f in everything if k == 'all' or f['flip'] == k) for k in FILTERS}
        t = Text()
        t.append('FLIPS', style=f'bold {R.BLUE}')
        t.append(f'  {self.key[0]} on {self.key[1]}   ', style='bold')
        for k in FILTERS:
            t.append(f' {FILTER_LABELS[k]} {counts[k]} ',
                     style=f'bold {R.INK} on {R.BLUE}' if k == self.kind else R.MUTED)
            t.append(' ')
        if not items:
            t.append('  no flips with this filter', style=R.MUTED)
        self.query_one('#title', Static).update(t)

    def action_cycle(self):
        self.kind = FILTERS[(FILTERS.index(self.kind) + 1) % len(FILTERS)]
        self.items = None
        self.refresh_data()

    def on_data_table_row_selected(self, event):
        event.stop()
        flip = self.items[int(event.row_key.value)]
        self.app.push_screen(FlipDetailScreen(flip, self.app.state.context_of(flip)))


class DetailScreen(Screen):
    BINDINGS = [Binding('escape', 'app.pop_screen', 'Back')]

    def __init__(self, renderable, hint='esc back'):
        super().__init__()
        self.renderable, self.hint = renderable, hint

    def compose(self) -> ComposeResult:
        with VerticalScroll(id='detail-scroll'):
            yield Static(self.renderable, id='detail', classes='body')
        yield Static(self.hint, classes='hint')
        yield Footer()


class FlipDetailScreen(DetailScreen):
    def __init__(self, flip, context):
        super().__init__(Text(''), 'reference vs quant top-5 at this position · esc back to the flips')
        self.flip, self.context = flip, context

    def on_mount(self):
        threshold = self.app.state.thresholds.get('marginThreshold')
        self.query_one('#detail', Static).update(R.flip_detail(self.flip, self.context, threshold))


# ------------------------------------------------------------- output diff
def _outputs_module():
    """quantcheck.outputs when it exists (older checkouts lack it)."""
    try:
        from .. import outputs
    except ImportError:
        return None
    return outputs


def load_outputs(bdir):
    """Parsed outputs.json of a backend dir, or None (old runs, bad file)."""
    mod = _outputs_module()
    fn = getattr(mod, 'load_outputs', None)
    if fn is None or not bdir:
        return None
    try:
        doc = fn(bdir)
    except Exception:
        return None
    return doc if isinstance(doc, dict) else None


def full_texts(doc, which, *args):
    """(ref, quant) full texts from an outputs document, or None."""
    mod = _outputs_module()
    fn = getattr(mod, 'full_case_texts' if which == 'case' else 'full_prompt_texts', None)
    if doc is None or fn is None:
        return None
    try:
        res = fn(doc, *args)
    except Exception:
        return None
    if isinstance(res, (tuple, list)) and len(res) == 2 and all(isinstance(x, str) for x in res):
        return res[0], res[1]
    return None


def generations_of(state, key):
    """Recorded generation events of a row (empty on old replays)."""
    fn = getattr(state, 'generations_for', None)
    if fn is None:
        return []
    try:
        items = fn(key)
    except (KeyError, TypeError, ValueError, AttributeError):
        return []
    return [g for g in (items or []) if isinstance(g, dict)]


def generation_items(app, key):
    """DiffScreen items for the fidelity prompts of one row, ordered by prompt.
    Full texts come from outputs.json when present; without generation events
    (old replays) the reference continuation from the positions is shown and
    the item says full outputs were not recorded."""
    state = app.state
    quant, backend = key
    gens = generations_of(state, key)
    doc = app.outputs_doc(backend)
    items = []
    if gens:
        for g in gens:
            ref = g['refText'] if isinstance(g.get('refText'), str) else ''
            qt = g['quantText'] if isinstance(g.get('quantText'), str) else ''
            full = full_texts(doc, 'prompt', g.get('prompt'), quant)
            if full is not None:
                ref, qt = full
            prompt = g.get('prompt')
            items.append({
                'kind': 'generation', 'quant': quant, 'backend': backend, 'prompt': prompt,
                'label': g.get('label') or state.labels.get(prompt, f'p{prompt}'),
                'promptText': g['promptText'] if isinstance(g.get('promptText'), str) else '',
                'refText': ref, 'quantText': qt, 'firstDivergence': g.get('firstDivergence'),
                'truncated': bool(g.get('truncated')), 'missing': None,
            })
    else:
        for prompt in state.prompts_of(key):
            ref = ''.join(token_text(p) or '' for p in state.positions_of(key, prompt))
            items.append({
                'kind': 'generation', 'quant': quant, 'backend': backend, 'prompt': prompt,
                'label': state.labels.get(prompt, f'p{prompt}'), 'promptText': '',
                'refText': ref, 'quantText': '', 'firstDivergence': None, 'truncated': False,
                'missing': 'Full outputs were not recorded for this run',
            })
    if not items:
        items.append({
            'kind': 'generation', 'quant': quant, 'backend': backend, 'prompt': None,
            'label': '', 'promptText': '', 'refText': '', 'quantText': '',
            'firstDivergence': None, 'truncated': False,
            'missing': 'Full outputs were not recorded for this run',
        })
    return items


def case_items(app, cases):
    """DiffScreen items for outcome cases: facts from app.case_info, full texts
    from outputs.json when present, else the clipped event texts."""
    items = []
    for case in cases:
        check, reasons, note, recomputed = app.case_info(case)
        doc = app.outputs_doc(case['backend'])
        ref, qt = case.get('refText') or '', case.get('quantText') or ''
        full = full_texts(doc, 'case', case['preset'], case['id'], case['quant'])
        if full is not None:
            ref, qt = full
        if full is not None:
            missing = None
        elif doc is None:
            missing = 'Full outputs were not recorded for this run'
        else:
            missing = 'Full output for this case was not recorded'
        items.append({
            'kind': 'case', 'quant': case['quant'], 'backend': case['backend'], 'case': case,
            'check': check, 'reasons': reasons, 'note': note, 'recomputed': recomputed,
            'promptText': case['promptText'] if isinstance(case.get('promptText'), str) else '',
            'refText': ref, 'quantText': qt, 'firstDivergence': case.get('firstDivergence'),
            'truncated': False, 'missing': missing,
        })
    return items


JUDGE_MODES = ('judged', 'side', 'inline')


def normalise_judgement(j):
    """Reference judgement {texts, classes, flags, summary, truncated} or None.
    Accepts the state/outputs shape (texts + classes) and a stored token list
    ({'tokens': [{'text', 'class', ...}]}) alike."""
    if not isinstance(j, dict):
        return None
    texts, classes, flags = j.get('texts'), j.get('classes'), j.get('flags')
    if not (isinstance(texts, list) and isinstance(classes, list) and len(texts) == len(classes)
            and all(isinstance(x, str) for x in texts)):
        toks = j.get('tokens')
        if not (isinstance(toks, list) and all(isinstance(t, dict) for t in toks)):
            return None
        texts = [str(t.get('text', '')) for t in toks]
        classes = [t.get('class') for t in toks]
        if flags is None:
            flags = [{'index': i, 'refLogprob': t.get('refLogprob'), 'ratio': t.get('ratio'),
                      'alternatives': t.get('alternatives') or []}
                     for i, t in enumerate(toks) if t.get('class') in ('unusual', 'implausible')]
    if not texts:
        return None
    classes = [c if c in R.JUDGE_LABEL else 'ok' for c in classes]
    good = []
    for f in flags or []:
        if not isinstance(f, dict):
            continue
        idx = f.get('index')
        if isinstance(idx, int) and 0 <= idx < len(texts):
            good.append({'index': idx, 'refLogprob': f.get('refLogprob'), 'ratio': f.get('ratio'),
                         'alternatives': [a for a in (f.get('alternatives') or [])
                                          if isinstance(a, dict)]})
    summary = j.get('summary') if isinstance(j.get('summary'), dict) else {}
    return {'texts': texts, 'classes': classes, 'flags': good, 'summary': summary,
            'truncated': bool(j.get('truncated'))}


def judgement_of(app, item):
    """Reference judgement of a DiffScreen item: outputs.json first (full tokens),
    then the run state's judgement events; None when none was recorded."""
    if item is None:
        return None
    quant, backend = item['quant'], item['backend']
    if item['kind'] == 'case':
        kind, ident = 'case', (item['case']['preset'], item['case']['id'])
    else:
        kind, ident = 'prompt', item.get('prompt')
    if ident is None:
        return None
    doc = app.outputs_doc(backend)
    fn = getattr(_outputs_module(), 'judgement', None)
    if doc is not None and fn is not None:
        try:
            j = normalise_judgement(fn(doc, kind, ident, quant))
        except Exception:
            j = None
        if j is not None:
            return j
    lookup = getattr(app.state, 'judgement_for', None)
    if lookup is None:
        return None
    try:
        return normalise_judgement(lookup((quant, backend), kind, ident))
    except Exception:
        return None


def _line_count(renderable):
    if isinstance(renderable, Text):
        return max(1, renderable.plain.count('\n') + 1)
    if isinstance(renderable, Group):
        return sum(_line_count(r) for r in renderable.renderables)
    return 1


class DiffScreen(DetailScreen):
    """Full-screen output viewer. Default: the reference-judged answer (the quant's
    own text coloured by how plausible the reference finds each token, n/N step
    through flagged tokens with a pinned detail line). v cycles reference-judged ->
    side-by-side -> inline (side-by-side <-> inline when no judgement was recorded),
    n/N step through diff changes in the diff layouts, ←/→ step through prompts or
    cases, t expands the prompt, esc goes back."""
    BINDINGS = [
        Binding('escape', 'app.pop_screen', 'Back'),
        Binding('v', 'toggle_layout', 'View'),
        Binding('n', 'next_change', 'Next'),
        Binding('N', 'prev_change', 'Prev'),
        Binding('left', 'step(-1)', 'Prev'),
        Binding('right', 'step(1)', 'Next'),
        Binding('t', 'toggle_prompt', 'Expand prompt'),
    ]
    SIDE_MIN_WIDTH = 110
    PROMPT_LINES = 2
    MODES = JUDGE_MODES

    def __init__(self, items, index=0):
        items = list(items or [])
        index = max(0, min(index, len(items) - 1)) if items else 0
        super().__init__(Text(''), '')
        self.items = items
        self.index = index
        self.layout_mode = None
        self.mode = 'inline'
        self.change_index = 0
        self.flag_index = 0
        self.prompt_expanded = False
        self.judgement = None
        self.judged_view = None
        self.view = None
        self._diff_top = 0

    def compose(self) -> ComposeResult:
        yield Static(id='title', classes='title')
        with VerticalScroll(id='detail-scroll'):
            yield Static(id='detail', classes='body')
        yield Static(id='judge-flag', classes='flagline')
        yield Footer()

    def on_mount(self):
        self.update_view()

    def on_resize(self, event):
        if self.layout_mode is None:
            self.update_view()

    def current(self):
        return self.items[self.index] if self.items else None

    def available_modes(self):
        return [m for m in self.MODES if m != 'judged' or self.judgement is not None]

    def pick_mode(self):
        if self.layout_mode is not None and (self.layout_mode != 'judged'
                                             or self.judgement is not None):
            return self.layout_mode
        if self.judgement is not None:
            return 'judged'
        return 'side' if self.app.size.width >= self.SIDE_MIN_WIDTH else 'inline'

    def _prompt_block(self, text, width):
        wrapped = D.wrap_text(text, width)
        if not self.prompt_expanded and len(wrapped) > self.PROMPT_LINES:
            rest = len(wrapped) - self.PROMPT_LINES
            return [Text('prompt', style=f'bold {R.BLUE}'), *wrapped[:self.PROMPT_LINES],
                    Text(f'… {rest} more line{"s" if rest != 1 else ""} · t to expand', style=R.MUTED)]
        return [Text('prompt', style=f'bold {R.BLUE}'), *wrapped]

    def _judged_parts(self, parts, item, j, width):
        parts.append(R.judge_summary(j['summary'], j['truncated'] or bool(item.get('truncated'))))
        parts.append(R.judge_legend())
        parts.append(Text(''))
        view = D.judged(j['texts'], j['classes'], width=width)
        self.judged_view = view
        flags = j['flags']
        self.flag_index = self.flag_index % len(flags) if flags else 0
        self._diff_top = 1 + sum(_line_count(p) for p in parts)
        parts.append(view.renderable)

    def update_view(self, *, follow=False):
        item = self.current()
        width = max(24, self.app.size.width - 4)
        self.judgement = judgement_of(self.app, item)
        self.mode = self.pick_mode()
        title = Text('OUTPUTS', style=f'bold {R.BLUE}')
        parts = []
        self.view = None
        self.judged_view = None
        self._diff_top = 0
        if item is None:
            parts = [Text('No outputs to compare.', style=R.MUTED)]
        else:
            title.append(f"  {item['quant']} on {item['backend']}", style='bold')
            if item['kind'] == 'case':
                c = item['case']
                title.append(f" · {c['preset']} / {c['id']}", style='bold')
                parts.extend(R.case_facts(c, item.get('check'), item.get('reasons'),
                                          item.get('note'), item.get('recomputed') or ()))
                parts.append(Text(''))
            else:
                if item.get('label'):
                    title.append(f" · prompt {item['label']}", style='bold')
            title.append(f'   {self.index + 1}/{len(self.items)}', style=R.MUTED)
            label = {'judged': 'reference-judged', 'side': 'side-by-side'}.get(self.mode, 'inline')
            title.append(f'   {label}', style=R.MUTED)
            if item.get('promptText'):
                parts.extend(self._prompt_block(item['promptText'], width))
                parts.append(Text(''))
            if item.get('missing'):
                parts.append(Text(item['missing'], style=R.MUTED))
                parts.append(Text(''))
            j = self.judgement
            if j is None:
                parts.append(Text('Reference judgement was not recorded for this run', style=R.MUTED))
                parts.append(Text(''))
            if self.mode == 'judged' and j is not None:
                self._judged_parts(parts, item, j, width)
            else:
                label = f"{item['quant']} on {item['backend']}"
                if self.mode == 'side':
                    view = D.side_by_side(item['refText'], item['quantText'], ref_label='Reference',
                                          quant_label=label, width=width)
                else:
                    view = D.inline(item['refText'], item['quantText'], width=width)
                self.view = view
                self.change_index = self.change_index % view.changes if view.changes else 0
                parts.append(D.summary_line(view, first_token=item.get('firstDivergence'),
                                            truncated=item.get('truncated'),
                                            current=self.change_index if view.changes else None))
                parts.append(Text(''))
                self._diff_top = 1 + sum(_line_count(p) for p in parts)
                parts.append(view.renderable)
        self.query_one('#title', Static).update(title)
        self.query_one('#detail', Static).update(Group(*parts))
        self._update_flag_line()
        # Open on the prompt and summary; only navigation jumps into the text.
        scroll = self.query_one('#detail-scroll')
        self.call_after_refresh(self.scroll_to_target if follow else scroll.scroll_home, animate=False)

    def _update_flag_line(self):
        widget = self.query_one('#judge-flag', Static)
        j = self.judgement
        if self.mode == 'judged' and j is not None and j['flags']:
            widget.display = True
            widget.update(R.judge_flag_line(j['flags'][self.flag_index], self.flag_index,
                                            len(j['flags']), j['texts'], j['classes']))
        else:
            widget.display = False
            widget.update(Text(''))

    def scroll_to_target(self, animate=False):
        if self.mode == 'judged':
            self.scroll_to_flag()
        else:
            self.scroll_to_change()

    def scroll_to_flag(self, animate=False):
        view, j = self.judged_view, self.judgement
        if view is None or j is None or not j['flags']:
            return
        self.flag_index = max(0, min(self.flag_index, len(j['flags']) - 1))
        idx = j['flags'][self.flag_index]['index']
        line = view.token_lines[idx] if 0 <= idx < len(view.token_lines) else 0
        self.query_one('#detail-scroll').scroll_to(y=max(0, self._diff_top + line - 2), animate=False)

    def scroll_to_change(self, animate=False):
        if self.view is None or not self.view.change_lines:
            return
        self.change_index = max(0, min(self.change_index, len(self.view.change_lines) - 1))
        line = self.view.change_lines[self.change_index]
        self.query_one('#detail-scroll').scroll_to(y=max(0, self._diff_top + line - 1), animate=False)

    def action_toggle_layout(self):
        order = self.available_modes()
        cur = self.mode if self.mode in order else order[0]
        self.layout_mode = order[(order.index(cur) + 1) % len(order)]
        self.update_view()

    def _step_flag(self, delta):
        j = self.judgement
        if j is None or not j['flags']:
            return
        self.flag_index = (self.flag_index + delta) % len(j['flags'])
        self.update_view(follow=True)

    def action_next_change(self):
        if self.mode == 'judged':
            self._step_flag(1)
            return
        if self.view is None or not self.view.change_lines:
            return
        self.change_index = (self.change_index + 1) % len(self.view.change_lines)
        self.update_view(follow=True)

    def action_prev_change(self):
        if self.mode == 'judged':
            self._step_flag(-1)
            return
        if self.view is None or not self.view.change_lines:
            return
        self.change_index = (self.change_index - 1) % len(self.view.change_lines)
        self.update_view(follow=True)

    def action_step(self, delta):
        if not self.items:
            return
        self.index = (self.index + delta) % len(self.items)
        self.change_index = 0
        self.flag_index = 0
        self.update_view()

    def action_toggle_prompt(self):
        item = self.current()
        if item is None or not item.get('promptText'):
            return
        self.prompt_expanded = not self.prompt_expanded
        self.update_view()


class OutcomesScreen(Screen):
    BINDINGS = [Binding('escape', 'app.pop_screen', 'Back'), Binding('o', 'cycle', 'Regressions/all')]

    def __init__(self, key, kind='all'):
        super().__init__()
        self.key, self.kind = key, kind
        self.items = None

    def compose(self) -> ComposeResult:
        yield Static(id='title', classes='title')
        yield DataTable(id='cases', cursor_type='row')
        yield Static('Enter   Compare answers', classes='hint')
        yield Footer()

    def on_mount(self):
        self.refresh_data()
        self.query_one('#cases', DataTable).focus()

    def refresh_data(self):
        state = self.app.state
        items = state.cases_for(self.key, self.kind)
        if _same(self.items, items):
            return
        self.items = items
        fill_table(self.query_one('#cases', DataTable), CASE_COLUMNS, [R.case_row(c) for c in items])
        every = state.cases_for(self.key, 'all')
        t = Text()
        t.append('OUTCOMES', style=f'bold {R.BLUE}')
        t.append(f'  {self.key[0]} on {self.key[1]}   ', style='bold')
        t.append('\n')
        for cls in ('regression', 'improvement', 'unchanged_fail', 'unchanged_pass'):
            n = sum(1 for c in every if c['class'] == cls)
            t.append(f'{R.CLASS_LABEL[cls]} {n}', style=R.CLASS_STYLE[cls] if n else R.MUTED)
            t.append('  ')
        t.append(f' showing {self.kind} ', style=f'bold {R.INK} on {R.BLUE}')
        if not every:
            t.append('  no cases yet', style=R.MUTED)
        self.query_one('#title', Static).update(t)

    def action_cycle(self):
        self.kind = CASE_FILTERS[(CASE_FILTERS.index(self.kind) + 1) % len(CASE_FILTERS)]
        self.items = None
        self.refresh_data()

    def on_data_table_row_selected(self, event):
        event.stop()
        index = int(event.row_key.value)
        self.app.push_screen(DiffScreen(case_items(self.app, self.items), index))


class DevicesScreen(Screen):
    BINDINGS = [Binding('escape', 'app.pop_screen', 'Back')]

    def __init__(self):
        super().__init__()
        self.dev = None
        self.quant_rows = []

    def compose(self) -> ComposeResult:
        yield Static(id='title', classes='title')
        yield Static(id='summary', classes='summary')
        yield DataTable(id='devq', cursor_type='row')
        yield Static(id='subtitle', classes='hint')
        yield DataTable(id='devpos', cursor_type='row')
        yield Static('↑ ↓   Select a quant to inspect disagreements', classes='hint')
        yield Footer()

    def on_mount(self):
        self.refresh_data()
        self.query_one('#devq', DataTable).focus()

    def refresh_data(self):
        app = self.app
        dev = app.state.devices(app.noise_floor())
        self.dev = dev
        title = Text('DEVICES', style=f'bold {R.BLUE}')
        if dev is None:
            title.append('  Choose Compare CPU and CUDA in Run to compare devices.',
                         style=R.MUTED)
            self.query_one('#title', Static).update(title)
            return
        title.append(f"    {', '.join(dev['others']).upper()} vs {dev['primary'].upper()}", style='bold')
        self.query_one('#title', Static).update(title)
        self.query_one('#summary', Static).update(R.devices_summary(dev, app.opts.get('noiseNote')))
        table = self.query_one('#devq', DataTable)
        cursor = table.cursor_row
        a, b = dev['primary'], dev['others'][0]
        self.quant_rows = dev['quants']
        fill_table(table, ('Quant', f'KLD {a}', f'KLD {b}', 'ΔKLD', f'Top-1 {a}/{b}', 'Flips n+c',
                           'Same top-1', 'Differ', 'Outcomes'),
                   [R.device_row(d) for d in dev['quants']])
        if self.quant_rows:
            table.move_cursor(row=min(max(cursor, 0), len(self.quant_rows) - 1))
            self.show_positions(table.cursor_row)

    def show_positions(self, index):
        if not (0 <= index < len(self.quant_rows)):
            return
        d = self.quant_rows[index]
        fill_table(self.query_one('#devpos', DataTable),
                   ('Prompt', 'Pos', 'Reference', f"{d['a']} top-1", f"{d['b']} top-1", 'Quant margin',
                    'Noise floor'),
                   [R.disagreement_row(x) for x in d['disagreements']])
        sub = Text(f"{d['quant']}: ", style='bold')
        n = len(d['disagreements'])
        sub.append(f"{n} position{'s' if n != 1 else ''} where {d['a']} and {d['b']} pick a different "
                   f"quant top-1" if n else f"{d['a']} and {d['b']} agree on every comparable position",
                   style=R.MUTED)
        self.query_one('#subtitle', Static).update(sub)

    def on_data_table_row_highlighted(self, event):
        event.stop()
        if event.data_table.id == 'devq' and event.row_key is not None:
            self.show_positions(int(event.row_key.value))

    def on_data_table_row_selected(self, event):
        event.stop()

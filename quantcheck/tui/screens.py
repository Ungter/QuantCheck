"""Drill-down screens of the TUI: flips -> flip detail, outcomes -> case detail,
devices. Each reads the app's RunState; refresh_data() is called by the app
while events keep arriving."""
from rich.cells import cell_len
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Static

from . import render as R
from .state import CASE_FILTERS, FILTER_LABELS, FILTERS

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
    for label, width in zip(columns, widths):
        table.add_column(label, width=width)
    for i, row in enumerate(rows):
        table.add_row(*row, key=str(i))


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
        yield Static('enter top-5 and context · f filter all / confident / near-tie · esc back',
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


class OutcomesScreen(Screen):
    BINDINGS = [Binding('escape', 'app.pop_screen', 'Back'), Binding('o', 'cycle', 'Regressions/all')]

    def __init__(self, key, kind='all'):
        super().__init__()
        self.key, self.kind = key, kind
        self.items = None

    def compose(self) -> ComposeResult:
        yield Static(id='title', classes='title')
        yield DataTable(id='cases', cursor_type='row')
        yield Static('enter reference vs quant text · o regressions / all · esc back', classes='hint')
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
        case = self.items[int(event.row_key.value)]
        check, reasons, note, recomputed = self.app.case_info(case)
        self.app.push_screen(DetailScreen(R.case_detail(case, check, reasons, note, recomputed),
                                          'first divergence highlighted · esc back to the outcomes'))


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
        yield Static('↑↓ quant: its positions below · esc back', classes='hint')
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
            title.append('  single-backend run: start with --backends cuda,cpu to compare devices',
                         style=R.MUTED)
            self.query_one('#title', Static).update(title)
            return
        title.append(f"  {', '.join(dev['others'])} vs {dev['primary']}: per-position agreement on the "
                     f"same reference context", style='bold')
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

"""Size and speed tradeoffs: a terminal scatter plot, a recommendation under a
memory budget and a per-quant table (Rich only helpers, then the Textual screen).

The pure helpers take plain dicts so they can be tested without a state:
  performance_for / reference_performance on the state are optional (getattr
  fallbacks), so old replays without performance events still show sizes.
"""
import math

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Input, Static

from ..summary import recommend_detail
from . import render as R

PASS_STYLE = R.GREEN
FAIL_STYLE = R.RED
PENDING_STYLE = R.MUTED
MARK = '●'
TABLE_COLUMNS = ('Quant', 'Device', 'Size', 'Tokens/s', 'Speedup', 'Peak memory',
                 'KLD', 'KLD 95% CI', 'Confidence', 'Implausible', 'Regressions', 'Gate')
GB = 1e9


# ------------------------------------------------------------------ numbers
def _fmt_gb(n):
    return '—' if n is None else f'{n / GB:.2f} GB'


def _fmt_rate(x):
    return '—' if x is None else f'{x:,.1f}'


def _fmt_x(x):
    return '—' if x is None else f'{x:.2f}x'


def _nice_ticks(lo, hi, count=4):
    """Linear tick values between lo and hi on 1/2/5 steps."""
    if not math.isfinite(lo) or not math.isfinite(hi):
        return []
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / max(count, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m for m in (1, 2, 5, 10) if m * mag >= raw * (1 - 1e-9)) * mag
    v = math.ceil(lo / step - 1e-9) * step
    ticks = []
    while v <= hi + step * 1e-9 and len(ticks) < 12:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _log_ticks(lo, hi):
    """Powers of ten (or 1/2/5 steps inside one decade) between lo and hi."""
    if not (lo > 0 and hi > lo):
        return []
    d0, d1 = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    if d1 - d0 <= 1:
        ticks = []
        for d in range(d0 - 1, d1 + 1):
            for m in (1, 2, 5):
                v = m * 10.0 ** d
                if lo <= v <= hi:
                    ticks.append(v)
        return ticks
    step = max(1, (d1 - d0) // 4)
    return [10.0 ** d for d in range(d0, d1 + 1, step) if lo <= 10.0 ** d <= hi]


def _span(values, log):
    lo, hi = min(values), max(values)
    if log:
        lo, hi = math.log10(lo), math.log10(hi)
    if hi <= lo:
        pad = 0.5 if not log else 0.25
    else:
        pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def _status_style(status):
    if status is True:
        return PASS_STYLE
    if status is False:
        return FAIL_STYLE
    return PENDING_STYLE


# ------------------------------------------------------------------ scatter
def scatter(points, *, width, height, x_label, y_label, log_y=False,
            x_fmt=None, y_fmt=None):
    """Terminal scatter plot as a Rich Text: axes with ticks, one coloured marker
    per point (PASS green, FAIL red, pending grey) and its label next to it when
    there is room (otherwise listed below). Points with x or y None are skipped."""
    width = max(int(width), 28)
    height = max(int(height), 8)
    x_fmt = x_fmt or (lambda v: f'{v:g}')
    y_fmt = y_fmt or (lambda v: f'{v:g}')
    pts = []
    for p in points or ():
        x, y = p.get('x'), p.get('y')
        if x is None or y is None or not math.isfinite(x) or not math.isfinite(y):
            continue
        if log_y and y <= 0:
            continue
        pts.append(p)
    gutter = max(len(y_fmt(math.log10(max(abs(p['y']), 1e-30)) if log_y else p['y']))
                 for p in pts) if pts else 4
    gutter = max(gutter, len(y_fmt(1.0)), 4) + 1
    w = max(width - gutter - 1, 8)
    h = max(height - 4, 4)
    grid = [[' '] * (gutter + 1 + w) for _ in range(h)]
    if not pts:
        out = Text()
        out.append(f'{y_label}\n', style=R.MUTED)
        out.append('no data points\n', style=R.MUTED)
        out.append(x_label, style=R.MUTED)
        return out
    xlo, xhi = _span([p['x'] for p in pts], False)
    ylo, yhi = _span([p['y'] for p in pts], log_y)

    def col_of(x):
        return gutter + 1 + int(round((x - xlo) / (xhi - xlo) * (w - 1)))

    def row_of(y):
        v = math.log10(y) if log_y else y
        return (h - 1) - int(round((v - ylo) / (yhi - ylo) * (h - 1)))

    styles = [[None] * len(grid[0]) for _ in range(h)]
    for p in pts:
        c, r = col_of(p['x']), row_of(p['y'])
        if not (gutter + 1 <= c < len(grid[0])):
            continue
        grid[r][c] = MARK
        styles[r][c] = _status_style(p.get('status'))
    labels = []
    unplaced = []
    for p in pts:
        label = str(p.get('label') or '')
        if not label:
            continue
        c, r = col_of(p['x']), row_of(p['y'])
        placed = False
        for rr, cc in ((r, c + 2), (r, c - 1 - len(label)), (r - 1, c + 2), (r + 1, c + 2),
                       (r - 1, c - 1 - len(label)), (r + 1, c - 1 - len(label))):
            if 0 <= rr < h and gutter + 1 <= cc and cc + len(label) <= len(grid[0]):
                if all(grid[rr][k] == ' ' for k in range(cc, cc + len(label))):
                    for k, ch in enumerate(label):
                        grid[rr][cc + k] = ch
                        styles[rr][cc + k] = _status_style(p.get('status'))
                    placed = True
                    break
        if not placed:
            unplaced.append(p)
    lines = [Text(y_label, style=R.MUTED)]
    # y ticks: label in the gutter, tick mark on the axis column
    yt = _log_ticks(10 ** ylo, 10 ** yhi) if log_y else _nice_ticks(ylo, yhi)
    ytick_rows = {}
    for t in yt:
        v = math.log10(t) if log_y else t
        r = (h - 1) - int(round((v - ylo) / (yhi - ylo) * (h - 1)))
        if 0 <= r < h:
            ytick_rows[r] = t
    for r in range(h):
        line = Text()
        if r in ytick_rows:
            lab = y_fmt(ytick_rows[r])
            line.append(lab.rjust(gutter - 1) + '┤', style=R.MUTED)
        else:
            line.append(' ' * (gutter - 1) + '│', style=R.MUTED)
        for c in range(gutter + 1, len(grid[r])):
            ch, st = grid[r][c], styles[r][c]
            line.append(ch, style=st)
        lines.append(line)
    # x axis and ticks
    axis = Text(' ' * (gutter - 1) + '└' + '─' * w, style=R.MUTED)
    lines.append(axis)
    xt = _nice_ticks(xlo, xhi)
    xtick_line = [' '] * len(grid[0])
    for t in xt:
        c = col_of(t)
        if gutter + 1 <= c < len(grid[0]):
            lab = x_fmt(t)
            start = min(max(c - len(lab) // 2, gutter + 1), len(grid[0]) - len(lab))
            if all(xtick_line[k] == ' ' for k in range(start, start + len(lab))):
                for k, ch in enumerate(lab):
                    xtick_line[start + k] = ch
    lines.append(Text(''.join(xtick_line), style=R.MUTED))
    lines.append(Text(x_label, style=R.MUTED))
    if unplaced:
        legend = Text('  ')
        for i, p in enumerate(unplaced):
            if i:
                legend.append('   ')
            legend.append(MARK + ' ' + str(p.get('label') or ''), style=_status_style(p.get('status')))
        lines.append(legend)
    return Text('\n').join(lines)


# -------------------------------------------------------------------- state
def _call(state, name, *args):
    """Optional state method call: None when missing or on a bad key."""
    fn = getattr(state, name, None)
    if fn is None:
        return None
    try:
        value = fn(*args)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return value if isinstance(value, dict) else None


def performance_of(state, key):
    return _call(state, 'performance_for', key) or {}


def reference_of(state, backend):
    return _call(state, 'reference_performance', backend) or {}


def has_performance(state):
    order = getattr(state, 'order', None) or list((getattr(state, 'rows', None) or {}).keys())
    return any(performance_of(state, key) for key in order)


def _size_of(state, key, perf):
    size = perf.get('sizeBytes')
    if size is None:
        fn = getattr(state, 'model_bytes', None)
        try:
            size = fn(key[0]) if fn is not None else None
        except (KeyError, TypeError, ValueError, AttributeError):
            size = None
    return size


def row_info(state, key):
    """Everything the table, plot and recommendation need about one row."""
    quant, backend = key
    row = (getattr(state, 'rows', None) or {}).get(key)
    perf = performance_of(state, key)
    ref = reference_of(state, backend)
    tps = perf.get('tokensPerSecond')
    ref_tps = ref.get('tokensPerSecond')
    speedup = tps / ref_tps if tps is not None and ref_tps else None
    judge = _call(state, 'judgement_summary', key) or {}
    uncertainty = _call(state, 'uncertainty_for', key) or {}
    confidence = None
    conf_fn = getattr(state, 'confidence_for', None)
    if conf_fn is not None:
        try:
            confidence = conf_fn(key)
        except (KeyError, TypeError, ValueError, AttributeError):
            confidence = None
    passed = getattr(row, 'passed', None) if row is not None else None
    kld = getattr(row, 'mean_kld', None) if row is not None else None
    regs = getattr(row, 'regressions', None) if row is not None else None
    return {
        'key': key, 'quant': quant, 'backend': backend,
        'sizeBytes': _size_of(state, key, perf),
        'tokensPerSecond': tps, 'speedup': speedup,
        'peakMemoryBytes': perf.get('peakMemoryBytes'),
        'memoryKind': perf.get('memoryKind'),
        'meanKld': kld, 'kldCi': uncertainty.get('kldCi'), 'confidence': confidence,
        'implausibleRate': judge.get('implausibleRate'),
        'regressions': sum(regs.values()) if isinstance(regs, dict) else 0,
        'passed': passed, 'hasPerformance': bool(perf),
    }


def table_rows(state):
    order = getattr(state, 'order', None)
    if not order:
        order = list((getattr(state, 'rows', None) or {}).keys())
    return [row_info(state, key) for key in order]


def _gate(passed):
    if passed is True:
        return Text('PASS', style=f'bold {PASS_STYLE}')
    if passed is False:
        return Text('FAIL', style=f'bold {FAIL_STYLE}')
    return Text('pending', style=PENDING_STYLE)


def row_cells(r):
    """Table cells of one row_info dict, in TABLE_COLUMNS order."""
    kind = r.get('memoryKind')
    peak = r.get('peakMemoryBytes')
    if peak is None:
        mem = Text('—', style=PENDING_STYLE)
    else:
        label = f'{R.fmt_bytes(peak)} {kind}' if kind else R.fmt_bytes(peak)
        mem = Text(label)
    kld = r.get('meanKld')
    kld_cell = Text(R.fmt_kld(kld), style=FAIL_STYLE if kld is None else None)
    ci = r.get('kldCi')
    if isinstance(ci, dict) and ci.get('low') is not None and ci.get('high') is not None:
        ci_cell = Text(f"[{R.fmt_kld(ci['low'])}\u2013{R.fmt_kld(ci['high'])}]", style=R.MUTED)
    else:
        ci_cell = Text('\u2014', style=PENDING_STYLE)
    label = r.get('confidence')
    conf_style = {'clear pass': PASS_STYLE, 'borderline': R.AMBER, 'clear fail': FAIL_STYLE}.get(label)
    conf_cell = Text(label if label else '\u2014', style=conf_style or PENDING_STYLE)
    rate = r.get('implausibleRate')
    rate_cell = Text(R.fmt_pct(rate) if rate is not None else '—')
    regs = r.get('regressions') or 0
    reg_cell = Text(str(regs), style=FAIL_STYLE if regs else None)
    return (
        Text(str(r['quant'])), Text(str(r['backend'])), Text(_fmt_gb(r.get('sizeBytes'))),
        Text(_fmt_rate(r.get('tokensPerSecond'))), Text(_fmt_x(r.get('speedup'))),
        mem, kld_cell, ci_cell, conf_cell, rate_cell, reg_cell, _gate(r.get('passed')),
    )


# ------------------------------------------------------------ recommendation
def recommend(rows, budget_bytes):
    """The same pure recommendation as `quantcheck summary` (summary.recommend):
    a quant must pass on every backend; a budget filters by peak memory, else
    file size; quality is the lowest KLD. Returns (key, reason)."""
    rec, _, note = recommend_detail(rows, budget_bytes)
    if rec is None:
        return None, note
    return (rec['quant'], rec['backend']), f"{rec['quant']} on {rec['backend']}: {rec['reason']}"


# ---------------------------------------------------------------- plot data
def scatter_points(state, y_mode='kld', rows=None):
    """Plot points: x = size in GB, y = mean KLD or implausible rate."""
    pts = []
    for r in (table_rows(state) if rows is None else rows):
        size = r.get('sizeBytes')
        y = r.get('meanKld') if y_mode == 'kld' else r.get('implausibleRate')
        status = r.get('passed')
        pts.append({'label': r['quant'] + ('' if len(getattr(state, 'backends', ()) or ()) < 2
                                           else f' {r["backend"]}'),
                    'key': r['key'], 'x': size / GB if size is not None else None,
                    'y': y, 'status': status})
    return pts


def has_judgements(state, rows=None):
    return any(r.get('implausibleRate') is not None
               for r in (table_rows(state) if rows is None else rows))


# --------------------------------------------------------------------- screen
class TradeoffsScreen(Screen):
    """Size & speed: scatter of size against KLD (or implausible rate), a table
    per quant and device, and a recommendation under a memory budget."""

    DEFAULT_CSS = """
    TradeoffsScreen #plot { height: auto; padding: 1 2 0 2; }
    TradeoffsScreen #budget { margin: 1 2 0 2; width: 48; }
    TradeoffsScreen #recommend { height: auto; padding: 0 2; }
    TradeoffsScreen #tradeoffs { height: 1fr; }
    TradeoffsScreen #note { height: auto; padding: 0 2 1 2; color: $text-muted; }
    """
    BINDINGS = [
        Binding('escape', 'app.pop_screen', 'Back'),
        Binding('m', 'toggle_metric', 'KLD / implausible'),
    ]

    def __init__(self, budget_gb=None):
        super().__init__()
        self.metric = 'kld'
        self._budget_gb = '' if budget_gb is None else str(budget_gb)
        self._rows = None
        self._rows_stamp = None

    def compose(self) -> ComposeResult:
        yield Static(id='title', classes='title')
        with VerticalScroll(id='tradeoffs-scroll'):
            yield Static(id='plot')
            yield Input(id='budget', placeholder='Memory budget in GB (optional)',
                        value=self._budget_gb)
            yield Static(id='recommend')
            yield DataTable(id='tradeoffs', cursor_type='row', zebra_stripes=True)
        yield Static(id='note', classes='hint')
        yield Footer()

    def on_mount(self):
        self.refresh_data()
        self.query_one('#tradeoffs', DataTable).focus()

    def on_input_changed(self, event):
        if event.input.id == 'budget':
            self._budget_gb = event.value
            self._refresh_recommendation()

    def action_toggle_metric(self):
        if self.metric == 'kld' and not has_judgements(self.app.state):
            self.notify('No judgement data recorded for this run', severity='warning')
            return
        self.metric = 'implausible' if self.metric == 'kld' else 'kld'
        self.refresh_data()

    def budget_bytes(self):
        text = (self._budget_gb or '').strip().lower().replace('gb', '').strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
        return value * GB if value >= 0 and math.isfinite(value) else None

    def _state_stamp(self, state):
        """Changes when any input of the table rows can change."""
        rows = getattr(state, 'rows', None) or {}
        return (getattr(state, 'structure', None), len(getattr(state, 'events', ()) or ()),
                getattr(state, 'finished', None),
                tuple((k, getattr(r, 'passed', None)) for k, r in rows.items()),
                repr(getattr(state, 'thresholds', None)),
                repr(getattr(state, 'noise_floor', None)))

    def table_rows(self):
        """The table rows, recomputed only when the state changed (a budget
        keystroke reuses them, so no bootstrap runs again)."""
        state = self.app.state
        stamp = self._state_stamp(state)
        if self._rows is None or stamp != self._rows_stamp:
            self._rows = table_rows(state)
            self._rows_stamp = stamp
        return self._rows

    def _refresh_recommendation(self, rows=None):
        if rows is None:
            rows = self.table_rows()
        text = self._budget_gb.strip() if isinstance(self._budget_gb, str) else ''
        box = self.query_one('#recommend', Static)
        if text and self.budget_bytes() is None:
            box.update(Text('Recommendation: enter a memory budget in GB, e.g. 8', style=R.AMBER))
            return
        rec, _, note = recommend_detail(rows, self.budget_bytes())
        if rec is None:
            box.update(Text(f'Recommendation: {note}', style=PENDING_STYLE))
            return
        first = Text()
        first.append('Recommendation: ', style='bold')
        first.append(f"{rec['quant']} on {rec['backend']}: ", style=PASS_STYLE)
        first.append(rec['reason'], style=PENDING_STYLE)
        best = rec.get('bestQuality')
        if best and best['quant'] != rec['quant']:
            second = Text('\nBest quality: ', style='bold')
            second.append(f"{best['quant']} on {best['backend']}: ", style=PASS_STYLE)
            second.append(best['reason'], style=PENDING_STYLE)
            box.update(Text('\n').join([first, second]))
        else:
            box.update(first)

    def refresh_data(self):
        from .screens import fill_table
        state = self.app.state
        rows = self.table_rows()
        perf = any(r.get('hasPerformance') for r in rows)
        implausible = self.metric == 'implausible'
        y_label = 'implausible rate' if implausible else 'mean KLD (log)'
        y_fmt = (lambda v: f'{v * 100:.1f}%') if implausible else R.fmt_kld
        title = Text('Size & speed  ', style='bold')
        title.append('x: size (GB)   y: ' + y_label, style=R.MUTED)
        self.query_one('#title', Static).update(title)
        size = self.app.size
        plot = scatter(scatter_points(state, self.metric, rows=rows), width=max(size.width - 4, 28),
                       height=14, x_label='size (GB)', y_label=y_label,
                       log_y=not implausible, x_fmt=lambda v: f'{v:.2f}', y_fmt=y_fmt)
        self.query_one('#plot', Static).update(plot)
        fill_table(self.query_one('#tradeoffs', DataTable), TABLE_COLUMNS,
                   [row_cells(r) for r in rows])
        self._refresh_recommendation(rows)
        if perf:
            note = ('m  toggle KLD / implausible rate' if has_judgements(state, rows)
                    else 'Press m to switch the y axis when judgements are recorded')
            self.query_one('#note', Static).update(Text(note, style=R.MUTED))
        else:
            self.query_one('#note', Static).update(Text(
                'No performance data recorded for this run — showing sizes only', style=R.MUTED))



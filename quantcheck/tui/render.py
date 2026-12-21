"""Rich renderables of the TUI: colour language, bars, badges, grid cells, token
strip and drill-down panels (Rich only, no Textual).

Colour language: green = agree / pass, amber = near-tie, red = confident flip /
regression / fail, blue = running, grey = pending or not gated.
"""
import json
import math

from rich.console import Group
from rich.table import Table
from rich import box
from rich.text import Text

from .. import metrics
from .state import FILTER_LABELS, token_text

GREEN = '#3fb950'
AMBER = '#d29922'
RED = '#f85149'
BLUE = '#58a6ff'
MUTED = '#8b949e'
TRACK = '#30363d'
INK = '#0d1117'

AGREE_STYLE = '#c6d1df'
NEAR_STYLE = f'bold {INK} on {AMBER}'
CONFIDENT_STYLE = 'bold #ffffff on #da3633'
FLIP_STYLE = {None: AGREE_STYLE, 'near_tie': NEAR_STYLE, 'confident': CONFIDENT_STYLE}
FLIP_COLOR = {'near_tie': AMBER, 'confident': RED}
# reference judgement of the quant's own answer: calm text, amber warning, red error
JUDGE_STYLE = {'ok': None, 'unusual': f'{AMBER} underline on #3a2f14',
               'implausible': CONFIDENT_STYLE}
JUDGE_COLOR = {'ok': GREEN, 'unusual': AMBER, 'implausible': RED}
JUDGE_LABEL = {'ok': 'ok', 'unusual': 'unusual', 'implausible': 'implausible'}
CLASS_STYLE = {'regression': f'bold {RED}', 'improvement': GREEN, 'unchanged_fail': MUTED,
               'unchanged_pass': MUTED}
CLASS_LABEL = {'regression': 'regression', 'improvement': 'improvement',
               'unchanged_fail': 'both fail', 'unchanged_pass': 'both pass'}
BLOCKS = ' ▏▎▍▌▋▊▉'
KLD_WIDTH = 10
PROGRESS_WIDTH = 8
METRIC_LABEL = {'kld': 'KLD', 'kld_above_floor': 'KLD above floor',
                'confident_flip_rate': 'confident flip rate',
                'confident_flip_rate_above_floor': 'confident flip rate above floor',
                'outcome_regressions': 'regressions', 'chat_template_mismatch': 'chat template',
                'implausible_rate': 'implausible tokens'}


# ------------------------------------------------------------------ numbers
def fmt_kld(x):
    if x is None:
        return 'inf'
    if x == 0:
        return '0'
    return f'{x:.2e}' if x < 1e-3 else f'{x:.4f}'


def fmt_pct(rate, digits=1):
    return '—' if rate is None else f'{rate * 100:.{digits}f}%'


def fmt_bytes(n):
    if n is None:
        return '?'
    for unit, size in (('GB', 1e9), ('MB', 1e6), ('KB', 1e3)):
        if n >= size:
            return f'{n / size:.2f} {unit}'
    return f'{n} B'


def fmt_num(x, digits=4):
    if x is None:
        return '—'
    if isinstance(x, float):
        return f'{x:.{digits}g}'
    return str(x)


def visible(text):
    """Token text with whitespace made visible on one line."""
    if text is None:
        return None
    return (text.replace('\r', '').replace('\n', '⏎').replace('\t', '⇥'))


# --------------------------------------------------------------------- bars
def bar(frac, width, color):
    """Horizontal bar of `width` cells, `frac` of it filled (eighth-cell steps)."""
    frac = min(max(float(frac), 0.0), 1.0)
    eighths = int(round(frac * width * 8))
    t = Text()
    for i in range(width):
        n = min(max(eighths - i * 8, 0), 8)
        if n == 8:
            t.append('█', style=color)
        elif n:
            t.append(BLOCKS[n], style=f'{color} on {TRACK}')
        else:
            t.append(' ', style=f'on {TRACK}')
    return t


def kld_scale(max_kld):
    """Log-scale range of the KLD bar: three decades below max_kld, one above."""
    if max_kld:
        return max_kld / 1000.0, max_kld * 10.0
    return 1e-5, 1.0


def kld_frac(kld, lo, hi):
    if kld is None:
        return 1.0
    if kld <= lo:
        return 0.0
    return min(1.0, (math.log10(kld) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)))


def kld_cell(kld, max_kld, *, pending=False, width=KLD_WIDTH):
    """Log-scale KLD bar with a tick at max_kld, then the value."""
    lo, hi = kld_scale(max_kld)
    if pending:
        t = bar(0, width, MUTED)
    else:
        over = kld is None or (max_kld is not None and kld > max_kld)
        t = bar(kld_frac(kld, lo, hi), width, RED if over else GREEN)
    if max_kld:
        tick = min(width - 1, int(kld_frac(max_kld, lo, hi) * width))
        if t.plain[tick] == ' ':
            t = t[:tick] + Text('│', style=f'{MUTED} on {TRACK}') + t[tick + 1:]
    if pending:
        t.append(' —       ', style=MUTED)
    else:
        over = kld is None or (max_kld is not None and kld > max_kld)
        t.append(f' {fmt_kld(kld):<8}', style=RED if over else None)
    return t


def progress_cell(done, total, stage, width=PROGRESS_WIDTH):
    if not total:
        return Text('queued', style=MUTED)
    frac = done / total
    finished = stage == 'done' or done >= total
    t = bar(frac, width, GREEN if finished else BLUE)
    t.append(f' {frac * 100:3.0f}%', style=None if not finished else MUTED)
    return t


# ------------------------------------------------------------------- badges
def badge(kind):
    styles = {'pass': (' PASS ', f'bold {INK} on {GREEN}'),
              'fail': (' FAIL ', 'bold #ffffff on #da3633'),
              'running': (' ···· ', BLUE),
              'queued': ('  ··  ', MUTED),
              'nogate': (' ──── ', MUTED),
              'error': (' ERR  ', 'bold #ffffff on #da3633'),
              'scored': (' ···· ', MUTED)}
    label, style = styles[kind]
    return Text(label, style=style)


def row_badge(row, state):
    if state.error is not None and row.passed is None:
        return badge('error')
    if row.passed is True:
        return Text('PASS', style=f'bold {GREEN}')
    if row.passed is False:
        return Text('FAIL', style=f'bold {RED}')
    if state.verdict is not None:
        return badge('nogate')
    return badge('queued' if row.stage == 'queued' else 'running')


def count_cell(n, color):
    return Text(str(n), style=f'bold {color}' if n else MUTED)


def regress_cell(row, preset, limit):
    if preset not in row.preset_cases:
        return Text('-', style=MUTED)
    n = row.regressions.get(preset, 0)
    if limit is not None and n > limit:
        style = f'bold {RED}'
    elif n:
        style = AMBER
    else:
        style = MUTED
    return Text(str(n), style=style)


# --------------------------------------------------------------------- grid
def grid_columns(state, wide=False):
    """[(key, label)] of the live grid. Narrow (< 130 columns) puts the per-preset
    regressions into one column (presets separated by ·), wide gives each its own."""
    cols = [('quant', 'Quant'), ('dev', 'Device')]
    if not state.finished:
        cols.append(('progress', 'Progress' if wide else 'Done'))
    cols += [('top1', 'Top-1'), ('kld', 'KLD (log)' if wide else 'KLD'),
             ('near', 'Near tie' if wide else 'Near'), ('conf', 'Confident' if wide else 'Conf')]
    if getattr(state, 'has_judgements', False):
        cols.append(('judge', 'Implausible' if wide else 'Impl.'))
    if wide:
        cols += [(f'p:{p}', short_preset(p, 14)) for p in state.presets]
    elif state.presets:
        cols.append(('regr', 'Regr.'))
    cols.append(('gate', 'Gate'))
    return cols


def implausible_limit(state):
    thr = state.thresholds or {}
    return thr.get('maxImplausibleRate', thr.get('max_implausible_rate'))


def judge_cell(row, state):
    """Grid cell: percent of the quant's own answer tokens the reference finds
    implausible (amber when any, red above the configured limit)."""
    fn = getattr(state, 'judgement_summary', None)
    summary = None
    if fn is not None:
        try:
            summary = fn((row.quant, row.backend))
        except Exception:
            summary = None
    rate = summary.get('implausibleRate') if isinstance(summary, dict) else None
    if not isinstance(rate, (int, float)) or isinstance(rate, bool):
        return Text('—', style=MUTED)
    limit = implausible_limit(state)
    if limit is not None and rate > limit:
        style = f'bold {RED}'
    elif rate > 0:
        style = AMBER
    else:
        style = MUTED
    return Text(f'{rate * 100:5.1f}%', style=style)


def short_preset(name, limit=10):
    return name if len(name) <= limit else name[:limit - 1] + '…'


def row_cells(row, state, wide=False):
    """{column key: renderable} of one grid row."""
    max_kld = state.thresholds.get('maxKld')
    done, total = row.progress
    pending = row.scored == 0
    agreement = row.agreement
    max_rate = state.thresholds.get('maxConfidentFlipRate')
    conf = row.confident_flips
    conf_color = RED if (max_rate is not None and row.confident_rate is not None
                         and row.confident_rate > max_rate) else AMBER
    cells = {
        'quant': Text(row.quant, style='bold'),
        'dev': Text(row.backend, style=BLUE if row.backend == 'cuda' else MUTED),
        'progress': progress_cell(done, total, row.stage, width=10 if wide else 6),
        'top1': Text('—' if agreement is None else f'{agreement * 100:5.1f}%',
                     style=MUTED if agreement is None else None),
        'kld': kld_cell(row.mean_kld, max_kld, pending=pending, width=12 if wide else 8),
        'near': count_cell(row.near_tie, AMBER),
        'conf': Text(str(conf), style=f'bold {conf_color}' if conf else MUTED),
        'gate': row_badge(row, state),
    }
    if getattr(state, 'has_judgements', False):
        cells['judge'] = judge_cell(row, state)
    if not wide:
        cells['progress'] = Text(f'{done / total:.0%}' if total else '—', style=MUTED)
        cells['kld'] = Text('—' if pending else fmt_kld(row.mean_kld))
    regs = [regress_cell(row, p, state.preset_limit(p)) for p in state.presets]
    if wide:
        for p, cell in zip(state.presets, regs):
            cells[f'p:{p}'] = cell
    else:
        joined = Text()
        for i, cell in enumerate(regs):
            if i:
                joined.append('·', style=MUTED)
            joined.append_text(cell)
        cells['regr'] = joined
    return cells


def failure_text(f):
    name = METRIC_LABEL.get(f.get('metric'), f.get('metric'))
    preset = f' [{f["preset"]}]' if f.get('preset') else ''
    value, thr = f.get('value'), f.get('threshold')
    if f.get('metric', '').startswith(('confident_flip_rate', 'implausible_rate')):
        value, thr = fmt_pct(value, 2), fmt_pct(thr, 2)
    elif f.get('metric', '').startswith('kld'):
        value, thr = fmt_kld(value), fmt_num(thr)
    op = '!=' if f.get('metric') == 'chat_template_mismatch' else '>'
    return f'{name}{preset} {value} {op} {thr}'


# ------------------------------------------------------------- header etc.
def header(state, mode, *, details=False):
    start = state.start
    t = Text()
    t.append(' QUANT CHECK ', style=f'bold {INK} on {BLUE}')
    t.append('  ')
    if start is None:
        t.append('waiting for the run to start…', style=MUTED)
        return t
    prov = state.provenance
    t.append(state.model_name(), style='bold')
    ref_bytes = state.model_bytes(start['reference'])
    if details:
        t.append(f"  reference {start['reference']} ({fmt_bytes(ref_bytes)})", style=MUTED)
    n = len(start['quants'])
    t.append(f"   {n} quant{'s' if n != 1 else ''}", style=MUTED)
    t.append('   ')
    t.append(mode, style=f'bold {AMBER}' if mode.startswith('REPLAY') else f'bold {GREEN}')
    t.append('\n')
    gpu = prov.get('gpu') or {}
    devs = []
    for b in start['backends']:
        if b == 'cuda':
            name = gpu.get('name') or 'GPU unknown'
            devs.append(f"CUDA {name}" + (f" (driver {gpu['driver']})" if details and gpu.get('driver') else ''))
        else:
            devs.append(f"CPU {prov.get('threads', '?')} threads")
    t.append(' · '.join(devs))
    commit = prov.get('llamaCommit')
    if prov.get('runtimes'):
        t.append('   ' + ' / '.join(prov['runtimes']), style=MUTED)
    else:
        t.append('   llama.cpp ', style=MUTED)
        t.append(commit[:8] if commit else 'unknown')
    if details:
        t.append('\n\nThresholds   ', style=MUTED)
        t.append_text(thresholds_text(state))
    elif state.thresholds.get('maxKld') is not None:
        t.append(f"   KLD ≤ {fmt_num(state.thresholds['maxKld'])}", style=MUTED)
    return t


def thresholds_text(state):
    thr = state.thresholds
    parts = []
    if thr.get('maxKld') is not None:
        parts.append(f"KLD ≤ {fmt_num(thr['maxKld'])} (│)")
    if thr.get('maxConfidentFlipRate') is not None:
        parts.append(f"confident flips ≤ {fmt_pct(thr['maxConfidentFlipRate'], 2)}")
    reg = thr.get('maxOutcomeRegressions') or {}
    presets = reg.get('presets') or {}
    if reg.get('default') is not None or presets:
        # only the run's presets whose limit differs from the default
        extra = ', '.join(f'{k} ≤ {v}' for k, v in presets.items()
                          if (not state.presets or k in state.presets) and v != reg.get('default'))
        base = f"regressions ≤ {reg['default']}" if reg.get('default') is not None else 'regressions'
        parts.append(base + (f' ({extra})' if extra else ''))
    if implausible_limit(state) is not None:
        parts.append(f"implausible tokens ≤ {fmt_pct(implausible_limit(state), 2)}")
    if thr.get('requireTemplateMatch'):
        parts.append('template match')
    if not parts:
        return Text('none configured', style=MUTED)
    margin = thr.get('marginThreshold')
    t = Text(' · '.join(parts))
    if margin is not None:
        t.append(f'   confident > {margin:.3g} nats', style=MUTED)
    return t


def activity(state, mode_note, finished):
    t = Text()
    if state.error is not None:
        what = 'cancelled' if state.error['cancelled'] else 'failed'
        t.append(f'■ run {what}: ', style=f'bold {RED}')
        t.append(state.error['message'])
        return t
    if finished and state.verdict is not None:
        t.append('■ finished', style=f'bold {GREEN}')
        t.append(f"  {state.t:.1f} s · {len(state.events):,} events", style=MUTED)
        if mode_note:
            t.append(f'  ·  {mode_note}', style=MUTED)
        return t
    ev = state.stage
    t.append('▶ ', style=f'bold {BLUE}')
    if ev is None:
        t.append('starting…', style=MUTED)
    else:
        verb = {'refpack': 'reference pack', 'score': 'scoring', 'generation': 'generating outputs',
                'outcomes': 'generating', 'judge': 'judging'}.get(ev['stage'], ev['stage'])
        t.append(verb, style='bold')
        who = ev['quant'] or ''
        if ev['preset']:
            who += f" · {ev['preset']}"
        t.append(f" {who} on {ev['backend']}")
        if ev['total']:
            done = ev['done'] or 0
            row = state.rows.get((ev['quant'], ev['backend']))
            if ev['stage'] == 'score' and row is not None and ev['status'] != 'done':
                done = row.positions                    # positions stream between stage events
            t.append(f"  {done}/{ev['total']}", style=MUTED)
            unit = {'score': 'positions', 'refpack': 'prompt passes', 'generation': 'prompts',
                    'outcomes': 'cases', 'judge': 'answers'}.get(ev['stage'], '')
            t.append(f' {unit}', style=MUTED)
    t.append(f'   t {state.t:.1f} s', style=MUTED)
    if mode_note:
        t.append(f'  ·  {mode_note}', style=MUTED)
    return t


def verdict_bar(state, finished, failure=None, *, compact=False):
    t = Text()
    v = state.verdict
    if state.error is not None or (finished and v is None):
        t.append_text(badge('error'))
        msg = state.error['message'] if state.error is not None else (failure or 'run ended without a verdict')
        t.append(f'  {msg}', style=RED)
        t.append('   exit 2', style='bold')
        return t
    if v is None:
        t.append(' RUNNING ', style=f'bold {INK} on {BLUE}')
        t.append('  Waiting for results', style=MUTED)
        return t
    if not v['gated']:
        t.append(' NO GATE ', style=f'bold {INK} on {MUTED}')
        t.append('  no thresholds given, nothing to gate', style=MUTED)
    elif v['passed']:
        t.append(' PASS ', style=f'bold {INK} on {GREEN}')
        name = v['smallestQuant']
        t.append('  smallest passing quant ', style=MUTED)
        t.append(name or '?', style=f'bold {GREEN}')
        t.append(f' ({fmt_bytes(state.smallest_bytes())})', style=MUTED)
        passing = [q for q, r in v['quants'].items() if r['passed']]
        where = ' on every backend' if v['backends'] else ''
        if not compact:
            t.append(f"  ·  passing{where} {', '.join(passing)}", style=MUTED)
    else:
        t.append(' FAIL ', style='bold #ffffff on #da3633')
        t.append('  no quant meets every threshold', style=RED)
    if v['backends'] and not compact:
        # each backend's own verdict and smallest passing quant: why the combined pick can differ
        per = ', '.join(f"{b} {'PASS' if x['passed'] else ('FAIL' if x['passed'] is False else '—')}"
                        + (f" ({x['smallestQuant']})" if x.get('smallestQuant') else '')
                        for b, x in v['backends'].items())
        t.append(f'  ·  {per}', style=MUTED)
    labels = []
    checks_for = getattr(state, 'checks_for', None)
    if v.get('gated') and checks_for is not None:
        for q in v['quants']:
            keys = [k for k in getattr(state, 'order', []) if k[0] == q
                    and state.rows.get(k) is not None and state.rows[k].passed is not None]
            row_checks = [c for k in keys for c in (checks_for(k) or [])]
            worst = metrics.worst_confidence(c['confidence'] for c in row_checks)
            if worst is None:
                continue
            borderline = list(dict.fromkeys(
                c['metric'].replace('_above_floor', '')
                + (f" [{c['preset']}]" if c.get('preset') else '')
                for c in row_checks if c['confidence'] != metrics.CLEAR_PASS))
            labels.append((q, worst, borderline))
    shown = labels if not compact else [x for x in labels if x[1] != metrics.CLEAR_PASS]
    if shown:
        t.append('  \u00b7  confidence: ', style=MUTED)
        for i, (q, worst, borderline) in enumerate(shown):
            if i:
                t.append('  \u00b7  ', style=MUTED)
            style = {metrics.CLEAR_PASS: GREEN, metrics.CLEAR_FAIL: RED}.get(worst, AMBER)
            t.append(f'{q} {worst}', style=style)
            if borderline and not compact:
                t.append(f" ({', '.join(borderline)})", style=MUTED)
    t.append(f"   exit {v['exitCode']}", style='bold')
    return t


# -------------------------------------------------------------- token strip
def row_summary(row, state):
    """One line about the selected row: size, top-1, KLD, flips, regressions."""
    t = Text()
    t.append(row.quant, style='bold')
    t.append(f' on {row.backend}', style=BLUE if row.backend == 'cuda' else MUTED)
    t.append(f'  {fmt_bytes(state.model_bytes(row.quant))}', style=MUTED)
    if row.scored:
        agree = row.summary['agree'] if row.summary is not None else row.agree
        t.append(f'  top-1 {agree}/{row.scored}', style=None)
        t.append(f'  KLD {fmt_kld(row.mean_kld)}')
        t.append('  flips ', style=MUTED)
        t.append(f'{row.near_tie} near-tie', style=AMBER if row.near_tie else MUTED)
        t.append(' · ', style=MUTED)
        t.append(f'{row.confident_flips} confident', style=RED if row.confident_flips else MUTED)
        t.append(f' ({fmt_pct(row.confident_rate, 2)})', style=MUTED)
    if row.preset_cases:
        regs = ', '.join(f'{p} {row.regressions.get(p, 0)}/{n}' for p, n in row.preset_cases.items())
        t.append(f'  regressions {regs}', style=MUTED)
    return t


def gate_line(row):
    """Why the selected row passes or fails its gate (None while pending)."""
    if row.passed is True:
        return Text('passes every threshold', style=GREEN)
    if not row.failures:
        return None
    t = Text('fails: ', style=f'bold {RED}')
    t.append(' · '.join(failure_text(f) for f in row.failures), style=RED)
    return t


def strip_title(row, label, index, count, positions):
    t = Text()
    if label is None:
        t.append('reference continuation: no scored positions yet', style=MUTED)
        return t
    t.append('prompt ', style=MUTED)
    t.append(label, style='bold')
    t.append(f'   {index + 1}/{count}    {len(positions)} tokens     ', style=MUTED)
    t.append('agree', style=AGREE_STYLE)
    t.append(' ')
    t.append(' near-tie ', style=NEAR_STYLE)
    t.append(' ')
    t.append(' confident ', style=CONFIDENT_STYLE)
    return t


def token_strip(positions):
    """Reference continuation, each token coloured by its flip class."""
    t = Text()
    for p in positions:
        text = visible(token_text(p))
        if not text:
            text = f"⟨{p['token']}⟩"
        t.append(text, style=FLIP_STYLE[p['flip']])
    return t


def prompt_overview(items):
    """Every prompt of the selected row on one line each: confident and near-tie
    counts, then its continuation cut at the edge. items = [(label, positions,
    is_current)]."""
    width = max((len(label) for label, _, _ in items), default=2)
    head = Text(f"  {'prompt':<{width}}  conf near  continuation", style=MUTED, no_wrap=True,
                overflow='ellipsis')
    lines = [head]
    for label, positions, current in items:
        conf = sum(1 for p in positions if p['flip'] == 'confident')
        near = sum(1 for p in positions if p['flip'] == 'near_tie')
        t = Text(no_wrap=True, overflow='ellipsis')
        t.append('▶ ' if current else '  ', style=f'bold {BLUE}')
        t.append(f'{label:<{width}}  ', style='bold' if current else MUTED)
        t.append(f'{conf:>4}', style=f'bold {RED}' if conf else MUTED)
        t.append(f'{near:>5}  ', style=AMBER if near else MUTED)
        t.append_text(token_strip(positions))
        lines.append(t)
    return Group(*lines)


# --------------------------------------------------------------- drill-down
def flip_row(f):
    cls = f['flip']
    return [Text(' conf ' if cls == 'confident' else ' near ', style=FLIP_STYLE[cls]),
            f['label'], str(f['index']),
            Text(repr_token(token_text(f)), style=GREEN),
            Text(repr_token(f['quantText']), style=FLIP_COLOR[cls]),
            f"{f['refMargin']:.3f}", fmt_kld(f['kld'])]


def repr_token(text):
    if text is None:
        return '⟨?⟩'
    return '"' + visible(text) + '"'


def flip_detail(f, context, threshold):
    cls = f['flip']
    title = Text()
    title.append(' CONFIDENT FLIP ' if cls == 'confident' else ' NEAR-TIE FLIP ', style=FLIP_STYLE[cls])
    title.append(f"  {f['quant']} on {f['backend']} · prompt {f['label']} · position {f['index']}",
                 style='bold')
    facts = Text()
    facts.append('reference margin ', style=MUTED)
    facts.append(f"{f['refMargin']:.3f} nats", style=f'bold {FLIP_COLOR[cls]}')
    if threshold is not None:
        facts.append(f"  ({'>' if cls == 'confident' else '≤'} {threshold:.3g} = "
                     f"{FILTER_LABELS[cls]})", style=MUTED)
    facts.append('   KLD ', style=MUTED)
    facts.append(fmt_kld(f['kld']))
    facts.append('   reference picks ', style=MUTED)
    facts.append(repr_token(f['refText']), style=f'bold {GREEN}')
    facts.append(', quant picks ', style=MUTED)
    facts.append(repr_token(f['quantText']), style=f'bold {FLIP_COLOR[cls]}')
    ctx = Text()
    ctx.append('context  ', style=MUTED)
    ctx.append(visible(context) or '(start of the continuation)', style='')
    ctx.append(visible(token_text(f)) or f"⟨{f['token']}⟩", style=FLIP_STYLE[cls])
    return Group(title, Text(''), facts, Text(''), ctx, Text(''), top_table(f))


def top_table(f):
    ref, qt = f['refTop'], f['quantTop']
    table = Table(box=box.SIMPLE_HEAD, expand=False, pad_edge=False, header_style=f'bold {MUTED}')
    for name, justify in (('#', 'right'), ('reference top-5', 'left'), ('logprob', 'right'),
                          ('p', 'right'), ('', 'left'), ('quant top-5', 'left'),
                          ('logprob', 'right'), ('p', 'right')):
        table.add_column(name, justify=justify)
    n = max(len(ref['ids']), len(qt['ids']))
    for i in range(n):
        cells = [str(i + 1)]
        for top, side in ((ref, 'ref'), (qt, 'quant')):
            if i < len(top['ids']):
                tid, lp, text = top['ids'][i], top['logprobs'][i], top['text'][i]
                style = None
                if tid == ref['ids'][0]:
                    style = f'bold {GREEN}'
                elif tid == qt['ids'][0]:
                    style = f'bold {FLIP_COLOR[f["flip"]]}'
                cells += [Text(repr_token(text) + f'  #{tid}', style=style), f'{lp:.3f}',
                          f'{math.exp(lp) * 100:.1f}%']
            else:
                cells += ['', '', '']
            if side == 'ref':
                cells.append('│')
        table.add_row(*cells)
    return table


def case_row(c):
    div = '—' if c['firstDivergence'] is None else f"tok {c['firstDivergence']}"
    if c['divergenceKind'] == 'length':
        div += ' (ends)'
    margin = '—' if c['refMargin'] is None else f"{c['refMargin']:.3f}"
    return [Text(f" {CLASS_LABEL[c['class']]} ", style=CLASS_STYLE[c['class']]), c['preset'], c['id'],
            pass_text(c['refPass']), pass_text(c['quantPass']), div, margin]


def pass_text(ok):
    return Text('pass', style=GREEN) if ok else Text('fail', style=RED)


def char_divergence(a, b):
    """Index of the first differing character, None when equal."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def divergence_texts(ref, quant):
    """(reference Text, quant Text) with everything from the first difference highlighted."""
    i = char_divergence(ref, quant)
    out = []
    for text, color in ((ref, GREEN), (quant, RED)):
        t = Text()
        if i is None:
            t.append(visible(text) or '(empty)')
        else:
            t.append(visible(text[:i]))
            t.append(visible(text[i:]) or '⟨end⟩', style=f'bold {color} underline')
        out.append(t)
    return out, i


def diff_snippet(text, i, width=12):
    """Quoted text from index i: at most `width` characters, up to the next line break
    (a leading line break is shown as ⏎); '⟨end⟩' when the text ends at i."""
    rest = text[i:]
    if not rest:
        return '⟨end⟩'
    cut = (rest.split('\n', 1)[0] or rest[:1])[:width]
    return '"' + visible(cut) + ('…' if len(cut) < len(rest) else '') + '"'


def divergence_line(c):
    """Where the two generations part: the generated token index and the text from
    the first different character on each side (or which side ends there)."""
    div = Text('diverges  ', style=MUTED)
    if c['firstDivergence'] is None:
        div.append('never: identical generations')
        return div
    div.append(f"at generated token {c['firstDivergence']}")
    ref, quant = c['refText'], c['quantText']
    i = char_divergence(ref, quant)
    if c['divergenceKind'] == 'length':
        ends = [side for side, text in (('reference', ref), ('quant', quant)) if i == len(text)]
        div.append(f': the {ends[0]} output ends there' if len(ends) == 1 else ': one output ends earlier')
    elif i is not None:
        div.append(', first different text ')
        div.append(diff_snippet(ref, i), style=f'bold {GREEN}')
        div.append(' vs ')
        div.append(diff_snippet(quant, i), style=f'bold {RED}')
    if c['refMargin'] is not None:
        div.append(f", reference margin {c['refMargin']:.3f} nats", style=MUTED)
    return div


def case_facts(c, check=None, reasons=None, check_note=None, recomputed=()):
    """Outcome case header: class badge, check spec, pass/fail reasons and the
    divergence line. `reasons` {'ref', 'quant'}; a side in `recomputed` gets its
    source on a line of its own (keeps the reason line short)."""
    title = Text()
    title.append(f" {CLASS_LABEL[c['class']].upper()} ", style=('bold #ffffff on #da3633'
                                                               if c['class'] == 'regression'
                                                                else f'bold {INK} on {MUTED}'))
    title.append(f"  {c['quant']} on {c['backend']} · {c['preset']} / {c['id']}", style='bold')
    lines = [title, Text('')]
    spec = Text('check     ', style=MUTED)
    if check is not None:
        spec.append(json.dumps(check, ensure_ascii=False))
    else:
        spec.append(check_note or 'not available', style=MUTED)
    lines.append(spec)
    reasons = reasons or {}
    for side, ok, key in (('reference', c['refPass'], 'ref'), ('quant', c['quantPass'], 'quant')):
        r = Text(f'{side:<10}', style=MUTED)
        r.append_text(pass_text(ok))
        reason = reasons.get(key)
        r.append(f'  {reason}' if reason else '  (reason not recorded in the events)',
                 style=None if reason else MUTED)
        lines.append(r)
        if reason and key in recomputed:
            lines.append(Text(' ' * 16 + '(recomputed from the event text)', style=MUTED))
    lines.append(divergence_line(c))
    return lines


def case_detail(c, check=None, reasons=None, check_note=None, recomputed=()):
    """Outcome case drill-down (facts, then the reference and quant texts with
    everything from the first difference highlighted)."""
    lines = case_facts(c, check, reasons, check_note, recomputed)
    lines.append(Text(''))
    (ref_t, q_t), i = divergence_texts(c['refText'], c['quantText'])
    head = Text('reference text', style=f'bold {GREEN}')
    if i is not None:
        head.append(f'   (first different character: {i})', style=MUTED)
    lines += [head, ref_t, Text(''), Text('quant text', style=f'bold {RED}'), q_t]
    return Group(*lines)


def prompt_line(text):
    """First line of a prompt text for the token strip, muted (None when empty)."""
    lines = (text or '').strip().splitlines()
    first = lines[0].strip() if lines else ''
    if not first:
        return None
    t = Text(no_wrap=True, overflow='ellipsis')
    t.append('› ', style=MUTED)
    t.append(first, style=MUTED)
    return t


# -------------------------------------------------------------------- judged
def judge_summary(summary, truncated=False):
    """One-line summary of a reference judgement: implausible/unusual counts,
    tokens, acceptance and reference perplexity of the quant's answer."""
    s = summary if isinstance(summary, dict) else {}
    impl, unusual, tokens = s.get('implausible'), s.get('unusual'), s.get('tokens')
    if impl is None and unusual is None and tokens is None:
        return Text('no reference judgement recorded', style=MUTED)
    impl, unusual = int(impl or 0), int(unusual or 0)
    t = Text()
    t.append(f'{impl} implausible', style=f'bold {RED}' if impl else MUTED)
    t.append(' · ', style=MUTED)
    t.append(f'{unusual} unusual', style=f'bold {AMBER}' if unusual else MUTED)
    t.append(f' of {int(tokens or 0)} tokens', style=MUTED)
    acc = s.get('acceptance')
    if isinstance(acc, (int, float)) and not isinstance(acc, bool):
        t.append(' · ', style=MUTED)
        t.append(f'{acc * 100:.0f}% accepted by the reference',
                 style=GREEN if acc >= 0.9 else AMBER)
    nll = s.get('refNll')
    if isinstance(nll, (int, float)) and not isinstance(nll, bool):
        try:
            ppl = math.exp(nll)
        except OverflowError:
            ppl = float('inf')
        t.append(' · ', style=MUTED)
        t.append(f"reference perplexity {'inf' if ppl == float('inf') else format(ppl, '.3g')}",
                 style=MUTED)
    if truncated:
        t.append('  (answer truncated)', style=MUTED)
    return t


def judge_legend():
    """One-line key for the judged answer colours."""
    t = Text()
    t.append('legend  ', style=MUTED)
    t.append('ok')
    t.append('   ')
    t.append(' unusual ', style=JUDGE_STYLE['unusual'])
    t.append('   ')
    t.append(' implausible ', style=JUDGE_STYLE['implausible'])
    t.append('   tokens judged by how plausible the reference finds them, not ground truth',
             style=MUTED)
    return t


def _prob(logprob):
    try:
        return math.exp(float(logprob))
    except (TypeError, ValueError, OverflowError):
        return None


def _fmt_prob(p):
    if p is None:
        return '—'
    if p >= 0.9995:
        return '100%'
    if p >= 0.001:
        return f'{p * 100:.1f}%'
    return f'{p * 100:.2g}%'


def _judge_context(texts, classes, idx, before=8, after=6):
    if not isinstance(idx, int) or not (0 <= idx < len(texts)):
        return None
    lo, hi = max(0, idx - before), min(len(texts), idx + after + 1)
    t = Text()
    if lo:
        t.append('…', style=MUTED)
    for i in range(lo, hi):
        text = visible(texts[i]) or ''
        if i == idx:
            cls = classes[i] if i < len(classes) else 'ok'
            t.append(text, style=JUDGE_STYLE.get(cls) or f'bold {AMBER}')
        else:
            t.append(text, style=MUTED)
    if hi < len(texts):
        t.append('…', style=MUTED)
    return t


def judge_flag_line(flag, pos, total, texts, classes):
    """Compact detail line of one flagged token: the token and its class, its
    ratio against the reference's top pick, the reference's top alternatives
    with probabilities and a few words of context."""
    idx = flag.get('index') if isinstance(flag, dict) else None
    cls = classes[idx] if isinstance(idx, int) and 0 <= idx < len(classes) else 'unusual'
    tok = texts[idx] if isinstance(idx, int) and 0 <= idx < len(texts) else ''
    t = Text()
    t.append(f'flag {pos + 1}/{total}  ', style=f'bold {BLUE}')
    t.append(repr_token(tok), style=JUDGE_STYLE.get(cls) or f'bold {JUDGE_COLOR.get(cls, AMBER)}')
    t.append('  ')
    t.append(f' {JUDGE_LABEL.get(cls, cls)} ', style=JUDGE_STYLE.get(cls) or JUDGE_COLOR.get(cls, AMBER))
    ratio = flag.get('ratio') if isinstance(flag, dict) else None
    if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
        t.append(f'  ratio {ratio:.3g} vs the reference top pick', style=MUTED)
    alts = [a for a in ((flag or {}).get('alternatives') or []) if isinstance(a, dict)]
    if alts:
        t.append('  ·  reference top: ', style=MUTED)
        for i, a in enumerate(alts[:3]):
            if i:
                t.append('   ', style=MUTED)
            t.append(repr_token(a.get('text')))
            t.append(' ' + _fmt_prob(_prob(a.get('logprob'))), style=MUTED)
    ctx = _judge_context(texts, classes, idx)
    if ctx is not None:
        t.append('  ·  context: ', style=MUTED)
        t.append_text(ctx)
    return t


# ------------------------------------------------------------------ devices
def devices_summary(dev, floor_note):
    t = Text()
    for b, ref in dev['reference'].items():
        t.append(f"Reference tokens {b} vs {dev['primary']}: ", style=MUTED)
        same = ref['common'] == ref['positions']
        t.append(f"{ref['common']}/{ref['positions']}", style=f'bold {GREEN if same else AMBER}')
        t.append(f" in the common prefix · {ref['identical']}/{ref['prompts']} prompts identical\n")
    floor = dev['floor']
    t.append('noise floor: ', style=MUTED)
    if floor is None:
        t.append('not measured (add a noise floor in Run options)',
                 style=MUTED)
    else:
        t.append(f"flip margin ≤ {floor['flipMaxMargin']:.4g} nats, mean KLD ≤ {floor['kldMeanMax']:.3g}")
        if floor_note:
            t.append(f'  ({floor_note})', style=MUTED)
    return t


def device_row(d):
    a, b = d['a'], d['b']
    agree = d['sameTop1'] / d['comparable'] if d['comparable'] else None
    color = GREEN if agree == 1.0 else (AMBER if agree is not None else MUTED)
    above = d['aboveFloor']
    disagree = len(d['disagreements'])
    differ = Text(str(disagree), style=AMBER if disagree else GREEN)
    if above is not None:
        differ.append(f' · {above} above floor', style=f'bold {RED}' if above else GREEN)
    delta = d['deltaKld']
    dstyle = None
    if d['kldWithinFloor'] is not None:
        dstyle = GREEN if d['kldWithinFloor'] else AMBER
    fa, fb = d['flips'][a], d['flips'][b]
    ta, tb = d['top1'][a], d['top1'][b]
    return [Text(d['quant'], style='bold'),
            fmt_kld(d['kld'][a]), fmt_kld(d['kld'][b]),
            Text('—' if delta is None else fmt_kld(delta), style=dstyle),
            '—' if ta is None or tb is None else f'{ta * 100:.1f}/{tb * 100:.1f}%',
            f"{fa[0]}+{fa[1]}/{fb[0]}+{fb[1]}" if fa and fb else '—',
            Text(f"{d['sameTop1']}/{d['comparable']}", style=color),
            differ,
            Text(f"{d['sameClass']}/{d['cases']}",
                 style=GREEN if d['sameClass'] == d['cases'] else AMBER)]


def disagreement_row(x):
    within = x['withinFloor']
    floor = Text('—', style=MUTED) if within is None else (
        Text('within', style=GREEN) if within else Text('above', style=f'bold {RED}'))
    return [x['label'], str(x['index']), Text(repr_token(x['refText']), style=MUTED),
            Text(repr_token(x['a'])), Text(repr_token(x['b'])),
            '—' if x['margin'] is None else f"{x['margin']:.4f}", floor]

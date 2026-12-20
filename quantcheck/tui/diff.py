"""Pure-Rich word-aware output diff for the quant check TUI.

Texts are split into tokens on whitespace boundaries (a word plus its trailing
whitespace, or a whitespace run), compared with difflib.SequenceMatcher and
rendered either side by side (aligned change blocks in two columns) or inline
(unified: deletions on a red background, insertions on a green background).
Exact text is kept, newlines become line breaks, long lines wrap to the column
width. No Textual imports: the diff can be printed and tested on its own.
"""
import difflib
import re

from rich.cells import cell_len
from rich.table import Table
from rich.text import Text

from .render import AMBER, BLUE, GREEN, JUDGE_STYLE, MUTED, RED

TOKEN_RE = re.compile(r'\s+|\S+')
DEL_STYLE = 'bold #ffb3b3 on #5c1d1d'
INS_STYLE = 'bold #b3f0c0 on #1c4428'
MARK_STYLE = f'bold {AMBER}'
MARK = '▸'
EMPTY = '(empty)'


def tokenize(text):
    """Tokens on whitespace boundaries: runs of whitespace and runs of
    non-whitespace, exact text kept."""
    return TOKEN_RE.findall(text or '')


def blocks(ref, quant):
    """Aligned diff blocks: [{'kind': 'equal'|'change', 'ref': str, 'quant': str}].
    Adjacent delete/insert/replace opcodes merge into one change block."""
    a, b = tokenize(ref), tokenize(quant)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        kind = 'equal' if tag == 'equal' else 'change'
        ref_text, quant_text = ''.join(a[i1:i2]), ''.join(b[j1:j2])
        if kind == 'change' and out and out[-1]['kind'] == 'change':
            out[-1]['ref'] += ref_text
            out[-1]['quant'] += quant_text
        else:
            out.append({'kind': kind, 'ref': ref_text, 'quant': quant_text})
    return _merge_short_equalities(out)


def _merge_short_equalities(out):
    """Once outputs diverge, shared filler words make word-level diffs unreadable.
    Fold an equal run into its neighbours when it is no longer than the edits on
    both sides (diff-match-patch semantic cleanup)."""
    i = 1
    while i < len(out) - 1:
        prev, eq, nxt = out[i - 1], out[i], out[i + 1]
        size = len(eq['ref'].strip())
        if (eq['kind'] == 'equal' and prev['kind'] == nxt['kind'] == 'change'
                and size <= max(len(prev['ref']), len(prev['quant']))
                and size <= max(len(nxt['ref']), len(nxt['quant']))):
            out[i - 1:i + 2] = [{'kind': 'change', 'ref': prev['ref'] + eq['ref'] + nxt['ref'],
                                 'quant': prev['quant'] + eq['quant'] + nxt['quant']}]
            i = max(1, i - 1)
        else:
            i += 1
    return out


def first_difference(ref, quant):
    """Character index of the first difference, None when identical."""
    a, b = ref or '', quant or ''
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def _wrap(segments, width):
    """Wrap [(text, style)] to `width` cells -> (lines of Text, start line per
    segment). Newlines break lines; whitespace past the edge is dropped; an
    overlong word is hard-split."""
    width = max(1, int(width))
    lines, cur, n = [], Text(), 0
    starts = [None] * len(segments)

    def flush():
        nonlocal cur, n
        lines.append(cur)
        cur, n = Text(), 0

    for si, (text, style) in enumerate(segments):
        for li, part in enumerate(str(text).split('\n')):
            if li:
                flush()
            if not part:
                continue
            for piece in TOKEN_RE.findall(part):
                w = cell_len(piece)
                if piece.isspace():
                    if n + w <= width:
                        cur.append(piece, style=style)
                        n += w
                    elif n:
                        flush()
                    continue
                if n and n + w > width:
                    flush()
                while w > width:
                    chunk, cw = '', 0
                    for ch in piece:
                        c = cell_len(ch)
                        if cw + c > width:
                            break
                        chunk += ch
                        cw += c
                    if not chunk:
                        break
                    if starts[si] is None:
                        starts[si] = len(lines)
                    cur.append(chunk, style=style)
                    n = cw
                    piece = piece[len(chunk):]
                    w = cell_len(piece)
                    flush()
                if piece:
                    if starts[si] is None:
                        starts[si] = len(lines)
                    cur.append(piece, style=style)
                    n += w
    if n or not lines:
        flush()
    return lines, starts


def wrap_text(text, width, style=None):
    """Plain text wrapped to `width` cells as a list of Text lines."""
    lines, _ = _wrap([(text or '', style)], width)
    return lines


class DiffView:
    """Rendered diff: `renderable` (Text inline or a two-column Table), `lines`
    (plain text per terminal row, for tests and scroll offsets), `change_lines`
    (row of each change block), `changes` (count) and `first` (first differing
    character, None when identical)."""

    def __init__(self, renderable, lines, change_lines, changes, first, styles=()):
        self.renderable = renderable
        self.lines = lines
        self.change_lines = change_lines
        self.changes = changes
        self.first = first
        self.styles = frozenset(styles)

    @property
    def plain(self):
        return '\n'.join(self.lines)

    def text(self):
        out = Text()
        for i, line in enumerate(self.lines):
            if i:
                out.append('\n')
            out.append(line)
        return out


def side_by_side(ref, quant, *, ref_label='Reference', quant_label='quant', width=100):
    """Two aligned columns: Reference | quant. Changed spans sit on red (only in
    the reference) or green (only in the quant) backgrounds; the first change
    carries a ▸ marker in the gutter."""
    ref, quant = ref or '', quant or ''
    width = max(24, int(width))
    gap = 2
    col = max(8, (width - 1 - gap * 2) // 2)
    rows = [(Text(''), Text(ref_label, style=f'bold {GREEN}', no_wrap=True, overflow='ellipsis'),
             Text(quant_label, style=f'bold {RED}', no_wrap=True, overflow='ellipsis'))]
    change_lines, changes, used = [], 0, set()
    for blk in blocks(ref, quant):
        if blk['kind'] == 'equal':
            if not blk['ref']:
                continue
            rl = wrap_text(blk['ref'].strip(' '), col)
            for line in rl:
                rows.append((Text(''), line, line.copy()))
            continue
        changes += 1
        if blk['ref']:
            used.add(DEL_STYLE)
        if blk['quant']:
            used.add(INS_STYLE)
        rl = wrap_text(blk['ref'].strip(' '), col, DEL_STYLE) if blk['ref'].strip(' ') else []
        ql = wrap_text(blk['quant'].strip(' '), col, INS_STYLE) if blk['quant'].strip(' ') else []
        change_lines.append(len(rows))
        for i in range(max(len(rl), len(ql), 1)):
            gutter = Text(MARK, style=MARK_STYLE) if (changes == 1 and i == 0) else Text('')
            if i < len(rl):
                rcell = rl[i]
            else:
                rcell = Text(EMPTY, style=MUTED) if (not blk['ref'] and i == 0) else Text('')
            if i < len(ql):
                qcell = ql[i]
            else:
                qcell = Text(EMPTY, style=MUTED) if (not blk['quant'] and i == 0) else Text('')
            rows.append((gutter, rcell, qcell))
    if changes == 0 and len(rows) == 1:
        rows.append((Text(''), Text(EMPTY, style=MUTED), Text(EMPTY, style=MUTED)))
    table = Table.grid(padding=(0, gap), pad_edge=False)
    table.add_column(width=1, no_wrap=True)
    table.add_column(width=col, no_wrap=True)
    table.add_column(width=col, no_wrap=True)
    for row in rows:
        table.add_row(*row)
    lines = [f'{g.plain}{r.plain}  {q.plain}'.rstrip() for g, r, q in rows]
    return DiffView(table, lines, change_lines, changes, first_difference(ref, quant), used)


def inline(ref, quant, *, width=100):
    """Unified inline diff: equal text as is, deletions on red, insertions on
    green, flowing with the text; the first change starts with a ▸ marker."""
    ref, quant = ref or '', quant or ''
    width = max(24, int(width))
    segs, change_starts = [], []
    for blk in blocks(ref, quant):
        if blk['kind'] == 'equal':
            if blk['ref']:
                segs.append((blk['ref'], None))
            continue
        first = len(segs)
        if blk['ref']:
            segs.append((blk['ref'], DEL_STYLE))
            if blk['quant'] and not blk['ref'][-1].isspace() and not blk['quant'][0].isspace():
                segs.append((' ', None))  # keep the removed and added words visually apart
        if blk['quant']:
            segs.append((blk['quant'], INS_STYLE))
        if len(segs) > first:
            change_starts.append(first)
    changes = len(change_starts)
    if not segs:
        line = Text(EMPTY, style=MUTED)
        return DiffView(line, [EMPTY], [], 0, first_difference(ref, quant))
    gutter, gap = (1, 1) if changes else (0, 0)
    lines, starts = _wrap(segs, width - gutter - gap)
    change_lines = [starts[si] if starts[si] is not None else 0 for si in change_starts]
    if not changes:
        out = Text()
        for i, line in enumerate(lines):
            if i:
                out.append('\n')
            out.append(line)
        return DiffView(out, [line.plain for line in lines], [], 0, first_difference(ref, quant))
    table = Table.grid(padding=(0, gap), pad_edge=False)
    table.add_column(width=gutter, no_wrap=True)
    table.add_column(width=max(1, width - gutter - gap), no_wrap=True)
    first_line = change_lines[0]
    for i, line in enumerate(lines):
        mark = Text(MARK, style=MARK_STYLE) if i == first_line else Text('')
        table.add_row(mark, line)
    used = {style for _, style in segs if style}
    return DiffView(table, [line.plain for line in lines], change_lines, changes,
                    first_difference(ref, quant), used)


class JudgedView:
    """Reference-judged answer: `renderable` (flowing Text, one style per token
    class), `lines` (plain text per terminal row) and `token_lines` (row of each
    token, for flag navigation)."""

    def __init__(self, renderable, lines, token_lines):
        self.renderable = renderable
        self.lines = lines
        self.token_lines = token_lines

    @property
    def plain(self):
        return '\n'.join(self.lines)

    def text(self):
        out = Text()
        for i, line in enumerate(self.lines):
            if i:
                out.append('\n')
            out.append(line)
        return out


def judged(texts, classes, *, width=100):
    """The quant's own answer as flowing text, each token coloured by its
    reference class ('ok' normal, 'unusual' amber, 'implausible' red). Exact
    token text is kept, newlines break lines, long text wraps to `width`."""
    texts = list(texts or [])
    classes = list(classes or [])
    width = max(24, int(width))
    segs = [(t if isinstance(t, str) else str(t or ''), JUDGE_STYLE.get(c))
            for t, c in zip(texts, classes)]
    if not segs:
        line = Text(EMPTY, style=MUTED)
        return JudgedView(line, [EMPTY], [])
    lines, starts = _wrap(segs, width)
    token_lines, prev = [], None
    for i, s in enumerate(starts):
        if s is None:
            nxt = next((x for x in starts[i + 1:] if x is not None), None)
            s = prev if prev is not None else (nxt if nxt is not None else 0)
        else:
            prev = s
        token_lines.append(s)
    out = Text()
    for i, line in enumerate(lines):
        if i:
            out.append('\n')
        out.append_text(line)
    return JudgedView(out, [line.plain for line in lines], token_lines)


def summary_line(view, *, first_token=None, truncated=False, current=None):
    """Change count, first-divergence marker, truncation note and (when
    navigating) which change is selected."""
    t = Text()
    if view.changes == 0:
        t.append('identical', style=f'bold {GREEN}')
        t.append('  no differences', style=MUTED)
    else:
        t.append(f"{view.changes} change{'s' if view.changes != 1 else ''}", style=f'bold {AMBER}')
        if view.first is not None:
            t.append(f'  first different character: {view.first}', style=MUTED)
        if first_token is not None:
            t.append(f'  first divergence at generated token {first_token}', style=MUTED)
    if truncated:
        t.append('  (text truncated)', style=MUTED)
    if current is not None and view.changes:
        t.append(f'  change {current + 1}/{view.changes}', style=f'bold {BLUE}')
    return t

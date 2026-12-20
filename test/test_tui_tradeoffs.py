"""Unit and pilot tests of the size & speed tradeoffs helpers and screen."""
import unittest

from quantcheck.tui import render as R
from quantcheck.tui import tradeoffs as T

HAVE_TEXTUAL = True
try:
    from textual.app import App
    from textual.widgets import DataTable, Input
except Exception:                                                    # pragma: no cover
    HAVE_TEXTUAL = False
    App = DataTable = Input = object

GB = 10 ** 9


def plain(renderable):
    return renderable.plain if hasattr(renderable, 'plain') else str(renderable)


def _style_at(text, offset):
    """Style of the span covering offset in a Rich Text."""
    spans = getattr(text, '_spans', None)
    if spans is None:
        return None
    style = None
    for span in spans:
        if span.start <= offset < span.end:
            style = span.style
    return style


class Row:
    def __init__(self, passed=None, mean_kld=None, regressions=None):
        self.passed = passed
        self.mean_kld = mean_kld
        self.regressions = regressions or {}


class State:
    """Stub state implementing the performance contract."""

    def __init__(self, with_perf=True, with_judgements=True):
        self.order = [('Q4_K_M', 'cpu'), ('Q4_K_M', 'cuda'),
                      ('Q8_0', 'cpu'), ('Q8_0', 'cuda'),
                      ('Q2_K', 'cpu'), ('Q2_K', 'cuda')]
        self.rows = {
            ('Q4_K_M', 'cpu'): Row(True, 0.004, {'chat': 1}),
            ('Q4_K_M', 'cuda'): Row(True, 0.005, {'chat': 1}),
            ('Q8_0', 'cpu'): Row(True, 0.002, {}),
            ('Q8_0', 'cuda'): Row(True, 0.002, {}),
            ('Q2_K', 'cpu'): Row(False, 0.05, {'chat': 3}),
            ('Q2_K', 'cuda'): Row(False, 0.055, {'chat': 3}),
        }
        self.backends = ['cpu', 'cuda']
        self._perf = {
            ('Q4_K_M', 'cpu'): {'tokensPerSecond': 40.0, 'decodeTokens': 100,
                                'decodeSeconds': 2.5, 'peakMemoryBytes': 4 * GB,
                                'memoryKind': 'rss', 'sizeBytes': 4 * GB},
            ('Q4_K_M', 'cuda'): {'tokensPerSecond': 80.0, 'decodeTokens': 100,
                                 'decodeSeconds': 1.25, 'peakMemoryBytes': 4 * GB,
                                 'memoryKind': 'vram', 'sizeBytes': 4 * GB},
            ('Q8_0', 'cpu'): {'tokensPerSecond': 20.0, 'decodeTokens': 100,
                              'decodeSeconds': 5.0, 'peakMemoryBytes': 8 * GB,
                              'memoryKind': 'rss', 'sizeBytes': 8 * GB},
            ('Q8_0', 'cuda'): {'tokensPerSecond': 40.0, 'decodeTokens': 100,
                               'decodeSeconds': 2.5, 'peakMemoryBytes': 8 * GB,
                               'memoryKind': 'vram', 'sizeBytes': 8 * GB},
            ('Q2_K', 'cpu'): {'tokensPerSecond': 80.0, 'decodeTokens': 100,
                              'decodeSeconds': 1.25, 'peakMemoryBytes': 2 * GB,
                              'memoryKind': 'rss', 'sizeBytes': 2 * GB},
            ('Q2_K', 'cuda'): {'tokensPerSecond': 80.0, 'decodeTokens': 100,
                               'decodeSeconds': 1.25, 'peakMemoryBytes': 2 * GB,
                               'memoryKind': 'vram', 'sizeBytes': 2 * GB},
        } if with_perf else {}
        self._ref = {'cpu': {'tokensPerSecond': 20.0}, 'cuda': {'tokensPerSecond': 40.0}} \
            if with_perf else {}
        self._judge = ({('Q4_K_M', 'cpu'): {'implausibleRate': 0.01},
                        ('Q4_K_M', 'cuda'): {'implausibleRate': 0.01},
                        ('Q8_0', 'cpu'): {'implausibleRate': 0.0},
                        ('Q8_0', 'cuda'): {'implausibleRate': 0.0},
                        ('Q2_K', 'cuda'): {'implausibleRate': 0.2}}
                       if with_judgements else {})

    def model_bytes(self, name):
        return {'Q4_K_M': 4 * GB, 'Q8_0': 8 * GB, 'Q2_K': 2 * GB}.get(name)

    def performance_for(self, key):
        return self._perf.get(key)

    def reference_performance(self, backend):
        return self._ref.get(backend)

    def judgement_summary(self, key):
        return self._judge.get(key)

    def uncertainty_for(self, key):
        if not self._perf or key not in self.rows:
            return None
        kld = self.rows[key].mean_kld or 0.0
        return {'kldCi': {'low': kld * 0.9, 'high': kld * 1.1}}

    def confidence_for(self, key):
        if not self._perf or key not in self.rows:
            return None
        return 'clear pass' if self.rows[key].passed else 'clear fail'


class NoPerfState(State):
    """Old replay: no performance methods at all."""
    performance_for = None
    reference_performance = None

    def __init__(self):
        super().__init__(with_perf=False, with_judgements=False)


class ScatterTest(unittest.TestCase):
    def points(self):
        return [
            {'label': 'Q8_0', 'x': 8.0, 'y': 0.002, 'status': True},
            {'label': 'Q4_K_M', 'x': 4.0, 'y': 0.004, 'status': True},
            {'label': 'Q2_K', 'x': 2.0, 'y': 0.05, 'status': False},
            {'label': 'Q3', 'x': 3.0, 'y': 0.01, 'status': None},
            {'label': 'skip', 'x': None, 'y': 0.1, 'status': True},
        ]

    def test_axes_labels_and_markers(self):
        text = T.scatter(self.points(), width=60, height=14, x_label='size (GB)',
                         y_label='mean KLD (log)', log_y=True)
        out = text.plain
        self.assertIn('mean KLD (log)', out)
        self.assertIn('size (GB)', out)
        self.assertIn('└', out)
        self.assertIn('│', out)
        self.assertGreaterEqual(out.count(T.MARK), 4)
        self.assertNotIn('skip', out)
        self.assertEqual(len(out.splitlines()), 14)
        self.assertIn('Q8_0', out)
        self.assertIn('Q2_K', out)

    def test_marker_colours(self):
        text = T.scatter(self.points()[:1], width=40, height=10, x_label='x',
                         y_label='y', log_y=True)
        idx = [i for i, ch in enumerate(text.plain) if ch == T.MARK]
        self.assertTrue(idx)
        self.assertEqual(_style_at(text, idx[0]), R.GREEN)
        text = T.scatter(self.points()[2:3], width=40, height=10, x_label='x',
                         y_label='y', log_y=True)
        idx = [i for i, ch in enumerate(text.plain) if ch == T.MARK]
        self.assertEqual(_style_at(text, idx[0]), R.RED)
        text = T.scatter(self.points()[3:4], width=40, height=10, x_label='x',
                         y_label='y', log_y=True)
        idx = [i for i, ch in enumerate(text.plain) if ch == T.MARK]
        self.assertEqual(_style_at(text, idx[0]), R.MUTED)

    def test_empty_and_linear(self):
        out = plain(T.scatter([], width=40, height=10, x_label='x', y_label='y'))
        self.assertIn('no data points', out)
        text = T.scatter(self.points(), width=60, height=12, x_label='x', y_label='y',
                         log_y=False)
        self.assertIn('Q8_0', text.plain)
        self.assertEqual(len(text.plain.splitlines()), 12)

    def test_ticks(self):
        ticks = T._nice_ticks(0.0, 10.0, 4)
        self.assertTrue(ticks[0] >= 0 and ticks[-1] <= 10)
        self.assertTrue(all(b > a for a, b in zip(ticks, ticks[1:])))
        lt = T._log_ticks(1e-3, 1e-1)
        self.assertIn(0.01, lt)


class RecommendTest(unittest.TestCase):
    def rows(self):
        return T.table_rows(State())

    def test_smallest_and_best_quality_without_budget(self):
        key, reason = T.recommend(self.rows(), None)
        self.assertEqual(key, ('Q4_K_M', 'cpu'))            # smallest passing quant
        self.assertIn('Q4_K_M on cpu', reason)
        from quantcheck import summary
        rec = summary.recommend(self.rows())
        self.assertEqual(rec['quant'], 'Q4_K_M')
        self.assertEqual(rec['smallest']['quant'], 'Q4_K_M')
        self.assertEqual(rec['bestQuality']['quant'], 'Q8_0')

    def test_budget_falls_back_to_smaller_passing_quant(self):
        key, reason = T.recommend(self.rows(), 5 * GB)
        self.assertEqual(key, ('Q4_K_M', 'cpu'))
        self.assertIn('4.00 GB', reason)

    def test_nothing_fits(self):
        key, reason = T.recommend(self.rows(), 1 * GB)
        self.assertIsNone(key)
        self.assertIn('no passing quant fits', reason)
        self.assertIn('Q4_K_M', reason)

    def test_no_passing_quant(self):
        rows = [dict(r, passed=False) for r in self.rows()]
        key, reason = T.recommend(rows, None)
        self.assertIsNone(key)
        self.assertIn('no quant passes on every backend', reason)

    def test_quant_failing_on_one_backend_is_excluded(self):
        rows = [dict(r, passed=False) if r['key'] == ('Q8_0', 'cuda') else r for r in self.rows()]
        key, reason = T.recommend(rows, None)
        self.assertEqual(key, ('Q4_K_M', 'cpu'))            # Q8_0 is the better quant, but fails on cuda
        self.assertIn('Q8_0 (does not pass on every backend (cuda))', reason)

    def test_tie_broken_by_speed_and_peak_preferred_over_size(self):
        rows = [
            {'key': ('A', 'cpu'), 'quant': 'A', 'backend': 'cpu', 'passed': True,
             'meanKld': 0.01, 'tokensPerSecond': 10.0, 'peakMemoryBytes': None,
             'sizeBytes': 3 * GB, 'memoryKind': None},
            {'key': ('B', 'cpu'), 'quant': 'B', 'backend': 'cpu', 'passed': True,
             'meanKld': 0.01, 'tokensPerSecond': 30.0, 'peakMemoryBytes': 3 * GB,
             'sizeBytes': 2 * GB, 'memoryKind': 'rss'},
        ]
        key, _ = T.recommend(rows, 3 * GB)
        self.assertEqual(key, ('B', 'cpu'))
        # peak (4 GB) over size (2 GB): does not fit 3 GB
        rows[1] = dict(rows[1], peakMemoryBytes=4 * GB)
        key, _ = T.recommend(rows, 3 * GB)
        self.assertEqual(key, ('A', 'cpu'))
        rows = [dict(r, peakMemoryBytes=None, sizeBytes=None) for r in rows]
        key, reason = T.recommend(rows, 3 * GB)
        self.assertIsNone(key)
        self.assertIn('no passing quant with a known size and KLD', reason)


class TableTest(unittest.TestCase):
    def test_rows_and_cells(self):
        rows = T.table_rows(State())
        by = {r['key']: r for r in rows}
        r = by[('Q4_K_M', 'cpu')]
        self.assertAlmostEqual(r['speedup'], 2.0)                  # 40 / 20 tok/s
        self.assertEqual(r['regressions'], 1)
        self.assertEqual(r['peakMemoryBytes'], 4 * GB)
        self.assertEqual(r['memoryKind'], 'rss')
        self.assertAlmostEqual(r['implausibleRate'], 0.01)
        cells = T.row_cells(r)
        self.assertEqual(len(cells), len(T.TABLE_COLUMNS))
        texts = [plain(c) for c in cells]
        self.assertEqual(texts[0], 'Q4_K_M')
        self.assertEqual(texts[1], 'cpu')
        self.assertEqual(texts[2], '4.00 GB')
        self.assertEqual(texts[3], '40.0')
        self.assertEqual(texts[4], '2.00x')
        self.assertIn('rss', texts[5])
        self.assertEqual(texts[7], '[0.0036–0.0044]')      # KLD 95% CI
        self.assertEqual(texts[8], 'clear pass')
        self.assertEqual(texts[9], '1.0%')
        self.assertEqual(texts[10], '1')
        self.assertEqual(texts[11], 'PASS')
        self.assertEqual(plain(T.row_cells(by[('Q2_K', 'cuda')])[11]), 'FAIL')
        self.assertEqual(plain(T.row_cells(by[('Q2_K', 'cuda')])[8]), 'clear fail')

    def test_size_only_state(self):
        rows = T.table_rows(NoPerfState())
        r = rows[0]
        self.assertIsNone(r['tokensPerSecond'])
        self.assertIsNone(r['peakMemoryBytes'])
        self.assertEqual(r['sizeBytes'], 4 * GB)
        self.assertEqual(plain(T.row_cells(r)[3]), '—')
        self.assertEqual(plain(T.row_cells(r)[4]), '—')
        self.assertEqual(plain(T.row_cells(r)[7]), '—')   # no CI without position data
        self.assertEqual(plain(T.row_cells(r)[8]), '—')

    def test_plot_points(self):
        pts = T.scatter_points(State(), 'kld')
        self.assertEqual(len(pts), 6)
        self.assertAlmostEqual(pts[0]['x'], 4.0)
        self.assertEqual(pts[0]['status'], True)
        self.assertEqual(pts[4]['status'], False)
        self.assertEqual(pts[5]['status'], False)
        pts = T.scatter_points(State(), 'implausible')
        self.assertAlmostEqual(pts[5]['y'], 0.2)
        self.assertTrue(T.has_judgements(State()))
        self.assertFalse(T.has_judgements(NoPerfState()))


class Harness(App):
    def __init__(self, state):
        super().__init__()
        self.state = state

    def on_mount(self):
        self.push_screen(T.TradeoffsScreen())


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class ScreenTest(unittest.IsolatedAsyncioTestCase):
    def content(self, screen, selector):
        return plain(screen.query_one(selector).content)

    async def test_screen_plot_table_and_budget(self):
        app = Harness(State())
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            self.assertIsInstance(screen, T.TradeoffsScreen)
            table = screen.query_one('#tradeoffs', DataTable)
            self.assertEqual(table.row_count, 6)
            self.assertEqual([str(c.label) for c in table.ordered_columns],
                             list(T.TABLE_COLUMNS))
            plot = self.content(screen, '#plot')
            self.assertIn('Q4_K_M', plot)
            self.assertIn('mean KLD (log)', plot)
            self.assertIn('Recommendation: Q4_K_M on cpu', self.content(screen, '#recommend'))
            self.assertIn('Q8_0 on cpu', self.content(screen, '#recommend'))
            screen.query_one('#budget', Input).value = '5'
            await pilot.pause()
            rec = self.content(screen, '#recommend')
            self.assertIn('Q4_K_M on cpu', rec)
            self.assertIn('4.00 GB', rec)
            screen.query_one('#budget', Input).value = '1'
            await pilot.pause()
            self.assertIn('no passing quant fits', self.content(screen, '#recommend'))
            screen.query_one('#budget', Input).value = 'oops'
            await pilot.pause()
            self.assertIn('enter a memory budget', self.content(screen, '#recommend'))

    async def test_metric_toggle(self):
        app = Harness(State())
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            await pilot.press('m')
            await pilot.pause()
            self.assertEqual(screen.metric, 'implausible')
            self.assertIn('implausible rate', self.content(screen, '#title'))
            await pilot.press('m')
            await pilot.pause()
            self.assertEqual(screen.metric, 'kld')
        app = Harness(State(with_judgements=False))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press('m')
            await pilot.pause()
            self.assertEqual(app.screen.metric, 'kld')

    async def test_size_only_note(self):
        app = Harness(NoPerfState())
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            self.assertIn('No performance data recorded', self.content(screen, '#note'))
            self.assertEqual(screen.query_one('#tradeoffs', DataTable).row_count, 6)
            self.assertIn('Q8_0 on cpu', self.content(screen, '#recommend'))

    def test_app_binding(self):
        from quantcheck.tui.app import QuantCheckApp
        binds = {b.key: b.action for b in QuantCheckApp.BINDINGS}
        self.assertEqual(binds.get('s'), 'tradeoffs')

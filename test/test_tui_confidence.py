"""Confidence of gated rows (outcomes, implausible, template), the per-row
uncertainty cache and its invalidation, and the width-aware verdict footer."""
import io
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

from quantcheck import metrics  # noqa: E402
from quantcheck.tui import render as R  # noqa: E402
from quantcheck.tui import state as tstate  # noqa: E402
from quantcheck.tui import tradeoffs as T  # noqa: E402
from test_tui_tradeoffs import Harness, State as StubState  # noqa: E402

HAVE_TEXTUAL = True
try:
    from textual.app import App
    from textual.widgets import Input
except Exception:                                                        # pragma: no cover
    HAVE_TEXTUAL = False
    App = Input = object


def plain(renderable, width=200):
    from rich.console import Console
    con = Console(width=width, record=True, file=io.StringIO(), color_system=None)
    con.print(renderable)
    return con.export_text()


KEY = ('Q4_K_M', 'cpu')


def thresholds(**over):
    base = {'marginThreshold': 0.6931471805599453, 'maxKld': 0.02,
            'maxConfidentFlipRate': 0.05, 'maxOutcomeRegressions': {'default': 0, 'presets': {}},
            'requireTemplateMatch': False, 'maxImplausibleRate': None, 'gate': 'default'}
    base.update(over)
    return base


def run_start(thr, quants=('Q4_K_M',), backends=('cpu',)):
    return {'type': 'run_start', 'seq': 0, 't': 0.0, 'format': 'quantcheck-events/1', 'models': {},
            'reference': 'BF16', 'quants': list(quants), 'backends': list(backends),
            'thresholds': thr,
            'provenance': {'workloads': [{'file': 'qa.jsonl', 'cases': 3}]}, 'out': None}


def position(quant='Q4_K_M', backend='cpu', prompt=0, index=0, kld=0.001, flip=None):
    return {'type': 'position', 'seq': 0, 't': 1.0, 'quant': quant, 'backend': backend,
            'prompt': prompt, 'label': f'p{prompt}', 'index': index, 'token': 1, 'refToken': 1,
            'refText': 'a', 'quantToken': 1, 'quantText': 'a', 'refMargin': 0.1, 'flip': flip,
            'kld': kld, 'refTop': {'ids': [1], 'logprobs': [-0.1], 'text': ['a']},
            'quantTop': {'ids': [1], 'logprobs': [-0.1], 'text': ['a']}}


def case(cls='unchanged_pass', preset='qa', ident='c0', quant='Q4_K_M', backend='cpu'):
    return {'type': 'case', 'seq': 0, 't': 2.0, 'quant': quant, 'backend': backend,
            'preset': preset, 'id': ident, 'refPass': cls in ('regression', 'unchanged_pass'),
            'quantPass': cls in ('improvement', 'unchanged_pass'), 'class': cls,
            'firstDivergence': 0, 'divergenceKind': 'token', 'refMargin': 1.0,
            'refText': 'a', 'quantText': 'b'}


def judgement(tokens=100, implausible=0, quant='Q4_K_M', backend='cpu'):
    return {'type': 'judgement', 'seq': 0, 't': 2.5, 'quant': quant, 'backend': backend,
            'kind': 'prompt', 'prompt': 0, 'preset': None, 'id': None, 'texts': [], 'classes': [],
            'flags': [],
            'summary': {'tokens': tokens, 'ok': tokens - implausible, 'unusual': 0,
                        'implausible': implausible, 'implausibleRate': implausible / tokens,
                        'acceptance': 0.9, 'refNll': 1.0}, 'truncated': False}


def verdict(failures=(), quants=('Q4_K_M',)):
    fails = list(failures)
    by_quant = {q: {'passed': not any(f.get('quant') == q for f in fails),
                    'failures': [f for f in fails if f.get('quant') == q]} for q in quants}
    passed = all(x['passed'] for x in by_quant.values())
    return {'type': 'verdict', 'seq': 99, 't': 3.0, 'gated': True, 'passed': passed,
            'quants': by_quant, 'smallestQuant': None, 'exitCode': 0 if passed else 1,
            'backends': None}


def failure(metric, **fields):
    return dict({'quant': 'Q4_K_M', 'metric': metric}, **fields)


def build(thr, *, cases=(), failures=(), judgements=(), quants=('Q4_K_M',)):
    """A gated run: 2 prompts x 5 clean positions (clear pass on KLD and flips)."""
    st = tstate.RunState()
    st.apply(run_start(thr, quants=quants))
    seq = 1
    for quant in quants:
        for prompt in range(2):
            for index in range(5):
                ev = dict(position(quant=quant, prompt=prompt, index=index), seq=seq)
                seq += 1
                st.apply(ev)
    for ev in list(cases) + list(judgements):
        st.apply(dict(ev, seq=seq))
        seq += 1
    st.apply(dict(verdict(failures, quants=quants), seq=seq))
    return st


def labels(st, key=KEY):
    return {(c['metric'], c.get('preset')): c['confidence'] for c in st.checks_for(key)}


class OutcomeConfidenceTest(unittest.TestCase):
    def test_outcome_only_failure_is_a_clear_fail(self):
        thr = thresholds(maxOutcomeRegressions={'default': 0, 'presets': {'qa': 1}})
        cases = [case('regression', 'qa', 'c0'), case('regression', 'qa', 'c1'),
                 case('unchanged_pass', 'fmt', 'f0')]
        st = build(thr, cases=cases, failures=[failure(
            'outcome_regressions', preset='qa', value=2, threshold=1)])
        got = labels(st)
        self.assertEqual(got[('kld', None)], 'clear pass')
        self.assertEqual(got[('outcome_regressions', 'qa')], 'clear fail')
        self.assertEqual(got[('outcome_regressions', 'fmt')], 'clear pass')
        self.assertEqual(st.confidence_for(KEY), 'clear fail')
        self.assertEqual(T.row_info(st, KEY)['confidence'], 'clear fail')
        text = plain(R.verdict_bar(st, True))
        self.assertIn('Q4_K_M clear fail', text)
        self.assertNotIn('Q4_K_M clear pass', text)
        self.assertIn('outcome_regressions [qa]', text)
        compact = plain(R.verdict_bar(st, True, compact=True))
        self.assertIn('Q4_K_M clear fail', compact)
        self.assertNotIn('clear pass', compact)

    def test_strict_gate_uses_net_regressions(self):
        strict = thresholds(gate='strict',
                            maxOutcomeRegressions={'default': None, 'presets': {'qa': 2}})
        cases = [case('regression', 'qa', f'r{i}') for i in range(5)] + \
                [case('improvement', 'qa', f'i{i}') for i in range(5)]
        st = build(strict, cases=cases)
        check = [c for c in st.checks_for(KEY) if c['metric'] == 'outcome_regressions'][0]
        self.assertEqual((check['preset'], check['value'], check['threshold']), ('qa', 0, 2))
        self.assertAlmostEqual(check['mcnemarPValue'], metrics.mcnemar_exact_p(5, 5), places=15)
        self.assertEqual(check['confidence'], 'clear pass')
        self.assertEqual(st.confidence_for(KEY), 'clear pass')

    def test_strict_borderline_and_default_raw_regressions(self):
        cases = [case('regression', 'qa', f'r{i}') for i in range(8)] + \
                [case('improvement', 'qa', 'i0')]
        reg = {'default': None, 'presets': {'qa': 7}}
        strict = build(thresholds(gate='strict', maxOutcomeRegressions=reg), cases=cases,
                       failures=[failure('outcome_regressions', preset='qa', value=7, threshold=7,
                                         confidence='borderline')])
        check = [c for c in strict.checks_for(KEY) if c['metric'] == 'outcome_regressions'][0]
        self.assertEqual((check['value'], check['confidence']), (7, 'borderline'))
        self.assertEqual(strict.confidence_for(KEY), 'borderline')
        default = build(thresholds(maxOutcomeRegressions=reg), cases=cases,
                        failures=[failure('outcome_regressions', preset='qa', value=8, threshold=7)])
        check = [c for c in default.checks_for(KEY) if c['metric'] == 'outcome_regressions'][0]
        self.assertEqual((check['value'], check['confidence']), (8, 'clear fail'))
        self.assertEqual(default.confidence_for(KEY), 'clear fail')

    def test_missing_case_events_never_clear_pass_a_failed_preset(self):
        thr = thresholds(maxOutcomeRegressions={'default': 1, 'presets': {}})
        st = build(thr, failures=[failure('outcome_regressions', preset='ghost', value=3,
                                          threshold=1)])
        got = labels(st)
        self.assertEqual(got[('outcome_regressions', 'ghost')], 'borderline')
        self.assertEqual(st.confidence_for(KEY), 'borderline')
        text = plain(R.verdict_bar(st, True))
        self.assertIn('Q4_K_M borderline', text)
        self.assertNotIn('Q4_K_M clear pass', text)

    def test_template_mismatch_failure_rules_out_clear_pass(self):
        thr = thresholds(requireTemplateMatch=True)
        st = build(thr, failures=[failure('chat_template_mismatch', value='aaaa', threshold='bbbb')])
        got = labels(st)
        self.assertEqual(got[('chat_template_mismatch', None)], 'clear fail')
        self.assertEqual(st.confidence_for(KEY), 'clear fail')

    def test_implausible_rate_check_and_missing_evidence(self):
        thr = thresholds(maxImplausibleRate=0.05)
        bad = build(thr, judgements=[judgement(tokens=100, implausible=10)],
                    failures=[failure('implausible_rate', value=0.1, threshold=0.05)])
        self.assertEqual(labels(bad)[('implausible_rate', None)], 'clear fail')
        self.assertEqual(bad.confidence_for(KEY), 'clear fail')
        # A poor outcome answer changes the combined display rate, not the fidelity gate.
        poor_case = dict(judgement(tokens=100, implausible=20), kind='case', preset='qa', id='c1')
        good = build(thr, judgements=[judgement(tokens=100, implausible=1), poor_case])
        self.assertGreater(good.judgement_summary(KEY)['implausibleRate'], 0.05)
        self.assertEqual(labels(good)[('implausible_rate', None)], 'clear pass')
        self.assertEqual(good.confidence_for(KEY), 'clear pass')
        failed = build(thr, failures=[failure('implausible_rate', value=None, threshold=0.05)])
        self.assertEqual(failed.confidence_for(KEY), 'clear fail')
        unevidenced = build(thr)                 # no judgement events, gate passed
        self.assertEqual(labels(unevidenced)[('implausible_rate', None)], 'borderline')
        self.assertEqual(unevidenced.confidence_for(KEY), 'borderline')

    def test_passing_row_with_clear_outcomes(self):
        thr = thresholds(maxOutcomeRegressions={'default': 0, 'presets': {'qa': 1}})
        st = build(thr, cases=[case('unchanged_pass', 'qa', 'c0')])
        self.assertEqual(set(labels(st).values()), {'clear pass'})
        self.assertEqual(st.confidence_for(KEY), 'clear pass')


class CacheTest(unittest.TestCase):
    def counting(self):
        calls = []
        real = metrics.prompt_uncertainty

        def wrapper(*a, **k):
            calls.append(1)
            return real(*a, **k)
        return calls, mock.patch.object(tstate.metrics, 'prompt_uncertainty', side_effect=wrapper)

    def test_repeated_reads_compute_once_per_row(self):
        st = build(thresholds())
        calls, patch = self.counting()
        with patch:
            for _ in range(3):
                st.uncertainty_for(KEY)
                st.checks_for(KEY)
                st.confidence_for(KEY)
                T.table_rows(st)
        self.assertEqual(len(calls), 1)

    def test_new_positions_invalidate_only_their_row(self):
        st = build(thresholds(), quants=('Q4_K_M', 'Q8_0'))
        other = ('Q8_0', 'cpu')
        calls, patch = self.counting()
        with patch:
            st.uncertainty_for(KEY)
            st.uncertainty_for(other)
            self.assertEqual(len(calls), 2)
            st.apply(dict(position(prompt=2, index=0), seq=500))
            st.uncertainty_for(other)
            self.assertEqual(len(calls), 2)               # the other row stays cached
            first = st.uncertainty_for(KEY)
            self.assertEqual(len(calls), 3)
            self.assertEqual(st.uncertainty_for(KEY), first)
            self.assertEqual(len(calls), 3)

    def test_outcomes_dont_invalidate_prompt_bootstrap(self):
        st = build(thresholds())
        calls, patch = self.counting()
        with patch:
            st.checks_for(KEY)
            st.apply(dict(case('regression', 'qa', 'late'), seq=501))
            self.assertEqual(st.confidence_for(KEY), 'clear fail')
            self.assertEqual(len(calls), 1)

    def test_checks_invalidate_on_cases_and_new_positions(self):
        st = build(thresholds())
        computed = []
        orig = st._compute_checks

        def wrapped(*a, **k):
            computed.append(1)
            return orig(*a, **k)
        st._compute_checks = wrapped
        st.checks_for(KEY)
        st.checks_for(KEY)
        self.assertEqual(len(computed), 1)
        st.apply(dict(case('regression', 'qa', 'late'), seq=501))
        st.checks_for(KEY)
        self.assertEqual(len(computed), 2)
        st.apply(dict(position(prompt=2, index=0), seq=502))
        st.checks_for(KEY)
        self.assertEqual(len(computed), 3)

    def test_threshold_and_floor_changes_invalidate(self):
        thr = thresholds()
        st = build(thr)
        calls, patch = self.counting()
        with patch:
            st.checks_for(KEY)
            st.uncertainty_for(KEY)
            self.assertEqual(len(calls), 1)
            # a noise floor changes the effective KLD floor and margin threshold
            st.noise_floor = {'kldMeanMax': 0.0005, 'flipMaxMargin': 0.6931471805599453}
            floored = st.uncertainty_for(KEY)
            self.assertEqual(len(calls), 2)
            self.assertAlmostEqual(floored['kldCi']['low'], 0.0005, places=9)   # 0.001 - floor
            st.uncertainty_for(KEY)
            self.assertEqual(len(calls), 2)
            st.checks_for(KEY)
            self.assertEqual(len(calls), 2)                       # checks reuse the CI
            # a changed threshold recomputes the checks, not the bootstrap
            st.start = dict(st.start, thresholds=dict(thr, maxKld=0.5))
            checks = {c['metric']: c for c in st.checks_for(KEY)}
            self.assertEqual(checks['kld_above_floor']['threshold'], 0.5)
            self.assertEqual(checks['kld_above_floor']['confidence'], 'clear pass')
            self.assertEqual(len(calls), 2)


class CountingState(StubState):
    """Tradeoffs stub state whose state changes can be simulated."""

    def __init__(self):
        super().__init__()
        self.events = []
        self.structure = 1
        self.unc_calls = 0
        self.checks_calls = 0

    def uncertainty_for(self, key):
        self.unc_calls += 1
        return super().uncertainty_for(key)

    def confidence_for(self, key):
        self.checks_calls += 1
        return super().confidence_for(key)


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class ScreenCacheTest(unittest.IsolatedAsyncioTestCase):
    async def test_budget_keystrokes_reuse_rows_and_state_changes_refresh(self):
        state = CountingState()
        app = Harness(state)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            screen = app.screen
            n = len(state.order)
            self.assertEqual(state.unc_calls, n)          # one computation per row
            self.assertEqual(state.checks_calls, n)
            for budget in ('5', '1', 'oops', ''):
                screen.query_one('#budget', Input).value = budget
                await pilot.pause()
            self.assertEqual(state.unc_calls, n)          # no recompute on budget changes
            self.assertEqual(state.checks_calls, n)
            state.events.append({'type': 'verdict'})      # the run changed
            screen.refresh_data()
            self.assertEqual(state.unc_calls, 2 * n)      # recomputed once per row


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class FooterWidthTest(unittest.IsolatedAsyncioTestCase):
    async def verdict_at(self, size):
        import test_tui as tt
        from quantcheck.tui import sources as tsources
        from quantcheck.tui.app import QuantCheckApp
        evs, opts = tt.replay_opts(tt.FIXTURE)
        app = tt.quiet(QuantCheckApp(tsources.ReplaySource(evs, speed=None, origin=opts['origin']),
                                     opts))
        async with app.run_test(size=size) as pilot:
            end = time.monotonic() + 20
            while not app.finished and time.monotonic() < end:
                await pilot.pause(0.05)
            await pilot.pause()
            text = tt.plain(app.query_one('#verdict').content)
            await pilot.press('q')
        return text

    async def test_verdict_footer_is_compact_only_when_narrow(self):
        narrow = await self.verdict_at((100, 30))
        self.assertIn('smallest passing quant Q8_0', narrow)
        self.assertNotIn('passing on every backend', narrow)
        self.assertNotIn('cuda PASS', narrow)
        wide = await self.verdict_at((160, 40))
        self.assertIn('smallest passing quant Q8_0', wide)
        self.assertIn('passing on every backend Q8_0', wide)
        self.assertIn('cuda PASS (Q8_0)', wide)


if __name__ == '__main__':
    unittest.main()

"""Tests for the reference-judged answer view of the TUI output viewer
(DiffScreen default, v cycling, n/N flag navigation, fallback message) and the
grid's Implausible column.

    python -X utf8 -m unittest discover -s test -p "test_tui*.py"
"""
import contextlib
import math
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import test_tui as tt  # noqa: E402
from quantcheck.tui import diff as D  # noqa: E402
from quantcheck.tui import render as R  # noqa: E402
from quantcheck.tui import screens as S  # noqa: E402
from quantcheck.tui.state import RunState  # noqa: E402

HAVE_TEXTUAL = tt.HAVE_TEXTUAL
plain = tt.plain

GENS = [
    {'prompt': 0, 'label': 'p0', 'promptText': 'What is 2 + 2?',
     'refText': 'The answer is four.', 'quantText': 'The answer is five.',
     'firstDivergence': 3, 'truncated': False},
    {'prompt': 1, 'label': 'p1', 'promptText': 'Second prompt',
     'refText': 'alpha beta gamma', 'quantText': 'alpha X gamma Y',
     'firstDivergence': 1, 'truncated': False},
]

TEXTS = ['The', ' answer', ' is', ' five', '.', ' Really', '?']
CLASSES = ['ok', 'ok', 'ok', 'implausible', 'ok', 'unusual', 'ok']
FLAGS = [
    {'index': 3, 'refLogprob': -6.9, 'ratio': 0.004,
     'alternatives': [{'text': ' four', 'logprob': -0.05}, {'text': ' five', 'logprob': -6.9}]},
    {'index': 5, 'refLogprob': -2.4, 'ratio': 0.04,
     'alternatives': [{'text': ' Right', 'logprob': -0.1}, {'text': ' Really', 'logprob': -2.4}]},
]
SUMMARY = {'tokens': 7, 'ok': 5, 'unusual': 1, 'implausible': 1, 'implausibleRate': 1 / 7,
           'acceptance': 0.97, 'refNll': math.log(1.8)}
JUDGEMENT = {'texts': TEXTS, 'classes': CLASSES, 'flags': FLAGS, 'summary': SUMMARY,
             'truncated': False}


def base_events():
    """The fixture without generation or judgement events: a replay from before
    either was recorded."""
    out = [dict(e) for e in tt.fixture_events() if e['type'] not in ('generation', 'judgement')]
    for i, e in enumerate(out):
        e['seq'] = i
    return out


def app_for(evs=None, **opts):
    from quantcheck.tui.app import QuantCheckApp
    evs, o = tt.replay_opts(evs if evs is not None else tt.FIXTURE, **opts)
    return tt.quiet(QuantCheckApp(tt.tsources.ReplaySource(evs, speed=None, origin=o['origin']), o))


@contextlib.contextmanager
def patch_judgements(prompts=None, cases=None, summary=None, active=True):
    """Class-level stubs of the RunState judgement API (the data may not exist yet)."""
    prompts = prompts or {}
    cases = cases or {}

    def judgement_for(self, key, kind, ident):
        if kind == 'case':
            return cases.get((key, tuple(ident)))
        return prompts.get((key, ident))

    def judgement_summary(self, key):
        return summary.get(key) if isinstance(summary, dict) else summary

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(
            RunState, 'has_judgements', new_callable=mock.PropertyMock,
            return_value=active, create=True))
        stack.enter_context(mock.patch.object(RunState, 'judgement_for', judgement_for, create=True))
        stack.enter_context(mock.patch.object(
            RunState, 'judgement_summary', judgement_summary, create=True))
        yield


class TestJudgedRender(unittest.TestCase):
    def test_classes_map_to_styles(self):
        view = D.judged(TEXTS, CLASSES, width=200)
        self.assertEqual(view.plain, ''.join(TEXTS))
        plain_text = view.renderable.plain
        styled = {}
        for span in view.renderable.spans:
            styled.setdefault(span.style, []).append(plain_text[span.start:span.end])
        self.assertNotIn(None, styled)
        self.assertEqual(''.join(styled[R.JUDGE_STYLE['implausible']]), ' five')
        self.assertEqual(''.join(styled[R.JUDGE_STYLE['unusual']]), ' Really')
        self.assertEqual(set(styled), {R.JUDGE_STYLE['implausible'], R.JUDGE_STYLE['unusual']})
        self.assertEqual(view.token_lines, [0] * len(TEXTS))
        # the style constants reuse the render colour language
        self.assertEqual(R.JUDGE_STYLE['implausible'], R.CONFIDENT_STYLE)
        self.assertIn(R.AMBER, R.JUDGE_STYLE['unusual'])
        self.assertIsNone(R.JUDGE_STYLE['ok'])

    def test_wrapped_text_keeps_token_lines(self):
        texts = ['word' + str(i) + ' ' for i in range(40)]
        view = D.judged(texts, ['ok'] * len(texts), width=30)
        self.assertGreater(len(view.lines), 1)
        self.assertTrue(all(D.cell_len(line) <= 30 for line in view.lines))
        self.assertEqual(len(view.token_lines), len(texts))
        self.assertEqual(view.token_lines, sorted(view.token_lines))
        self.assertTrue(all(0 <= line < len(view.lines) for line in view.token_lines))
        self.assertEqual(D.judged([], [], width=40).plain, D.EMPTY)

    def test_summary_line(self):
        line = R.judge_summary({'tokens': 214, 'ok': 207, 'unusual': 5, 'implausible': 2,
                                'implausibleRate': 2 / 214, 'acceptance': 0.97,
                                'refNll': math.log(1.8)}).plain
        self.assertEqual(line, '2 implausible · 5 unusual of 214 tokens · '
                               '97% accepted by the reference · reference perplexity 1.8')
        self.assertIn('no reference judgement', R.judge_summary(None).plain)
        self.assertIn('answer truncated', R.judge_summary(SUMMARY, truncated=True).plain)
        self.assertIn('no reference judgement recorded', R.judge_summary({}).plain)

    def test_legend_and_flag_line(self):
        legend = R.judge_legend().plain
        for word in ('ok', 'unusual', 'implausible', 'not ground truth'):
            self.assertIn(word, legend)
        line = R.judge_flag_line(FLAGS[0], 0, 2, TEXTS, CLASSES).plain
        self.assertIn('flag 1/2', line)
        self.assertIn('" five"', line)
        self.assertIn('implausible', line)
        self.assertIn('ratio 0.004 vs the reference top pick', line)
        self.assertIn('" four"', line)
        self.assertIn('95.1%', line)
        self.assertIn('context', line)
        self.assertIn('The answer is five', line)
        second = R.judge_flag_line(FLAGS[1], 1, 2, TEXTS, CLASSES).plain
        self.assertIn('flag 2/2', second)
        self.assertIn('" Really"', second)
        self.assertIn('unusual', second)

    def test_implausible_metric_and_activity(self):
        self.assertEqual(R.METRIC_LABEL['implausible_rate'], 'implausible tokens')
        self.assertEqual(R.failure_text({'metric': 'implausible_rate', 'value': 0.025,
                                         'threshold': 0.01}),
                         'implausible tokens 2.50% > 1.00%')
        state = types.SimpleNamespace(
            error=None, verdict=None, t=1.5, rows={},
            stage={'stage': 'judge', 'quant': 'Q4_K_M', 'backend': 'cuda', 'preset': None,
                   'total': 4, 'done': 2, 'status': 'start'})
        line = R.activity(state, '', False).plain
        self.assertIn('judging Q4_K_M on cuda', line)
        self.assertIn('2/4 answers', line)

    def test_grid_columns_follow_has_judgements(self):
        def state(has, rate=None, limit=None):
            thr = {} if limit is None else {'maxImplausibleRate': limit}
            return types.SimpleNamespace(
                has_judgements=has, finished=True, presets=['exact'], thresholds=thr,
                judgement_summary=(lambda key: {'implausibleRate': rate}))

        without = [c for _, c in R.grid_columns(state(False), wide=True)]
        self.assertNotIn('Implausible', without)
        with_j = R.grid_columns(state(True), wide=True)
        self.assertIn(('judge', 'Implausible'), with_j)
        self.assertIn(('judge', 'Impl.'), R.grid_columns(state(True), wide=False))
        row = types.SimpleNamespace(quant='Q4_K_M', backend='cuda')
        self.assertEqual(R.judge_cell(row, state(True, rate=0.035, limit=0.02)).plain, '  3.5%')
        self.assertIn(R.RED, str(R.judge_cell(row, state(True, rate=0.035, limit=0.02)).style))
        self.assertEqual(R.judge_cell(row, state(True, rate=0.01, limit=0.02)).style, R.AMBER)
        self.assertEqual(R.judge_cell(row, state(True, rate=0.0)).style, R.MUTED)
        self.assertEqual(R.judge_cell(row, state(True)).plain, '—')


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class TestJudgedScreen(tt.Cwd, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import asyncio
        asyncio.get_running_loop().slow_callback_duration = 5

    async def finish(self, pilot, app, timeout=20):
        end = time.monotonic() + timeout
        while not app.finished:
            if time.monotonic() > end:
                self.fail('replay did not finish')
            await pilot.pause(0.05)
        await pilot.pause()

    async def select(self, pilot, app, key):
        from textual.widgets import DataTable
        app.query_one('#grid', DataTable).move_cursor(row=app.state.order.index(key))
        await pilot.pause()
        self.assertEqual(app.selected, key)

    def prompt_judgements(self, key):
        return {(key, p): JUDGEMENT for p in (0, 1)}

    async def test_judged_view_is_default_with_styles_and_flags(self):
        app = app_for(base_events())
        app.state.generations_for = lambda key: GENS
        key = ('Q3_K_M', 'cuda')
        with patch_judgements(prompts=self.prompt_judgements(key)):
            async with app.run_test(size=(100, 30)) as pilot:
                await self.finish(pilot, app)
                await self.select(pilot, app, key)
                await pilot.press('c')
                screen = app.screen
                self.assertIsInstance(screen, S.DiffScreen)
                self.assertEqual(screen.mode, 'judged')
                self.assertIn('reference-judged', plain(screen.query_one('#title').content))
                text = plain(screen.query_one('#detail').content)
                self.assertIn('1 implausible', text)
                self.assertIn('1 unusual of 7 tokens', text)
                self.assertIn('97% accepted by the reference', text)
                self.assertIn('reference perplexity 1.8', text)
                self.assertIn('not ground truth', text)
                self.assertIn('The answer is five', text.replace('\n', ''))
                # classes -> styles on the judged answer
                view = screen.judged_view
                self.assertIsNotNone(view)
                styles = {s.style for s in view.renderable.spans}
                self.assertIn(R.JUDGE_STYLE['implausible'], styles)
                self.assertIn(R.JUDGE_STYLE['unusual'], styles)
                # pinned detail line for the current flag
                flag = app.screen.query_one('#judge-flag')
                self.assertTrue(flag.display)
                line = plain(flag.content)
                self.assertIn('flag 1/2', line)
                self.assertIn('" five"', line)
                self.assertIn('ratio 0.004', line)
                self.assertIn('95.1%', line)
                # n / N step through flagged tokens and wrap
                await pilot.press('n')
                self.assertEqual(screen.flag_index, 1)
                self.assertIn('flag 2/2', plain(flag.content))
                self.assertIn('" Really"', plain(flag.content))
                await pilot.press('n')
                self.assertEqual(screen.flag_index, 0)
                self.assertIn('flag 1/2', plain(flag.content))
                await pilot.press('N')
                self.assertEqual(screen.flag_index, 1)
                # v cycles judged -> side-by-side -> inline -> judged
                await pilot.press('v')
                self.assertEqual(screen.mode, 'side')
                self.assertFalse(flag.display)
                text = plain(screen.query_one('#detail').content)
                self.assertIn('Reference', text)
                self.assertIn('Q3_K_M on cuda', text)
                self.assertIn('change', text)
                await pilot.press('v')
                self.assertEqual(screen.mode, 'inline')
                await pilot.press('v')
                self.assertEqual(screen.mode, 'judged')
                self.assertIn('reference-judged', plain(screen.query_one('#title').content))
                await pilot.press('escape')
                await pilot.press('q')

    async def test_case_judged_keeps_check_facts(self):
        app = app_for(base_events())
        key = ('Q5_K_M', 'cuda')
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            await self.select(pilot, app, key)
            await pilot.press('o')
            await pilot.press('o')
            regs = app.state.cases_for(key, 'regressions')
            case = regs[0]
            cases = {(key, (case['preset'], case['id'])): JUDGEMENT}
            with patch_judgements(cases=cases):
                await pilot.press('enter')
                screen = app.screen
                self.assertIsInstance(screen, S.DiffScreen)
                self.assertEqual(screen.mode, 'judged')
                text = plain(screen.query_one('#detail').content)
                self.assertIn('REGRESSION', text)
                self.assertIn(f"{case['preset']} / {case['id']}", text)
                self.assertIn('check', text)
                self.assertIn('diverges', text)
                self.assertIn('1 implausible', text)
                self.assertNotIn('Reference judgement was not recorded', text)
                await pilot.press('escape')
            await pilot.press('escape')
            await pilot.press('q')

    async def test_fallback_without_judgement(self):
        app = app_for(base_events())
        app.state.generations_for = lambda key: GENS
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            await self.select(pilot, app, ('Q3_K_M', 'cuda'))
            await pilot.press('c')
            screen = app.screen
            self.assertIsInstance(screen, S.DiffScreen)
            self.assertEqual(screen.mode, 'inline')
            text = plain(screen.query_one('#detail').content)
            self.assertIn('Reference judgement was not recorded for this run', text)
            self.assertIn('first different character', text)
            self.assertEqual(screen.available_modes(), ['side', 'inline'])
            self.assertFalse(screen.query_one('#judge-flag').display)
            await pilot.press('v')
            self.assertEqual(screen.mode, 'side')
            self.assertIn('Reference judgement was not recorded for this run',
                          plain(screen.query_one('#detail').content))
            await pilot.press('v')
            self.assertEqual(screen.mode, 'inline')
            await pilot.press('escape')
            await pilot.press('q')

    async def test_grid_shows_implausible_column_only_with_judgements(self):
        from textual.widgets import DataTable
        key = ('Q3_K_M', 'cuda')
        summary = {key: {'tokens': 200, 'implausible': 7, 'unusual': 2,
                         'implausibleRate': 0.035, 'acceptance': 0.9}}
        app = app_for(base_events())
        async with app.run_test(size=(140, 40)) as pilot:
            await self.finish(pilot, app)
            await pilot.pause(0.1)
            table = app.query_one('#grid', DataTable)
            labels = [str(c.label) for c in table.ordered_columns]
            self.assertNotIn('Implausible', labels)
            self.assertNotIn('judge', [c.key.value for c in table.ordered_columns])
            await pilot.press('q')
        app = app_for(base_events())
        with patch_judgements(summary=summary):
            async with app.run_test(size=(140, 40)) as pilot:
                await self.finish(pilot, app)
                await pilot.pause(0.1)
                table = app.query_one('#grid', DataTable)
                labels = [str(c.label) for c in table.ordered_columns]
                self.assertIn('Implausible', labels)
                cell = table.get_cell('Q3_K_M|cuda', 'judge')
                self.assertIn('3.5%', plain(cell))
                self.assertIn(R.AMBER, str(cell.style))
                await pilot.press('q')
        app = app_for(base_events())
        with patch_judgements(summary=summary):
            async with app.run_test(size=(100, 30)) as pilot:
                await self.finish(pilot, app)
                await pilot.pause(0.1)
                table = app.query_one('#grid', DataTable)
                self.assertIn('Impl.', [str(c.label) for c in table.ordered_columns])
                await pilot.press('q')


if __name__ == '__main__':
    unittest.main()

"""Tests for the TUI output diff viewer: quantcheck/tui/diff.py (pure Rich),
DiffScreen navigation, the Compare entry points and old replays without
recorded generations.

    python -X utf8 -m unittest discover -s test -p "test_tui*.py"
"""
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import test_tui as tt  # noqa: E402
from quantcheck.tui import diff as D  # noqa: E402
from quantcheck.tui import screens as S  # noqa: E402
from quantcheck.tui.state import token_text  # noqa: E402

HAVE_TEXTUAL = tt.HAVE_TEXTUAL
plain = tt.plain




def old_events():
    """The fixture without generation or judgement events: a replay from before
    outputs or reference judgements were recorded."""
    out = [dict(e) for e in tt.fixture_events() if e['type'] not in ('generation', 'judgement')]
    for i, e in enumerate(out):
        e['seq'] = i
    return out


def app_for(evs=None, **opts):
    from quantcheck.tui.app import QuantCheckApp
    evs, o = tt.replay_opts(evs if evs is not None else tt.FIXTURE, **opts)
    return tt.quiet(QuantCheckApp(tt.tsources.ReplaySource(evs, speed=None, origin=o['origin']), o))


GENS = [
    {'prompt': 0, 'label': 'p0', 'promptText': 'What is 2 + 2?',
     'refText': 'The answer is four.', 'quantText': 'The answer is five.',
     'firstDivergence': 3, 'truncated': False},
    {'prompt': 1, 'label': 'p1',
     'promptText': 'line one\nline two\nline three\nline four is much longer than two lines of text at '
                   'this width and keeps going for a while so the prompt is collapsed',
     'refText': 'alpha beta gamma', 'quantText': 'alpha X gamma Y',
     'firstDivergence': 1, 'truncated': False},
]


class TestDiff(unittest.TestCase):
    def test_identical(self):
        view = D.inline('the cat sat', 'the cat sat', width=80)
        self.assertEqual((view.changes, view.first, view.plain), (0, None, 'the cat sat'))
        self.assertEqual(view.change_lines, [])
        self.assertIn('identical', D.summary_line(view).plain)
        side = D.side_by_side('the cat sat', 'the cat sat', ref_label='Reference',
                              quant_label='Q4_K_M on cuda', width=80)
        self.assertEqual(side.changes, 0)
        self.assertIn('Reference', side.lines[0])
        self.assertIn('Q4_K_M on cuda', side.lines[0])
        self.assertEqual(side.plain.count('the cat sat'), 2)
        self.assertEqual(D.side_by_side('a\nb', 'a\nb', width=60).changes, 0)

    def test_insertion(self):
        ref, quant = 'the cat sat', 'the cat sat down'
        view = D.inline(ref, quant, width=80)
        self.assertEqual(view.changes, 1)
        self.assertEqual(view.plain, quant)                       # exact text kept
        self.assertEqual(view.first, len(ref))
        self.assertIn(D.INS_STYLE, view.styles)
        self.assertNotIn(D.DEL_STYLE, view.styles)
        side = D.side_by_side(ref, quant, ref_label='Reference', quant_label='quant', width=80)
        self.assertEqual(side.changes, 1)
        self.assertEqual(len(side.change_lines), 1)
        row = side.lines[side.change_lines[0]]
        self.assertIn('▸', row)                                  # first-divergence marker
        self.assertIn('(empty)', row)
        self.assertIn('down', row)
        self.assertIn('1 change', D.summary_line(side).plain)
        self.assertIn('first different character: 11', D.summary_line(side).plain)

    def test_deletion(self):
        ref, quant = 'the cat sat down', 'the cat sat'
        view = D.inline(ref, quant, width=80)
        self.assertEqual(view.changes, 1)
        self.assertEqual(view.plain, ref)
        self.assertIn(D.DEL_STYLE, view.styles)
        self.assertNotIn(D.INS_STYLE, view.styles)
        side = D.side_by_side(ref, quant, width=80)
        row = side.lines[side.change_lines[0]]
        self.assertIn('down', row)
        self.assertIn('(empty)', row)

    def test_newlines_are_kept(self):
        view = D.inline('a\nb\nc', 'a\nb\nX', width=80)
        self.assertEqual(view.changes, 1)
        self.assertEqual(view.first, 4)
        self.assertEqual(view.plain, 'a\nb\nc X')   # removed and added words stay apart
        side = D.side_by_side('a\nb\nc', 'a\nb\nX', width=80)
        lines = side.plain.splitlines()
        self.assertEqual(lines[1].split()[0], 'a')
        self.assertEqual(lines[2].split()[0], 'b')
        self.assertIn('c', lines[3])
        self.assertIn('X', lines[3])
        self.assertEqual(D.inline('a\n\nb', 'a\n\nb', width=80).plain, 'a\n\nb')

    def test_diverged_text_reads_as_phrases(self):
        ref = 'Then compute the second derivative and finally evaluate the mixed partials'
        quant = 'We need to compute the derivative. Let us do it step by step for the mixed case'
        kinds = [b['kind'] for b in D.blocks(ref, quant)]
        self.assertLessEqual(kinds.count('change'), 3)
        self.assertTrue(all(len(b['ref'].split()) > 1 for b in D.blocks(ref, quant)
                            if b['kind'] == 'equal' and 0 < D.blocks(ref, quant).index(b)))

    def test_empty(self):
        self.assertEqual(D.inline('', '', width=80).changes, 0)
        self.assertEqual(D.inline('', '', width=80).plain, '(empty)')
        self.assertEqual(D.side_by_side('', '', width=80).plain.count('(empty)'), 2)
        added = D.inline('', 'hi', width=80)
        self.assertEqual((added.changes, added.plain), (1, 'hi'))
        removed = D.inline('hi', '', width=80)
        self.assertEqual((removed.changes, removed.plain), (1, 'hi'))
        self.assertIn(D.DEL_STYLE, removed.styles)

    def test_very_long_texts(self):
        base = ' '.join(f'word{i}' for i in range(3000))
        quant = base.replace('word1500', 'changed1500')
        start = time.monotonic()
        view = D.inline(base, quant, width=96)
        side = D.side_by_side(base, quant, ref_label='Reference', quant_label='quant', width=120)
        self.assertLess(time.monotonic() - start, 10.0)
        self.assertEqual((view.changes, side.changes), (1, 1))
        self.assertEqual(view.first, base.index('word1500'))
        self.assertTrue(all(D.cell_len(line) <= 96 for line in view.lines))
        self.assertTrue(all(D.cell_len(line) <= 120 for line in side.lines))
        self.assertIn('changed1500', view.plain.replace('\n', ''))
        self.assertIn('truncated', D.summary_line(view, truncated=True).plain)
        long_word = 'x' * 300
        wrapped = D.inline('', long_word, width=40)
        self.assertEqual(wrapped.changes, 1)
        self.assertTrue(all(D.cell_len(line) <= 40 for line in wrapped.lines))
        self.assertEqual(wrapped.plain.replace('\n', '').replace('▸ ', ''), long_word)


class FakeOutputs:
    """Stand-in for quantcheck.outputs with full (unclipped) texts."""
    doc = {'format': 'quantcheck-outputs/1'}

    @staticmethod
    def load_outputs(run_dir):
        return FakeOutputs.doc

    @staticmethod
    def full_case_texts(doc, preset, case_id, quant):
        return ('The reference answer is long. ' * 6 + 'end-ref.',
                'The quant answer differs here. ' * 6 + 'tail-quant.')

    @staticmethod
    def full_prompt_texts(doc, prompt_index, quant):
        return (f'FULL REF {prompt_index} ' + 'r' * 240, f'FULL QUANT {prompt_index} ' + 'q' * 240)


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class TestDiffScreen(tt.Cwd, unittest.IsolatedAsyncioTestCase):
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

    async def test_compare_viewer_navigation(self):
        app = app_for(old_events())
        app.state.generations_for = lambda key: GENS
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            key = ('Q3_K_M', 'cuda')
            await self.select(pilot, app, key)
            key_now, prompt = app.strip_view()
            gen = next((g for g in GENS if g['prompt'] == prompt), None)
            strip = plain(app.query_one('#strip').content)
            self.assertIn('c  Compare outputs', strip)
            if gen is not None:
                self.assertIn('› ' + gen['promptText'].splitlines()[0], strip)
            await pilot.press('c')
            screen = app.screen
            self.assertIsInstance(screen, S.DiffScreen)
            self.assertEqual(screen.mode, 'inline')                 # 100 columns: inline
            self.assertEqual(len(screen.items), len(GENS))
            text = plain(screen.query_one('#detail').content)
            shown = screen.current()
            self.assertIn(shown['promptText'].splitlines()[0], text)
            self.assertIn('change', text)
            self.assertIn('first different character', text)
            # v: side by side with column headers and both full texts
            await pilot.press('v')
            self.assertEqual(screen.mode, 'side')
            text = plain(screen.query_one('#detail').content)
            self.assertIn('Reference', text)
            self.assertIn(f'{key[0]} on {key[1]}', text)
            for word in shown['refText'].split():
                self.assertIn(word, text)
            for word in shown['quantText'].split():
                self.assertIn(word, text)
            await pilot.press('v')
            self.assertEqual(screen.mode, 'inline')
            # ←/→ step through the prompts (GENS[1] has two changes and a long prompt)
            start = screen.index
            await pilot.press('right')
            self.assertEqual(screen.index, (start + 1) % len(GENS))
            await pilot.press('left')
            self.assertEqual(screen.index, start)
            while screen.index != 1:
                await pilot.press('right')
            self.assertEqual(screen.view.changes, 2)
            self.assertIn('change 1/2', plain(screen.query_one('#detail').content))
            await pilot.press('n')
            self.assertEqual(screen.change_index, 1)
            self.assertIn('change 2/2', plain(screen.query_one('#detail').content))
            await pilot.press('n')
            self.assertEqual(screen.change_index, 0)
            await pilot.press('N')
            self.assertEqual(screen.change_index, 1)
            # t: collapsed prompt expands
            text = plain(screen.query_one('#detail').content)
            self.assertIn('more line', text)
            await pilot.press('t')
            self.assertTrue(screen.prompt_expanded)
            self.assertIn('line four', plain(screen.query_one('#detail').content))
            await pilot.press('escape')
            self.assertEqual(len(app.screen_stack), 1)
            await pilot.press('q')

    async def test_wide_screen_auto_picks_side_by_side(self):
        app = app_for(old_events())
        app.state.generations_for = lambda key: GENS
        async with app.run_test(size=(140, 40)) as pilot:
            await self.finish(pilot, app)
            await self.select(pilot, app, ('Q3_K_M', 'cuda'))
            await pilot.press('c')
            self.assertIsInstance(app.screen, S.DiffScreen)
            self.assertEqual(app.screen.mode, 'side')
            await pilot.press('q')

    async def test_old_replay_shows_not_recorded_message(self):
        app = app_for(old_events())
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            key = ('Q3_K_M', 'cuda')
            await self.select(pilot, app, key)
            await pilot.press('c')
            screen = app.screen
            self.assertIsInstance(screen, S.DiffScreen)
            text = plain(screen.query_one('#detail').content)
            self.assertIn('Full outputs were not recorded for this run', text)
            shown = screen.current()
            self.assertIsNotNone(shown['missing'])
            prompt = shown['prompt']
            ref = ''.join(token_text(p) or '' for p in app.state.positions_of(key, prompt))
            self.assertEqual(shown['refText'], ref)
            first = ref.strip()[:8]
            self.assertTrue(first, 'no reference continuation')
            self.assertIn(first, text.replace('\n', ''))
            await pilot.press('v')
            self.assertIn('Full outputs were not recorded for this run',
                          plain(screen.query_one('#detail').content))
            await pilot.press('escape')
            await pilot.press('q')

    async def test_enter_on_case_opens_diff_screen(self):
        from quantcheck.tui import render as R
        app = app_for(old_events())
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            key = ('Q5_K_M', 'cuda')
            await self.select(pilot, app, key)
            await pilot.press('o')
            self.assertIsInstance(app.screen, S.OutcomesScreen)
            await pilot.press('o')                                  # regressions only
            regs = app.state.cases_for(key, 'regressions')
            await pilot.press('enter')
            screen = app.screen
            self.assertIsInstance(screen, S.DiffScreen)
            self.assertEqual(screen.index, 0)
            self.assertEqual(len(screen.items), len(regs))
            case = regs[0]
            text = plain(screen.query_one('#detail').content)
            self.assertIn('REGRESSION', text)
            self.assertIn(f"{case['preset']} / {case['id']}", text)
            self.assertIn('"type": "exact"', text)
            self.assertIn('first different character', text)
            self.assertIn('(recomputed from the event text)', text)
            lines = [line.strip() for line in text.splitlines()]
            self.assertIn(plain(R.divergence_line(case)).strip(), lines)
            self.assertIn('Full outputs were not recorded for this run', text)
            self.assertIn(case['quantText'], text.replace('\n', ''))
            await pilot.press('right')
            self.assertEqual(screen.index, 1)
            self.assertIn(f"{regs[1]['preset']} / {regs[1]['id']}",
                          plain(screen.query_one('#title').content))
            await pilot.press('escape')
            self.assertIsInstance(app.screen, S.OutcomesScreen)
            await pilot.press('escape')
            self.assertEqual(len(app.screen_stack), 1)
            await pilot.press('q')

    async def test_full_outputs_are_used_when_recorded(self):
        app = app_for(old_events())
        app.state.generations_for = lambda key: GENS
        with mock.patch.object(S, '_outputs_module', return_value=FakeOutputs):
            async with app.run_test(size=(100, 30)) as pilot:
                await self.finish(pilot, app)
                key = ('Q5_K_M', 'cuda')
                await self.select(pilot, app, key)
                await pilot.press('o')
                await pilot.press('o')
                await pilot.press('enter')
                screen = app.screen
                self.assertIsInstance(screen, S.DiffScreen)
                shown = screen.current()
                self.assertEqual(shown['quantText'], 'The quant answer differs here. ' * 6 + 'tail-quant.')
                self.assertIsNone(shown['missing'])
                text = plain(screen.query_one('#detail').content).replace('\n', '')
                self.assertIn('tail-quant.', text)
                self.assertNotIn('Full outputs were not recorded', text)
                self.assertNotIn('Full output for this case was not recorded', text)
                await pilot.press('escape')
                await pilot.press('escape')
                await self.select(pilot, app, ('Q3_K_M', 'cuda'))
                await pilot.press('c')
                gen_screen = app.screen
                self.assertIsInstance(gen_screen, S.DiffScreen)
                item = gen_screen.current()
                self.assertEqual(item['refText'], f"FULL REF {item['prompt']} " + 'r' * 240)
                self.assertEqual(item['quantText'], f"FULL QUANT {item['prompt']} " + 'q' * 240)
                await pilot.press('q')


if __name__ == '__main__':
    unittest.main()

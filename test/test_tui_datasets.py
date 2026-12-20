"""Offline tests for the DatasetsPane setup wizard.

No GPU, no network, no model: the pane is driven through Textual's
App.run_test() pilot against tiny JSON/JSONL fixtures in a temp dir. Everything
runs against the real loaders and the real picker PathInput.

    python -m unittest test.test_tui_datasets
"""
import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck.tui import textual_available

HAVE_TEXTUAL = textual_available()
if HAVE_TEXTUAL:
    from textual.app import App
    from textual.widgets import SelectionList, TextArea
    from quantcheck.tui.datasets import TYPED_PROMPTS_FILE, DatasetsPane
    from quantcheck.tui.picker import PathInput

    class _PaneApp(App):
        def __init__(self, pane):
            super().__init__()
            self.pane = pane

        def compose(self):
            yield self.pane


class Cwd:
    """Run from the repo root: the bundled sets and presets are repo-relative."""

    def setUp(self):
        self._cwd = os.getcwd()
        os.chdir(ROOT)
        self.addCleanup(os.chdir, self._cwd)


@contextlib.asynccontextmanager
async def pane_app(**kwargs):
    pane = DatasetsPane(**kwargs)
    async with _PaneApp(pane).run_test(size=(80, 30)) as pilot:
        yield pane, pilot


def write_json(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    return path


def write_cases(path, ids, check=None, **extra):
    """A small valid raw-case workload; check defaults to an exact match."""
    check = check or {'type': 'exact', 'answer': 'A'}
    lines = [json.dumps({'id': cid, 'prompt': f'Q{cid}?', 'max_tokens': 4, 'check': check, **extra})
             for cid in ids]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def stat_sig(path):
    st = os.stat(path)
    return (st.st_mtime_ns, st.st_size)


def deselect_all(pane):
    sets = pane.query_one('#workloads', SelectionList)
    for value in list(sets.selected):
        sets.deselect(value)
    return sets


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class TestDatasetsPane(Cwd, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    # ------------------------------------------------------------ arguments()
    async def test_default_arguments_are_bundled_and_presets(self):
        async with pane_app() as (pane, _pilot):
            out = self.tmp / 'run'
            self.assertEqual(pane.arguments(out),
                             ['--prompts', 'tools/lfm3_prompts.json', '--workloads',
                              'workloads/qa-exact.jsonl', 'workloads/json-extract.jsonl',
                              'workloads/tool-calls.jsonl'])
            self.assertFalse(out.exists())     # nothing materialized for the bundled defaults

    async def test_arguments_include_custom_paths_without_touching_inputs(self):
        async with pane_app() as (pane, pilot):
            prompts = write_json(self.tmp / 'my-prompts.json', ['Hello', 'World'])
            cases = write_cases(self.tmp / 'my-cases.jsonl', ['c0', 'c1'])
            before = (stat_sig(prompts), stat_sig(cases))
            await pilot.click('#src-path')
            pane.query_one('#prompts-path', PathInput).value = str(prompts)
            self.assertEqual(pane.add_custom_workload(str(cases)), 2)
            out = self.tmp / 'run'
            argv = pane.arguments(out)
            self.assertEqual(argv[0], '--prompts')
            self.assertEqual(argv[1], str(prompts))
            self.assertIn(str(cases), argv)
            self.assertNotIn('--out', argv)    # the caller owns the output directory
            self.assertFalse(out.exists())     # no materialization needed in this mode either
            self.assertEqual(before, (stat_sig(prompts), stat_sig(cases)))   # inputs untouched

    async def test_typed_prompts_materialize_once_under_out_dir(self):
        async with pane_app() as (pane, pilot):
            await pilot.click('#src-typed')
            pane.query_one('#typed-prompts', TextArea).text = 'Hello\n\nWorld  \n'
            out = self.tmp / 'fresh'
            self.assertEqual(pane.arguments(out),
                             ['--prompts', str(out / TYPED_PROMPTS_FILE), '--workloads',
                              'workloads/qa-exact.jsonl', 'workloads/json-extract.jsonl',
                              'workloads/tool-calls.jsonl'])
            doc = json.loads((out / TYPED_PROMPTS_FILE).read_text(encoding='utf-8'))
            self.assertEqual(doc, {'prompts': [{'id': 'p0', 'prompt': 'Hello'},
                                               {'id': 'p1', 'prompt': 'World'}]})
            self.assertEqual([p.name for p in out.iterdir()], [TYPED_PROMPTS_FILE])  # nothing else copied
            sig = stat_sig(out / TYPED_PROMPTS_FILE)
            pane.arguments(out)                # second call: identical content -> no rewrite
            self.assertEqual(sig, stat_sig(out / TYPED_PROMPTS_FILE))

    async def test_engine_contract_requires_prompt_and_dataset(self):
        async with pane_app() as (pane, pilot):
            await pilot.click('#src-typed')
            pane.query_one('#typed-prompts', TextArea).text = '   \n'
            with self.assertRaisesRegex(ValueError, 'prompt'):
                pane.arguments(self.tmp / 'run')
            pane.query_one('#typed-prompts', TextArea).text = 'One prompt'
            deselect_all(pane)
            with self.assertRaisesRegex(ValueError, 'dataset'):
                pane.arguments(self.tmp / 'run')

    # --------------------------------------------------- add_custom_workload()
    async def test_add_custom_workload_rejects_duplicates(self):
        async with pane_app() as (pane, _pilot):
            cases = write_cases(self.tmp / 'own.jsonl', ['a', 'b'])
            pane.add_custom_workload(str(cases))
            self.assertIn(str(cases), pane.arguments(self.tmp / 'run'))
            for repeat in (str(cases), str(self.tmp / '..' / self.tmp.name / cases.name), 'workloads/qa-exact.jsonl'):
                with self.assertRaisesRegex(ValueError, 'already added'):
                    pane.add_custom_workload(repeat)

    async def test_duplicate_preset_and_typed_prompt_overwrite_fail_closed(self):
        async with pane_app() as (pane, pilot):
            cases = write_cases(self.tmp / 'qa-exact.jsonl', ['a', 'b'])
            pane.add_custom_workload(str(cases))
            self.assertIn('171 cases', pane.summary())
            with self.assertRaisesRegex(ValueError, 'unique'):
                pane.arguments(self.tmp)
            deselect_all(pane).select(str(cases))
            await pilot.click('#src-typed')
            pane.query_one('#typed-prompts', TextArea).text = 'example'
            target = self.tmp / TYPED_PROMPTS_FILE
            target.write_text('original', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'cannot write'):
                pane.arguments(self.tmp)
            self.assertEqual(target.read_text(encoding='utf-8'), 'original')

    async def test_unit_test_hooks_rejected_without_execution(self):
        async with pane_app() as (pane, _pilot):
            sentinel = self.tmp / 'sentinel.txt'
            hook = [sys.executable, '-c',
                    f"import pathlib; pathlib.Path({str(sentinel)!r}).write_text('ran')"]
            bad = write_cases(self.tmp / 'hooked.jsonl', ['u0'],
                              check={'type': 'unit_test', 'command': hook})
            with self.assertRaisesRegex(ValueError, 'unit_test'):
                pane.add_custom_workload(str(bad))
            self.assertFalse(sentinel.exists())     # nothing was executed
            self.assertNotIn(str(bad), pane.query_one('#workloads', SelectionList).selected)

    async def test_malformed_workloads_fail_closed(self):
        async with pane_app() as (pane, _pilot):
            bad_json = self.tmp / 'bad.jsonl'
            bad_json.write_text('{"id": "x" "prompt": "p"}\n', encoding='utf-8')
            unknown = self.tmp / 'unknown.jsonl'
            unknown.write_text(json.dumps({'id': 'x', 'prompt': 'p', 'max_tokens': 4,
                                           'check': {'type': 'exact', 'answer': 'A'},
                                           'bogus': 1}) + '\n', encoding='utf-8')
            empty = self.tmp / 'empty.jsonl'
            empty.write_text('\n', encoding='utf-8')
            for path, fragment in ((bad_json, 'invalid JSON'), (unknown, 'unknown field'),
                                   (empty, 'no cases')):
                with self.subTest(path=path.name):
                    with self.assertRaisesRegex(ValueError, fragment):
                        pane.add_custom_workload(str(path))

    async def test_custom_prompts_path_validation(self):
        async with pane_app() as (pane, pilot):
            await pilot.click('#src-path')
            bad = self.tmp / 'bad.json'
            bad.write_text('{nope', encoding='utf-8')
            empty = write_json(self.tmp / 'empty.json', [])
            for path in (bad, empty):
                pane.query_one('#prompts-path', PathInput).value = str(path)
                with self.assertRaisesRegex(ValueError, 'prompts'):
                    pane.arguments(self.tmp / 'run')
            good = write_json(self.tmp / 'good.json', {'prompts': [{'id': 'a', 'prompt': 'hi'}]})
            pane.query_one('#prompts-path', PathInput).value = str(good)
            self.assertEqual(pane.arguments(self.tmp / 'run'),
                             ['--prompts', str(good), '--workloads', 'workloads/qa-exact.jsonl',
                              'workloads/json-extract.jsonl', 'workloads/tool-calls.jsonl'])

    # --------------------------------------------------------------- summary()
    async def test_summary_states_without_raising_or_writing(self):
        async with pane_app() as (pane, pilot):
            out = self.tmp / 'run'
            self.assertIn('lfm3_prompts.json', pane.summary())
            self.assertIn('169 cases', pane.summary())      # 61 + 53 + 55 preset cases
            self.assertFalse(out.exists())                  # summary never writes
            deselect_all(pane)
            await pilot.click('#src-typed')
            self.assertIn('none selected', pane.summary())  # incomplete state: reported, not raised
            self.assertTrue(pane.summary().startswith('prompts:'))

    async def test_own_cases_instead_of_samples(self):
        async with pane_app() as (pane, pilot):
            await pilot.click('#src-typed')
            pane.query_one('#typed-prompts', TextArea).text = 'What is 2+2?'
            own = write_cases(self.tmp / 'only-own.jsonl', ['o0'])
            pane.add_custom_workload(str(own))
            deselect_all(pane).select(str(own))
            out = self.tmp / 'own-run'
            self.assertEqual(pane.arguments(out),
                             ['--prompts', str(out / TYPED_PROMPTS_FILE), '--workloads', str(own)])
            self.assertTrue((out / TYPED_PROMPTS_FILE).is_file())


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class TestDatasetsUI(Cwd, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    async def test_progressive_disclosure_and_add_feedback(self):
        async with pane_app() as (pane, pilot):
            self.assertFalse(pane.query_one('#src-path-box').display)
            self.assertFalse(pane.query_one('#src-typed-box').display)
            self.assertTrue(pane.query_one('#src-bundled-box').display)
            self.assertFalse(pane.query_one('#note').display)   # feedback stays hidden until needed
            await pilot.click('#src-typed')
            self.assertTrue(pane.query_one('#src-typed-box').display)
            self.assertFalse(pane.query_one('#src-bundled-box').display)
            self.assertIn('none typed', pane.status_text)
            await pilot.click('#add-workload')                  # empty path -> inline error, no add
            self.assertTrue(pane.query_one('#note').display)
            self.assertIn('workload', pane.note)
            self.assertEqual(len(pane.query_one('#workloads', SelectionList).selected), 3)

    async def test_compact_size_renders(self):
        pane = DatasetsPane()
        async with _PaneApp(pane).run_test(size=(74, 14)) as pilot:
            await pilot.pause()
            self.assertIn('prompts:', pane.summary())
            self.assertEqual(pane.arguments(self.tmp / 'run')[0], '--prompts')
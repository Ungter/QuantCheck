"""Offline tests for the DatasetsPane setup wizard.

No GPU, no network, no model: the pane is driven through Textual's
App.run_test() pilot against tiny JSON/JSONL fixtures in a temp dir. Everything
runs against the real loaders and the real picker PathInput.

    python -m unittest test.test_tui_datasets
"""
import asyncio
import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from quantcheck import refpack, workloads
from quantcheck.hf_datasets import PRESETS
from quantcheck.tui import textual_available
from test_hf_datasets import FakeHub, fake_commit

HAVE_TEXTUAL = textual_available()
if HAVE_TEXTUAL:
    from textual.app import App
    from textual.widgets import Button, Collapsible, Input, RadioSet, Select, SelectionList, Static, TextArea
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


async def wait_until(pilot, cond, what='state', timeout=10.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not cond():
        if loop.time() > deadline:
            raise AssertionError(f'timed out waiting for {what}')
        await pilot.pause(0.02)


def static_text(widget):
    return str(widget.content)


def options_of(select):
    return [value for _label, value in select._options if isinstance(value, str) or value is None]


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class TestHuggingFaceImport(Cwd, unittest.IsolatedAsyncioTestCase):
    """Import from Hugging Face: inspect, preview, add, materialize (mocked server)."""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def wire(self, pane):
        pane.fetch = FakeHub()
        pane.commit = fake_commit
        return pane.fetch

    async def open_section(self, pane, pilot):
        section = pane.query_one('#hf-section', Collapsible)
        if section.collapsed:
            section.collapsed = False
            await pilot.pause()
        return section

    async def press(self, pane, pilot, selector):
        # Press directly: clicks depend on layout and repeat clicks can be swallowed by the press
        # animation, which made these tests flaky on slower CI runners.
        widget = pane.query_one(selector)
        await wait_until(pilot, lambda: not widget.disabled, f'{selector} enabled')
        widget.press()
        await pilot.pause()

    async def inspect_link(self, pane, pilot, link):
        await self.open_section(pane, pilot)
        pane.query_one('#hf-link', Input).value = link
        await self.press(pane, pilot, '#hf-inspect')
        await wait_until(pilot, lambda: not pane.query_one('#hf-inspect', Button).disabled
                         and (pane._hf_info is not None or pane.hf_note.startswith('error')),
                         'inspect')

    async def use_preset(self, pane, pilot, preset_id):
        pane.query_one('#hf-preset', Select).value = preset_id
        await pilot.pause()
        dataset = next(p['dataset'] for p in PRESETS if p['id'] == preset_id)
        await wait_until(pilot, lambda: pane._hf_info is not None
                         and not pane.query_one('#hf-inspect', Button).disabled
                         and pane._hf_info['dataset'] == dataset,
                         f'preset {preset_id}')

    async def add_rows(self, pane, pilot, rows):
        pane.query_one('#hf-rows', Input).value = str(rows)
        before = len(pane._imports)
        await self.press(pane, pilot, '#hf-add')
        await wait_until(pilot, lambda: not pane.query_one('#hf-add', Button).disabled
                         and (len(pane._imports) > before or pane.hf_note.startswith('error')
                              or pane.hf_note.startswith('already')), 'add')

    # -------------------------------------------------------------- layout
    async def test_section_is_collapsed_by_default(self):
        async with pane_app() as (pane, pilot):
            section = pane.query_one('#hf-section', Collapsible)
            self.assertTrue(section.collapsed)
            self.assertFalse(pane.query_one('#hf-choices-col').display)
            await pilot.click('#hf-section CollapsibleTitle')
            await pilot.pause()
            self.assertFalse(section.collapsed)
            for widget_id in ('#hf-link', '#hf-inspect', '#hf-config', '#hf-split',
                              '#hf-prompt-field', '#hf-answer-field', '#hf-use-as', '#hf-check',
                              '#hf-rows', '#hf-add', '#hf-note'):
                self.assertTrue(pane.query_one(widget_id).display, widget_id)
            self.assertEqual(pane.query_one('#hf-check', Select).value, 'none')
            self.assertEqual(pane.query_one('#hf-use-as', Select).value, 'prompts')
            self.assertEqual(pane.query_one('#hf-rows', Input).value, '100')

    # -------------------------------------------------------------- inspect
    async def test_inspect_fills_config_split_fields_and_preview(self):
        async with pane_app() as (pane, pilot):
            hub = self.wire(pane)
            await self.inspect_link(pane, pilot, 'https://huggingface.co/datasets/cais/mmlu')
            info = static_text(pane.query_one('#hf-info', Static))
            self.assertIn('cais/mmlu', info)
            self.assertIn('abstract_algebra/test', info)
            self.assertIn('2 rows', info)
            self.assertIn(f"commit {fake_commit('cais/mmlu')['sha'][:12]}", info)
            self.assertEqual(pane.query_one('#hf-config', Select).value, 'abstract_algebra')
            self.assertEqual(pane.query_one('#hf-split', Select).value, 'test')
            self.assertEqual(options_of(pane.query_one('#hf-config', Select)),
                             ['abstract_algebra', 'all'])
            self.assertEqual(options_of(pane.query_one('#hf-split', Select)), ['test'])
            self.assertEqual(pane.query_one('#hf-prompt-field', Select).value, 'question')
            self.assertEqual(pane.query_one('#hf-answer-field', Select).value, 'answer')
            self.assertEqual(pane.query_one('#hf-choices-field', Select).value, 'choices')
            preview = static_text(pane.query_one('#hf-preview', Static))
            self.assertIn('AQ0', preview)
            self.assertIn('AQ1', preview)
            self.assertEqual(preview.count('\n'), 2)       # header + 2 rows
            self.assertEqual(pane.hf_note, '')
            self.assertEqual([c[0] for c in hub.calls], ['splits', 'info', 'first-rows'])

    async def test_gated_dataset_and_bad_link_show_inline_errors(self):
        async with pane_app() as (pane, pilot):
            hub = self.wire(pane)
            await self.inspect_link(pane, pilot, 'not a link')
            self.assertIn('error', pane.hf_note)
            self.assertIn('owner/name', pane.hf_note)
            self.assertEqual(hub.calls, [])
            await self.inspect_link(pane, pilot, 'org/gated')
            self.assertIn('gated', pane.hf_note)
            self.assertIsNone(pane._hf_info)
            self.assertFalse(pane.query_one('#hf-inspect', Button).disabled)
            self.assertTrue(pane.query_one('#hf-note', Static).has_class('error'))

    async def test_config_and_split_changes_refresh_the_preview(self):
        async with pane_app() as (pane, pilot):
            hub = self.wire(pane)
            await self.inspect_link(pane, pilot, 'cais/mmlu')
            pane.query_one('#hf-config', Select).value = 'all'
            await wait_until(pilot, lambda: pane._hf_info['config'] == 'all'
                             and pane._hf_info['split'] == 'test'
                             and not pane.query_one('#hf-inspect', Button).disabled, 'config')
            self.assertEqual(pane.query_one('#hf-split', Select).value, 'test')
            self.assertIn('MQ0', static_text(pane.query_one('#hf-preview', Static)))
            pane.query_one('#hf-split', Select).value = 'validation'
            await wait_until(pilot, lambda: pane._hf_info['split'] == 'validation'
                             and not pane.query_one('#hf-inspect', Button).disabled, 'split')
            self.assertIn('VQ', static_text(pane.query_one('#hf-preview', Static)))
            self.assertEqual(pane.query_one('#hf-answer-field', Select).value, 'answer')
            self.assertTrue(any(c[0] == 'first-rows' and c[1].get('split') == 'validation'
                                for c in hub.calls))

    # -------------------------------------------------------------- presets
    async def test_gsm8k_preset_adds_prompts_and_problem_set(self):
        async with pane_app() as (pane, pilot):
            self.wire(pane)
            await self.open_section(pane, pilot)
            await self.use_preset(pane, pilot, 'gsm8k')
            self.assertEqual(pane.query_one('#hf-link', Input).value, 'openai/gsm8k/main/test')
            self.assertEqual(pane.query_one('#hf-config', Select).value, 'main')
            self.assertEqual(pane.query_one('#hf-split', Select).value, 'test')
            self.assertEqual(pane.query_one('#hf-prompt-field', Select).value, 'question')
            self.assertEqual(pane.query_one('#hf-answer-field', Select).value, 'answer')
            self.assertEqual(pane.query_one('#hf-check', Select).value, 'number')
            self.assertEqual(pane.query_one('#hf-use-as', Select).value, 'both')
            self.assertFalse(pane.query_one('#hf-choices-col').display)
            await self.add_rows(pane, pilot, 3)
            self.assertIn('added hf-gsm8k-main-test-3-', pane.hf_note)
            key = next(iter(pane._imports))
            self.assertEqual(pane._hf_prompts_key, key)
            source = pane.query_one('#prompt-source', RadioSet)
            await wait_until(pilot, lambda: source.pressed_button is not None
                             and source.pressed_button.id == 'src-hf', 'prompt source switch')
            self.assertTrue(pane.query_one('#src-hf-box').display)
            self.assertEqual(list(pane.query_one('#hf-prompts', SelectionList).selected), [key])
            self.assertIn(key, pane.query_one('#workloads', SelectionList).selected)
            self.assertIn('3 prompts', pane.summary())
            self.assertIn('172 cases', pane.summary())       # 169 preset + 3 imported
            out = self.tmp / 'run'
            argv = pane.arguments(out)
            self.assertEqual(argv[0], '--prompts')
            self.assertEqual(Path(argv[1]).parent, out)
            self.assertTrue(Path(argv[1]).name.startswith('hf-gsm8k-main-test-3-'))
            self.assertEqual(argv[2], '--workloads')
            written = sorted(p.name for p in out.iterdir())
            self.assertEqual(len(written), 3)                # prompts + workload + meta
            hf_workload = [t for t in argv[3:] if t.startswith(str(out))]
            self.assertEqual(len(hf_workload), 1)
            doc = workloads.load_workload(hf_workload[0])
            self.assertEqual(doc['caseCount'], 3)
            self.assertEqual({c['check']['type'] for c in doc['cases']}, {'number'})
            meta_files = [p for p in out.iterdir() if p.name.endswith('.meta.json')]
            self.assertEqual(len(meta_files), 1)
            meta = json.loads(meta_files[0].read_text(encoding='utf-8'))
            self.assertEqual((meta['dataset'], meta['config'], meta['split']),
                             ('openai/gsm8k', 'main', 'test'))
            self.assertEqual(len(meta['rowIndices']), 3)
            self.assertEqual(meta['commit'], fake_commit('openai/gsm8k')['sha'])
            sig = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in out.iterdir()}
            self.assertEqual(pane.arguments(out), argv)      # second call: same paths, no rewrite
            self.assertEqual(sig, {p.name: (p.stat().st_mtime_ns, p.stat().st_size)
                                   for p in out.iterdir()})

    async def test_alpaca_preset_imports_prompts_only(self):
        async with pane_app() as (pane, pilot):
            self.wire(pane)
            await self.open_section(pane, pilot)
            await self.use_preset(pane, pilot, 'alpaca')
            self.assertEqual(pane.query_one('#hf-check', Select).value, 'none')
            self.assertEqual(pane.query_one('#hf-use-as', Select).value, 'prompts')
            self.assertEqual(pane.query_one('#hf-template', Input).value, '{instruction}\\n\\n{input}')
            await self.add_rows(pane, pilot, 2)
            self.assertIn('2 prompts', pane.summary())
            self.assertEqual(len(pane.query_one('#workloads', SelectionList).selected), 3)
            source = pane.query_one('#prompt-source', RadioSet)
            await wait_until(pilot, lambda: source.pressed_button is not None
                             and source.pressed_button.id == 'src-hf', 'prompt source switch')
            out = self.tmp / 'run'
            argv = pane.arguments(out)
            self.assertEqual(Path(argv[1]).parent, out)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             sorted([Path(argv[1]).name, Path(argv[1]).name.replace('.prompts.json', '.meta.json')]))
            entries = refpack.load_prompts_file(argv[1])
            self.assertEqual(len(entries), 2)
            self.assertTrue(all(e['prompt'].startswith('Do ') for e in entries))

    async def test_mmlu_problem_set_uses_choice_check_and_choices_field(self):
        async with pane_app() as (pane, pilot):
            self.wire(pane)
            await self.open_section(pane, pilot)
            await self.use_preset(pane, pilot, 'mmlu')
            self.assertEqual(pane.query_one('#hf-config', Select).value, 'all')
            self.assertEqual(pane.query_one('#hf-check', Select).value, 'choice')
            self.assertTrue(pane.query_one('#hf-choices-col').display)
            self.assertEqual(pane.query_one('#hf-choices-field', Select).value, 'choices')
            pane.query_one('#hf-use-as', Select).value = 'problems'
            await pilot.pause()
            await self.add_rows(pane, pilot, 2)
            self.assertEqual(pane.query_one('#prompt-source', RadioSet).pressed_button.id, 'src-bundled')
            self.assertEqual(pane.query_one('#hf-prompts', SelectionList).option_count, 0)
            out = self.tmp / 'run'
            argv = pane.arguments(out)
            hf_paths = [t for t in argv[3:] if t.startswith(str(out))]
            self.assertEqual(len(hf_paths), 1)
            doc = workloads.load_workload(hf_paths[0])
            self.assertEqual(doc['caseCount'], 2)
            for case in doc['cases']:
                self.assertEqual(case['check']['type'], 'choice')
                self.assertIn(case['check']['answer'], 'ABCD')
                self.assertIn('A. w', case['prompt'])
            self.assertEqual(len(list(out.iterdir())), 2)   # workload + meta only

    # -------------------------------------------------------------- errors and repeat adds
    async def test_add_errors_are_shown_inline(self):
        async with pane_app() as (pane, pilot):
            self.wire(pane)
            await self.open_section(pane, pilot)
            await self.press(pane, pilot, '#hf-add')
            await pilot.pause()
            self.assertIn('inspect a dataset first', pane.hf_note)
            await self.inspect_link(pane, pilot, 'openai/gsm8k/main/test')
            pane.query_one('#hf-rows', Input).value = '0'
            await self.press(pane, pilot, '#hf-add')
            await pilot.pause()
            self.assertIn('rows must be', pane.hf_note)
            pane.query_one('#hf-rows', Input).value = '2'
            pane.query_one('#hf-use-as', Select).value = 'problems'
            pane.query_one('#hf-check', Select).value = 'none'
            await pilot.pause()
            await self.press(pane, pilot, '#hf-add')
            await pilot.pause()
            self.assertIn('need a check preset', pane.hf_note)
            pane.query_one('#hf-check', Select).value = 'exact'
            pane.query_one('#hf-answer-field', Select).value = None
            await pilot.pause()
            await self.press(pane, pilot, '#hf-add')
            await pilot.pause()
            self.assertIn('needs an answer field', pane.hf_note)
            self.assertEqual(pane._imports, {})

    async def test_adding_twice_reuses_the_import_and_prompts_single_select(self):
        async with pane_app() as (pane, pilot):
            self.wire(pane)
            await self.open_section(pane, pilot)
            await self.inspect_link(pane, pilot, 'openai/gsm8k/main/test')
            pane.query_one('#hf-use-as', Select).value = 'prompts'
            pane.query_one('#hf-check', Select).value = 'none'
            pane.query_one('#hf-template', Input).value = '{question}'
            await pilot.pause()
            await self.add_rows(pane, pilot, 2)
            first = next(iter(pane._imports))
            await self.add_rows(pane, pilot, 2)
            self.assertIn('already added', pane.hf_note)
            self.assertEqual(list(pane._imports), [first])
            self.assertEqual(pane.query_one('#hf-prompts', SelectionList).option_count, 1)
            await self.add_rows(pane, pilot, 3)
            second = [k for k in pane._imports if k != first][0]
            self.assertEqual(pane.query_one('#hf-prompts', SelectionList).option_count, 2)
            sel = pane.query_one('#hf-prompts', SelectionList)
            sel.select(second)
            await wait_until(pilot, lambda: pane._hf_prompts_key == second, 'single select')
            self.assertEqual(list(sel.selected), [second])
            self.assertIn('3 prompts', pane.summary())
            sel.deselect(second)
            await wait_until(pilot, lambda: pane._hf_prompts_key is None, 'deselect')
            self.assertIn('prompts: none', pane.summary())
            with self.assertRaisesRegex(ValueError, 'no prompts'):
                pane.arguments(self.tmp / 'run')

    async def test_prompts_only_import_cannot_be_selected_as_a_problem_set(self):
        async with pane_app() as (pane, pilot):
            self.wire(pane)
            await self.open_section(pane, pilot)
            await self.inspect_link(pane, pilot, 'openai/gsm8k/main/test')
            pane.query_one('#hf-use-as', Select).value = 'prompts'
            pane.query_one('#hf-check', Select).value = 'none'
            pane.query_one('#hf-template', Input).value = '{question}'
            await pilot.pause()
            await self.add_rows(pane, pilot, 2)
            key = next(iter(pane._imports))
            pane.query_one('#workloads', SelectionList).select(key)
            await pilot.pause()
            with self.assertRaisesRegex(ValueError, 'prompts only'):
                pane.arguments(self.tmp / 'run')
            self.assertFalse((self.tmp / 'run').exists())
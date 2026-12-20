"""Offline tests for the Hub pane 'Find quants' mode and multi-quant download.

qhub.find_quants, gguf_quant_name, suggest_reference, download_many and
inspect_url are replaced by stubs (no network, no downloads). The pane runs in
a throwaway app whose screen records run_job and use_download calls.

    python -X utf8 -m unittest discover -s test -p "test_tui_hub_find.py"
"""
import asyncio
import contextlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import hub as qhub  # noqa: E402
from quantcheck.tui import textual_available  # noqa: E402

SHA = 'b' * 40
BASE = 'LiquidAI/LFM3-1.7B'
GGUF_REPO = 'LiquidAI/LFM3-1.7B-GGUF'
EXL3_REPO = 'someone/LFM3-1.7B-EXL3'


def gguf_asset(key, size, name=None, files=None):
    return {'key': key, 'kind': 'gguf', 'files': files or [key], 'sizes': {key: size},
            'size': size, 'name': name or key.rsplit('/', 1)[-1][:-5], 'label': key.rsplit('/', 1)[-1]}


def gguf_inspection():
    assets = {
        'LFM3-1.7B-BF16.gguf': gguf_asset('LFM3-1.7B-BF16.gguf', 3 << 30, 'LFM3-1.7B-BF16'),
        'LFM3-1.7B-Q4_K_M.gguf': gguf_asset('LFM3-1.7B-Q4_K_M.gguf', 1 << 30, 'LFM3-1.7B-Q4_K_M'),
        'LFM3-1.7B-Q8_0.gguf': gguf_asset('LFM3-1.7B-Q8_0.gguf', 2 << 30, 'LFM3-1.7B-Q8_0'),
        'LFM3-1.7B-Q4_K_M-00001-of-00002.gguf': gguf_asset(
            'LFM3-1.7B-Q4_K_M-00001-of-00002.gguf', 1 << 30, 'LFM3-1.7B-Q4_K_M-00001-of-00002',
            files=['LFM3-1.7B-Q4_K_M-00001-of-00002.gguf', 'LFM3-1.7B-Q4_K_M-00002-of-00002.gguf']),
    }
    return {'url': f'https://huggingface.co/{GGUF_REPO}', 'repo': GGUF_REPO, 'revision': 'main',
            'sha': SHA, 'file': None, 'subdir': None, 'assets': assets,
            'default': 'LFM3-1.7B-BF16.gguf', 'cautions': [], 'file_count': len(assets)}


def checkpoint_inspection(repo=EXL3_REPO):
    asset = {'key': 'checkpoint', 'kind': 'checkpoint', 'files': ['model.safetensors', 'config.json'],
             'sizes': {'model.safetensors': 1 << 30, 'config.json': 100}, 'size': (1 << 30) + 100,
             'name': 'LFM3-1.7B-EXL3', 'label': 'safetensors checkpoint (1 shard, 2 files)'}
    return {'url': f'https://huggingface.co/{repo}', 'repo': repo, 'revision': 'main', 'sha': SHA,
            'file': None, 'subdir': None, 'assets': {'checkpoint': asset}, 'default': 'checkpoint',
            'cautions': [], 'file_count': 2}


FOUND = {'base': BASE, 'rows': [
    {'repo': 'small/LFM3-1.7B-GGUF', 'format': 'gguf', 'downloads': 900, 'likes': 3,
     'lastModified': '2025-01-01', 'scorable': True, 'reason': ''},
    {'repo': GGUF_REPO, 'format': 'gguf', 'downloads': 5000, 'likes': 20,
     'lastModified': '2025-02-01', 'scorable': True, 'reason': ''},
    {'repo': EXL3_REPO, 'format': 'exl3', 'downloads': 120, 'likes': 1,
     'lastModified': '2025-03-01', 'scorable': True, 'reason': ''},
    {'repo': 'other/LFM3-1.7B-exl2', 'format': 'exl2', 'downloads': 300, 'likes': 0,
     'lastModified': '2025-03-01', 'scorable': False, 'reason': 'EXL2 cannot be run by this tool'},
]}


def fake_quant_name(filename):
    """Minimal stand-in for qhub.gguf_quant_name: strips prefix and .gguf."""
    import re
    name = filename.rsplit('/', 1)[-1]
    name = re.sub(r'-\d{5}-of-\d{5}\.gguf$', '', name)
    if name.endswith('.gguf'):
        name = name[:-5]
    for marker in ('BF16', 'F16', 'F32', 'Q4_K_M', 'Q8_0', 'IQ3_XXS'):
        if name.endswith(marker):
            return marker
    return name


def fake_suggest(info):
    for key in info['assets']:
        if fake_quant_name(key) in ('BF16', 'F16', 'F32'):
            return key
    return None


@unittest.skipUnless(textual_available(), 'textual not installed')
class TestHubFind(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from quantcheck.tui import hub as hui
        self.hui = hui
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    @contextlib.asynccontextmanager
    async def pane_app(self, pane, size=(80, 30)):
        from textual.app import App
        from textual.screen import Screen
        from textual.widgets import TabPane, TabbedContent

        class HubScreen(Screen):
            def __init__(self, pane):
                super().__init__()
                self.pane = pane
                self.jobs = []
                self.used = []

            def compose(self):
                with TabbedContent():
                    yield TabPane('Hub', self.pane)

            def run_job(self, title, work, done):
                self.jobs.append(title)
                logs = []
                done(work(logs.append))

            def use_download(self, role, label, path):
                self.used.append((role, label, Path(path)))

        class Host(App):
            def __init__(self):
                super().__init__()
                self.pane = pane

            def on_mount(self):
                self.push_screen(HubScreen(pane))

        app = Host()
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            yield pilot, app

    async def wait_for(self, pilot, cond, tries=200):
        for _ in range(tries):
            if cond():
                return True
            await pilot.pause()
            await asyncio.sleep(0.005)
        return cond()

    def stub_find(self, result=None, **kw):
        return mock.patch.object(qhub, 'find_quants', create=True, return_value=result or FOUND, **kw)

    async def run_find(self, pilot, pane, text=BASE):
        pane.query_one('#hub-mode').value = 'find'
        await pilot.pause()
        pane.query_one('#hub-find-url').value = text
        with self.stub_find():
            pane.query_one('#hub-find').press()
            self.assertTrue(await self.wait_for(pilot, lambda: bool(pane.find_rows)))

    async def test_mode_switch_and_find_table(self):
        pane = self.hui.HubPane(root=self.dir)
        async with self.pane_app(pane) as (pilot, app):
            self.assertTrue(pane.query_one('#hub-inspect-panel').display)
            self.assertFalse(pane.query_one('#hub-find-panel').display)
            await self.run_find(pilot, pane)
            self.assertFalse(pane.query_one('#hub-inspect-panel').display)
            self.assertTrue(pane.query_one('#hub-find-panel').display)
            table = pane.query_one('#hub-find-table')
            self.assertEqual([str(c.label) for c in table.columns.values()],
                             ['Repository', 'Format', 'Downloads', 'Runs'])
            repos = list(pane.find_rows)
            self.assertEqual(repos[0], GGUF_REPO)
            self.assertEqual(repos[-1], EXL3_REPO)
            self.assertEqual(repos[1], 'small/LFM3-1.7B-GGUF')
            self.assertEqual(repos[2], 'other/LFM3-1.7B-exl2')
            self.assertEqual([str(v) for v in table.get_row_at(0)][2], '5,000')
            self.assertEqual([str(v) for v in table.get_row_at(2)][3], 'no')
            self.assertTrue(await self.wait_for(
                pilot, lambda: str(pane.query_one('#hub-find-row').content) == 'can be scored here'))
            note = str(pane.query_one('#hub-find-note').content)
            self.assertIn('4 quant repo(s)', note)
            self.assertIn(BASE, note)
            self.assertEqual(str(pane.query_one('#hub-find-row').content), 'can be scored here')
            table.move_cursor(row=2)
            self.assertTrue(await self.wait_for(
                pilot, lambda: 'EXL2 cannot be run' in str(pane.query_one('#hub-find-row').content)))
            self.assertIn('4 quant repo(s)', str(pane.query_one('#hub-find-note').content))

    async def test_enter_on_row_fills_link_and_inspects(self):
        pane = self.hui.HubPane(root=self.dir)
        info = gguf_inspection()
        with mock.patch.object(qhub, 'inspect_url', return_value=info) as inspect:
            async with self.pane_app(pane) as (pilot, app):
                await self.run_find(pilot, pane)
                table = pane.query_one('#hub-find-table')
                table.focus()
                table.move_cursor(row=1)
                await pilot.pause()
                await pilot.press('enter')
                self.assertTrue(await self.wait_for(pilot, lambda: pane.inspection is not None))
                self.assertEqual(pane.query_one('#hub-mode').value, 'inspect')
                self.assertTrue(pane.query_one('#hub-inspect-panel').display)
                self.assertEqual(pane.query_one('#hub-url').value,
                                 'https://huggingface.co/small/LFM3-1.7B-GGUF')
                inspect.assert_called_with('https://huggingface.co/small/LFM3-1.7B-GGUF')

    async def test_gguf_multi_select_downloads_and_dedupes_names(self):
        pane = self.hui.HubPane(root=self.dir)
        info = gguf_inspection()
        keys = ['LFM3-1.7B-Q4_K_M.gguf', 'LFM3-1.7B-Q4_K_M-00001-of-00002.gguf']

        def fake_many(inspection, wanted, cache_dir=None, log=None):
            return [{'path': str(self.dir / f'{k}.gguf'), 'asset': k, 'kind': 'gguf',
                     'name': k[:-5]} for k in wanted]

        patches = [mock.patch.object(qhub, 'inspect_url', return_value=info),
                   mock.patch.object(qhub, 'gguf_quant_name', create=True, side_effect=fake_quant_name),
                   mock.patch.object(qhub, 'suggest_reference', create=True, side_effect=fake_suggest),
                   mock.patch.object(qhub, 'download_many', create=True, side_effect=fake_many)]
        with contextlib.ExitStack() as stack:
            inspect, _, _, many = [stack.enter_context(p) for p in patches]
            async with self.pane_app(pane) as (pilot, app):
                screen = app.screen
                pane.query_one('#hub-url').value = GGUF_REPO
                await pilot.click('#hub-inspect')
                self.assertTrue(await self.wait_for(pilot, lambda: pane.inspection is not None))
                await pilot.pause()
                self.assertTrue(pane.query_one('#hub-quants').display)
                listing = pane.query_one('#hub-quant-list')
                self.assertTrue(listing.display)
                opts = [listing.get_option_at_index(i) for i in range(listing.option_count)]
                shown = [s.value for s in opts]
                self.assertEqual(shown, ['LFM3-1.7B-Q4_K_M.gguf', 'LFM3-1.7B-Q8_0.gguf',
                                         'LFM3-1.7B-Q4_K_M-00001-of-00002.gguf'])
                labels = [str(s.prompt) for s in opts]
                self.assertTrue(labels[0].startswith('Q4_K_M — '))
                self.assertTrue(labels[2].startswith('Q4_K_M — '))
                ref = str(pane.query_one('#hub-ref-line').content)
                self.assertIn('Suggested reference: BF16', ref)
                self.assertFalse(pane.query_one('#hub-use-ref').disabled)
                self.assertTrue(pane.query_one('#hub-quants-download').disabled)
                listing.select(keys[0])
                listing.select(keys[1])
                await pilot.pause()
                self.assertFalse(pane.query_one('#hub-quants-download').disabled)
                pane.query_one('#hub-quants-download').scroll_visible(animate=False)
                await pilot.pause()
                await pilot.click('#hub-quants-download')
                await pilot.pause()
                many.assert_called_once()
                self.assertEqual(list(many.call_args.args[1]), keys)
                self.assertEqual(len(screen.jobs), 1)
                self.assertIn('2 quant(s)', screen.jobs[0])
                self.assertEqual(screen.used, [
                    ('quant', 'Q4_K_M', self.dir / f'{keys[0]}.gguf'),
                    ('quant', 'Q4_K_M-2', self.dir / f'{keys[1]}.gguf')])
                self.assertIn('added 2 quant(s): Q4_K_M, Q4_K_M-2',
                              str(pane.query_one('#hub-note').content))

    async def test_safetensors_repo_suggests_base_checkpoint_as_reference(self):
        pane = self.hui.HubPane(root=self.dir)
        repo_info = checkpoint_inspection(EXL3_REPO)
        base_info = checkpoint_inspection(BASE)
        base_info['assets']['checkpoint']['name'] = 'LFM3-1.7B'

        def fake_inspect(text):
            return base_info if text == BASE else repo_info

        def fake_download(inspection, key, cache_dir=None, log=None):
            return {'path': str(self.dir / 'base-checkpoint'), 'asset': key, 'kind': 'checkpoint',
                    'name': inspection['assets'][key]['name']}

        with mock.patch.object(qhub, 'inspect_url', side_effect=fake_inspect), \
                mock.patch.object(qhub, 'find_quants', create=True, return_value={'base': BASE, 'rows': []}), \
                mock.patch.object(qhub, 'plan_download', return_value={'cached': False, 'bytes': 1 << 30}), \
                mock.patch.object(qhub, 'download', side_effect=fake_download):
            async with self.pane_app(pane) as (pilot, app):
                screen = app.screen
                pane.query_one('#hub-url').value = EXL3_REPO
                await pilot.click('#hub-inspect')
                self.assertTrue(await self.wait_for(pilot, lambda: pane.inspection is not None))
                self.assertTrue(await self.wait_for(
                    pilot, lambda: not pane.query_one('#hub-use-ref').disabled))
                self.assertFalse(pane.query_one('#hub-quant-list').display)
                ref = str(pane.query_one('#hub-ref-line').content)
                self.assertIn(f'Reference: {BASE} checkpoint', ref)
                self.assertEqual(str(pane.query_one('#hub-use-ref').label), 'Use base as reference')
                await pilot.click('#hub-use-ref')
                await pilot.pause()
                self.assertEqual(len(screen.jobs), 1)
                self.assertIn('reference safetensors checkpoint', screen.jobs[0])
                self.assertEqual(screen.used, [('reference', 'LFM3-1.7B', self.dir / 'base-checkpoint')])

"""Drive the flag-free setup through to real reports with the offline fake engine."""
import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_tui import FAKE_BIN, FIXTURE, GPU, HAVE_TEXTUAL, FakeRun, cli, quiet, tui
from quantcheck import deps


class TestBootstrap(unittest.TestCase):
    def test_only_offer_missing_core_packages_in_a_terminal(self):
        with mock.patch.object(sys.stdin, 'isatty', return_value=True), \
                mock.patch.object(sys.stdout, 'isatty', return_value=True), \
                mock.patch.object(deps.importlib.util, 'find_spec', side_effect=[None, True, None]), \
                mock.patch('builtins.input', return_value='y'), mock.patch('builtins.print'), \
                mock.patch.object(deps.subprocess, 'call', return_value=0) as install:
            self.assertTrue(deps.bootstrap_tui())
            install.assert_called_once_with([sys.executable, '-m', 'pip', 'install', 'numpy', 'textual'])

    def test_noninteractive_and_declined_installs_do_nothing(self):
        with mock.patch.object(sys.stdin, 'isatty', side_effect=[False, True]), \
                mock.patch.object(sys.stdout, 'isatty', return_value=True), \
                mock.patch.object(deps.importlib.util, 'find_spec', return_value=None), \
                mock.patch('builtins.input', return_value='') as confirm, mock.patch('builtins.print'), \
                mock.patch.object(deps.subprocess, 'call') as install:
            self.assertTrue(deps.bootstrap_tui())
            confirm.assert_not_called()
            self.assertFalse(deps.bootstrap_tui())
            install.assert_not_called()


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class TestLauncher(FakeRun, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 5
        source, app = tui.build_app(cli.build_parser().parse_args(['tui']), ['tui'])
        self.assertIsNone(source)
        self.app = quiet(app)

    async def wait_for(self, pilot, condition):
        async with asyncio.timeout(40):
            while not condition():
                await pilot.pause(0.05)
        await pilot.pause()

    async def test_configure_run_inspect_and_reopen(self):
        app = self.app
        with mock.patch.object(cli, '_bin_argv', return_value=FAKE_BIN), \
                mock.patch.object(cli.engine, 'gpu_info', return_value=GPU), \
                mock.patch.object(cli.engine, 'read_build_flags', return_value={'GGML_CUDA': 'ON'}), \
                mock.patch.object(cli.engine, 'llama_commit', return_value='a' * 40):
            async with app.run_test(size=(112, 42)) as pilot:
                screen = app.screen
                self.assertEqual(screen.tabs.active, 'models')
                screen.query_one('#models-source').value = 'manifest'
                await pilot.pause()
                with self.assertRaises(ValueError):
                    screen.query_one('ModelsPane').arguments()
                screen.query_one('#models-manifest-path').value = str(self.models)
                await pilot.click('#models-load')
                screen.query_one('#models-quants').select_all()
                await pilot.press('f6')
                self.assertEqual(screen.tabs.active, 'data')
                await pilot.click('#src-typed')
                screen.query_one('#typed-prompts').text = 'Only this prompt'
                screen.query_one('#workloads').deselect_all()
                screen.query_one('#workload-path').value = str(self.workload)
                await pilot.click('#add-workload')
                await pilot.press('f6')
                self.assertEqual(screen.tabs.active, 'run')
                screen.query_one('#engine').value = sys.executable
                screen.query_one('#platform').value = 'cpu,cuda'
                screen.query_one('#config').value = str(self.config)
                screen.query_one('#results').value = str(self.out)
                screen.query_one('#steps').value = '0'
                await pilot.press('ctrl+r')
                self.assertIn('Steps', str(screen.query_one('#problem').content))
                self.assertIsNone(app.source)
                screen.query_one('#steps').value = '3'
                await pilot.click('#advance')
                await self.wait_for(pilot, lambda: app.finished or app.source is None and not screen.busy)
                self.assertTrue(app.finished, screen.query_one('#problem').content)
                self.assertEqual(app.state.exit_code, 0, app.state.error)
                self.assertEqual(app.state.backends, ['cpu', 'cuda'])
                self.assertEqual(set(app.state.quants), {'Q8_0', 'Q4_K_M'})
                self.assertEqual(app.state.presets, ['mini-qa'])
                saved = app.opts['runDir']
                for name in ('events.jsonl', 'report.json', 'receipt.json', 'devices.json'):
                    self.assertTrue((saved / name).is_file(), name)
                prompts = json.loads(Path(app.state.provenance['prompts']).read_text(encoding='utf-8'))
                self.assertEqual(prompts['prompts'], [{'id': 'p0', 'prompt': 'Only this prompt'}])
                await pilot.press('i')
                self.assertEqual(len(app.screen_stack), 2)
                await pilot.press('escape', 'n')
                self.assertIs(app.screen, screen)
                self.assertEqual(screen.query_one('#platform').value, 'cpu,cuda')
                await pilot.press('escape', 'q')
        self.assertEqual(app.final_exit_code(), 0)

    async def test_replay_from_picker_and_recover_from_invalid_path(self):
        app = self.app
        async with app.run_test(size=(80, 24)) as pilot:
            screen = app.screen
            screen.tabs.active = 'replay'
            await pilot.pause()
            path = screen.query_one('#recording')
            path.value = str(self.dir / 'not-there')
            await pilot.press('f6')
            await self.wait_for(pilot, lambda: not screen.busy)
            self.assertIn('no recorded run', str(screen.query_one('#problem').content))
            await pilot.click('#recording Button')
            location = app.screen.query_one('#location')
            await self.wait_for(pilot, lambda: app.focused is location)
            location.value = str(FIXTURE)
            await pilot.press('enter')
            await pilot.pause()
            self.assertIs(app.screen, screen)
            self.assertEqual(Path(path.value), FIXTURE)
            screen.query_one('#playback').value = '0'
            await pilot.press('f6')
            await self.wait_for(pilot, lambda: app.finished)
            self.assertEqual(app.source.kind, 'replay')
            await pilot.press('n', 'escape', 'q')
        self.assertEqual(app.final_exit_code(), 0)

    async def test_hugging_face_downloads_fill_the_model_form(self):
        from test_model_files import write_model_dir
        app = self.app
        async with app.run_test(size=(100, 34)) as pilot:
            screen = app.screen
            ref, quant = write_model_dir(self.dir / 'hub-ref'), write_model_dir(self.dir / 'hub-q')
            models = screen.query_one('ModelsPane')
            screen.use_download('save', 'ignored', quant)
            self.assertEqual(models._local, {})
            screen.use_download('reference', 'ref', ref)
            screen.use_download('quant', 'Q4', quant)
            await pilot.pause()
            self.assertEqual(screen.tabs.active, 'models')
            self.assertEqual(models.arguments(),
                             ['--reference', ref.as_posix(), '--quant', f'Q4={quant.as_posix()}'])
            with self.assertRaisesRegex(ValueError, 'reserved'):
                screen.use_download('quant', 'Reference', quant)
            await pilot.press('escape')

    async def test_installs_need_confirmation_and_report_errors(self):
        from quantcheck.tui import dependencies
        from quantcheck.tui.launcher import JobDialog
        app = self.app
        async with app.run_test(size=(100, 34)) as pilot:
            screen = app.screen
            screen.tabs.active = 'dependencies'
            await pilot.pause()

            async def confirm():
                # Consecutive mouse clicks can be debounced by the button animation.
                screen.query_one('#dep-install').press()
                await self.wait_for(pilot, lambda: isinstance(app.screen, JobDialog))
                dialog = app.screen
                dialog.query_one('#job-start').press()
                await self.wait_for(pilot, lambda: str(dialog.query_one('#job-close').label) == 'Close')
                title = str(dialog.query_one('#job-title').content)
                dialog.query_one('#job-close').press()
                await self.wait_for(pilot, lambda: app.screen is screen)
                return title

            with mock.patch.object(dependencies, 'install_python', side_effect=RuntimeError('offline')) as install:
                await pilot.click('#dep-install')
                await self.wait_for(pilot, lambda: isinstance(app.screen, JobDialog))
                await pilot.press('escape')
                await self.wait_for(pilot, lambda: app.screen is screen)
                install.assert_not_called()
                self.assertIn('failed', await confirm())
                install.assert_called_once()
            with mock.patch.object(dependencies, 'install_python', return_value='installed'):
                self.assertEqual(await confirm(), 'Complete')
                self.assertEqual(screen.query_one('DependenciesPane').last_result, 'installed')
            await pilot.press('escape')
        self.assertEqual(app.final_exit_code(), 0)

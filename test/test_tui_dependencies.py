"""Tests for the TUI dependencies pane: fixed install/build argv, offline status
probes, the confirmation hand-off (screen.run_job) and the Textual widget.

Nothing is installed, cloned or built: subprocesses are replaced by mocks and
filesystem actions happen in a temporary root. Widget tests are skipped when
Textual is not installed.

    python -m unittest discover -s test -p "test_*.py"
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import quantcheck.deps as qdeps  # noqa: E402
from quantcheck import engine  # noqa: E402
from quantcheck.tui import textual_available

if not textual_available():
    raise unittest.SkipTest('textual not installed')

from quantcheck.tui import dependencies as dep  # noqa: E402

PINNED = qdeps.LLAMA_COMMIT
OTHER = '0' * 40


class FakeProc:
    def __init__(self, lines=(), rc=0, timeout=False):
        self.stdout = iter(list(lines))
        self._rc = rc
        self._timeout = timeout
        self.killed = False

    def wait(self, timeout=None):
        if timeout is not None and self._timeout:
            raise subprocess.TimeoutExpired('tool', timeout)
        return self._rc

    def kill(self):
        self.killed = True


def fake_root(tmp):
    root = Path(tmp)
    llama = root / qdeps.LLAMA_DIR
    (llama / '.git').mkdir(parents=True)
    (llama / 'CMakeLists.txt').write_text('', encoding='utf-8')
    return root


def make_binary(root):
    path = Path(root) / qdeps.ENGINE_BIN
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'')
    return path


class TestDepsConstants(unittest.TestCase):
    def test_installable_names_are_fixed(self):
        self.assertEqual(qdeps.INSTALLABLE, ('numpy', 'huggingface_hub', 'jinja2', 'textual'))
        self.assertTrue(len(PINNED) == 40 and set(PINNED) <= set('0123456789abcdef'))

    def test_engine_binary_matches_engine_default(self):
        self.assertEqual(qdeps.ENGINE_BIN, engine.DEFAULT_BIN)


class TestInstallArgv(unittest.TestCase):
    def test_uses_this_interpreter_and_fixed_names(self):
        argv = dep.install_argv(['numpy', 'jinja2'])
        self.assertEqual(argv[:5], [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check'])
        self.assertEqual(argv[5:], ['numpy', 'jinja2'])

    def test_rejects_arbitrary_or_empty_names(self):
        for bad in (['requests'], ['numpy; rm -rf /'], 'numpy', [], ['numpy', '--index-url']):
            with self.assertRaises(dep.DependencyError):
                dep.install_argv(bad)


class TestRunTool(unittest.TestCase):
    def test_runs_fixed_argv_without_shell_and_streams(self):
        seen, logged = {}, []
        with mock.patch.object(dep.subprocess, 'Popen',
                               return_value=FakeProc(['one', 'two\n'], rc=0)) as popen:
            out = dep.run_tool(['cmake', '--version'], log=logged.append)
            seen = popen.call_args
        self.assertEqual(seen.args[0], ['cmake', '--version'])
        self.assertNotIn('shell', seen.kwargs)
        self.assertEqual(out, 'one\ntwo')
        self.assertEqual(logged[0], '$ cmake --version')
        self.assertEqual(logged[1:], ['one', 'two'])

    def test_missing_tool_is_a_useful_error(self):
        with mock.patch.object(dep.subprocess, 'Popen', side_effect=FileNotFoundError('nope')):
            with self.assertRaises(dep.DependencyError) as cm:
                dep.run_tool(['cmake', '-S', '.'])
        self.assertIn('cmake', str(cm.exception))
        self.assertIn('cannot run', str(cm.exception))

    def test_nonzero_exit_reports_tail(self):
        with mock.patch.object(dep.subprocess, 'Popen', return_value=FakeProc(['boom'], rc=3)):
            with self.assertRaises(dep.DependencyError) as cm:
                dep.run_tool(['git', 'status'])
        self.assertIn('exit 3', str(cm.exception))
        self.assertIn('boom', str(cm.exception))

    def test_timeout_kills_and_fails(self):
        proc = FakeProc([], rc=0, timeout=True)
        with mock.patch.object(dep.subprocess, 'Popen', return_value=proc):
            with self.assertRaises(dep.DependencyError) as cm:
                dep.run_tool(['cmake'], timeout=1)
        self.assertTrue(proc.killed)
        self.assertIn('timed out', str(cm.exception))


class TestInstallPython(unittest.TestCase):
    def test_all_installed_is_a_noop(self):
        with mock.patch.object(dep, 'package_version', return_value='1.0'), \
                mock.patch.object(dep, 'run_tool') as run:
            self.assertIn('already', dep.install_python())
        run.assert_not_called()

    def test_installs_only_missing_fixed_names(self):
        calls = []

        def version(name):
            return '1.0' if name in ('numpy', 'textual') else (None if not calls else '2.0')

        def run_tool(argv, log=None):
            calls.append(argv)
            return ''

        with mock.patch.object(dep, 'package_version', side_effect=version), \
                mock.patch.object(dep, 'run_tool', side_effect=run_tool):
            result = dep.install_python()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][-2:], ['huggingface_hub', 'jinja2'])
        self.assertIn('huggingface_hub', result)

    def test_still_missing_after_pip_fails(self):
        with mock.patch.object(dep, 'package_version', return_value=None), \
                mock.patch.object(dep, 'run_tool'):
            with self.assertRaises(dep.DependencyError) as cm:
                dep.install_python()
        self.assertIn('still missing', str(cm.exception))


class TestFetchLlama(unittest.TestCase):
    def test_missing_dir_clones_and_checks_out_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv_seen = []

            def run_tool(argv, log=None):
                argv_seen.append(list(argv))
                if argv[:2] == ['git', 'clone']:
                    (Path(argv[3]) / '.git').mkdir(parents=True)
                return ''

            with mock.patch.object(dep, 'tool_path', return_value='git'), \
                    mock.patch.object(dep, 'run_tool', side_effect=run_tool), \
                    mock.patch.object(dep, 'git_head', return_value=PINNED):
                result = dep.fetch_llama(root)
            self.assertIn(PINNED[:12], result)
            self.assertEqual(argv_seen[0][:3], ['git', 'clone', qdeps.LLAMA_REPO])
            self.assertEqual(argv_seen[1][-3:], ['checkout', '--detach', PINNED])

    def test_existing_checkout_at_pinned_is_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fake_root(tmp)
            with mock.patch.object(dep, 'run_tool', side_effect=AssertionError('must not run')), \
                    mock.patch.object(dep, 'git_head', return_value=PINNED):
                self.assertIn('already', dep.fetch_llama(root))

    def test_existing_checkout_at_other_commit_fails_without_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fake_root(tmp)
            with mock.patch.object(dep, 'run_tool', side_effect=AssertionError('must not run')), \
                    mock.patch.object(dep, 'git_head', return_value=OTHER):
                with self.assertRaises(dep.DependencyError) as cm:
                    dep.fetch_llama(root)
            self.assertIn('untouched', str(cm.exception))
            self.assertTrue((root / qdeps.LLAMA_DIR / '.git').is_dir())

    def test_existing_non_git_dir_is_not_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / qdeps.LLAMA_DIR).mkdir(parents=True)
            with mock.patch.object(dep, 'run_tool', side_effect=AssertionError('must not run')):
                with self.assertRaises(dep.DependencyError) as cm:
                    dep.fetch_llama(root)
            self.assertIn('not a git checkout', str(cm.exception))
            self.assertTrue((root / qdeps.LLAMA_DIR).is_dir())

    def test_missing_git_fails_with_useful_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(dep, 'tool_path', return_value=None):
                with self.assertRaises(dep.DependencyError) as cm:
                    dep.fetch_llama(Path(tmp))
        self.assertIn('git not found', str(cm.exception))


class TestBuildEngine(unittest.TestCase):
    def test_argv_matches_project_output(self):
        root = Path('repo')
        configure, build = dep.build_argv(root, cuda=True)
        self.assertEqual(configure[:5], ['cmake', '-S', str(root), '-B', str(root / qdeps.BUILD_DIR)])
        self.assertIn('-DGGML_CUDA=ON', configure)
        self.assertIn(f'-DCMAKE_CUDA_ARCHITECTURES={qdeps.CUDA_ARCH}', configure)
        self.assertEqual(build, ['cmake', '--build', str(root / qdeps.BUILD_DIR), '--config', 'Release',
                                 '--parallel'])
        configure, _ = dep.build_argv(root, cuda=False)
        self.assertIn('-DGGML_CUDA=OFF', configure)
        self.assertFalse([a for a in configure if a.startswith('-DCMAKE_CUDA_ARCHITECTURES')])

    def test_missing_checkout_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(dep, 'run_tool', side_effect=AssertionError('must not run')):
                with self.assertRaises(dep.DependencyError) as cm:
                    dep.build_engine(Path(tmp), cuda=False)
        self.assertIn('fetch', str(cm.exception))

    def test_wrong_commit_fails_without_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fake_root(tmp)
            with mock.patch.object(dep, 'run_tool', side_effect=AssertionError('must not run')), \
                    mock.patch.object(dep, 'git_head', return_value=OTHER):
                with self.assertRaises(dep.DependencyError) as cm:
                    dep.build_engine(root, cuda=False)
        self.assertIn(PINNED, str(cm.exception))

    def test_missing_cmake_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fake_root(tmp)
            with mock.patch.object(dep, 'git_head', return_value=PINNED), \
                    mock.patch.object(dep, 'tool_path', return_value=None):
                with self.assertRaises(dep.DependencyError) as cm:
                    dep.build_engine(root, cuda=False)
        self.assertIn('cmake not found', str(cm.exception))

    def test_cuda_without_nvcc_suggests_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fake_root(tmp)
            # On macOS the GPU build is Metal and needs no nvcc; check the CUDA path everywhere.
            with mock.patch.object(dep, 'git_head', return_value=PINNED), \
                    mock.patch.object(dep, 'tool_path', return_value='cmake'), \
                    mock.patch.object(dep, 'nvcc_path', return_value=None), \
                    mock.patch('sys.platform', 'linux'):
                with self.assertRaises(dep.DependencyError) as cm:
                    dep.build_engine(root, cuda=True)
        self.assertIn('CPU', str(cm.exception))

    def _run_build(self, tmp, cuda):
        root = fake_root(tmp)
        argv_seen = []

        def run_tool(argv, log=None):
            argv_seen.append(list(argv))
            if argv[:2] == ['cmake', '--build']:
                make_binary(root)
            return ''

        with mock.patch.object(dep, 'git_head', return_value=PINNED), \
                mock.patch.object(dep, 'tool_path', return_value='cmake'), \
                mock.patch.object(dep, 'nvcc_path', return_value='nvcc'), \
                mock.patch.object(dep, 'run_tool', side_effect=run_tool):
            result = dep.build_engine(root, cuda=cuda)
        return result, argv_seen

    def test_cpu_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, argv_seen = self._run_build(tmp, cuda=False)
        self.assertEqual(len(argv_seen), 2)
        self.assertIn('-DGGML_CUDA=OFF', argv_seen[0])
        self.assertIn('CPU', result)
        self.assertIn(qdeps.ENGINE_BIN, result)

    def test_cuda_build(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch('sys.platform', 'linux'):
            result, argv_seen = self._run_build(tmp, cuda=True)
        self.assertIn('-DGGML_CUDA=ON', argv_seen[0])
        self.assertIn(f'-DCMAKE_CUDA_ARCHITECTURES={qdeps.CUDA_ARCH}', argv_seen[0])
        self.assertIn(f'CUDA sm_{qdeps.CUDA_ARCH}', result)

    def test_missing_binary_after_build_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = fake_root(tmp)
            with mock.patch.object(dep, 'git_head', return_value=PINNED), \
                    mock.patch.object(dep, 'tool_path', return_value='cmake'), \
                    mock.patch.object(dep, 'run_tool'):
                with self.assertRaises(dep.DependencyError) as cm:
                    dep.build_engine(root, cuda=False)
        self.assertIn(qdeps.ENGINE_BIN, str(cm.exception))


class TestCollectStatus(unittest.TestCase):
    def rows(self, tmp, *, versions=None, tools=('git', 'cmake'), head=PINNED, binary=False, nvcc='nvcc'):
        versions = versions if versions is not None else {n: '1.0' for n in qdeps.PROJECT_PACKAGES}
        if binary:
            make_binary(tmp)
        with mock.patch.object(dep, 'package_version', side_effect=lambda n: versions.get(n)), \
                mock.patch.object(dep, 'tool_path', side_effect=lambda n: f'/usr/bin/{n}' if n in tools else None), \
                mock.patch.object(dep, 'tool_version', return_value='1.2'), \
                mock.patch.object(dep, 'git_head', return_value=head), \
                mock.patch.object(dep, 'nvcc_path', return_value=nvcc):
            rows = dep.collect_status(tmp)
        return {r['name']: r for r in rows}

    def test_all_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self.rows(fake_root(tmp), binary=True)
        self.assertEqual(set(rows), {'Python', 'Git', 'CMake', 'llama.cpp', 'Engine', 'CUDA'})
        for row in rows.values():
            self.assertEqual(row['state'], 'ok', row)

    def test_missing_python_git_cmake_llama_engine_and_nvcc(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self.rows(tmp, versions={'numpy': '1.0'}, tools=(), head=None, nvcc=None)
        self.assertEqual(rows['Python']['state'], 'missing')
        self.assertIn('jinja2', rows['Python']['summary'])
        self.assertEqual(rows['Git']['state'], 'missing')
        self.assertEqual(rows['CMake']['state'], 'missing')
        self.assertEqual(rows['llama.cpp']['state'], 'missing')
        self.assertEqual(rows['Engine']['state'], 'missing')
        self.assertEqual(rows['CUDA']['state'], 'warn')

    def test_checkout_at_other_commit_is_a_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self.rows(fake_root(tmp), head=OTHER)
        self.assertEqual(rows['llama.cpp']['state'], 'warn')
        self.assertIn(PINNED[:12], rows['llama.cpp']['summary'])

    def test_non_git_llama_dir_is_a_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / qdeps.LLAMA_DIR).mkdir(parents=True)
            rows = self.rows(tmp)
        self.assertEqual(rows['llama.cpp']['state'], 'warn')
        self.assertIn('not a git checkout', rows['llama.cpp']['summary'])


class TestDependenciesPane(unittest.IsolatedAsyncioTestCase):
    def app_for(self, root):
        from textual.app import App, ComposeResult
        from textual.screen import Screen

        class JobScreen(Screen):
            def compose(self) -> ComposeResult:
                yield dep.DependenciesPane(self.app.root)

            def run_job(self, title, work, done):
                self.app.jobs.append((title, work, done))

        class JobApp(App):
            def __init__(self, root):
                super().__init__()
                self.root = root
                self.jobs = []

            def get_default_screen(self):
                return JobScreen()

        return JobApp(root)

    def patched(self, root):
        return mock.patch.multiple(
            dep, package_version=lambda n: None, tool_path=lambda n: None,
            tool_version=lambda n: None, git_head=lambda r: None, nvcc_path=lambda: None)

    async def test_compact_layout_and_buttons(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self.app_for(fake_root(tmp))
            with self.patched(tmp):
                async with app.run_test(size=(74, 14)) as pilot:
                    await pilot.pause()
                    pane = app.query_one(dep.DependenciesPane)
                    self.assertIsInstance(pane, dep.VerticalScroll)
                    status = str(pane.query_one('#dep-status', dep.Static).render())
                    for name in ('Python', 'Git', 'CMake', 'llama.cpp', 'Engine', 'CUDA'):
                        self.assertIn(name, status)
                    self.assertEqual(pane.query_one('#dep-details', dep.Collapsible).collapsed, True)
                    for bid in ('dep-install', 'dep-fetch', 'dep-build-cpu', 'dep-build-cuda', 'dep-refresh'):
                        self.assertIsNotNone(pane.query_one(f'#{bid}'))

    async def test_install_button_confirms_and_refreshes(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self.app_for(fake_root(tmp))
            with self.patched(tmp):
                async with app.run_test(size=(74, 14)) as pilot:
                    await pilot.pause()
                    pane = app.query_one(dep.DependenciesPane)
                    pane.query_one('#dep-install', dep.Button).press()
                    await pilot.pause()
                    self.assertEqual(len(app.jobs), 1)
                    title, work, done = app.jobs[0]
                    self.assertIn('Install', title)
                    self.assertIn('pip', title)

                    done_result = []

                    def fake_install(argv, log=None):
                        done_result.append(argv)
                        return ''

                    with mock.patch.object(dep, 'run_tool', side_effect=fake_install), \
                            mock.patch.object(dep, 'package_version',
                                              side_effect=lambda n: '2.0' if done_result else None):
                        result = work(lambda line: None)
                    self.assertEqual(len(done_result), 1)
                    self.assertEqual(done_result[0][:3], [sys.executable, '-m', 'pip'])
                    self.assertIn('installed', result)

                    done(result)
                    await pilot.pause()
                    self.assertEqual(pane.last_result, result)
                    note = str(pane.query_one('#dep-note', dep.Static).render())
                    self.assertIn('installed', note)

    async def test_fetch_and_build_titles_name_the_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self.app_for(fake_root(tmp))
            with self.patched(tmp):
                async with app.run_test(size=(74, 14)) as pilot:
                    await pilot.pause()
                    pane = app.query_one(dep.DependenciesPane)
                    with mock.patch('sys.platform', 'linux'):   # the GPU button is Metal on macOS
                        for bid in ('dep-fetch', 'dep-build-cpu', 'dep-build-cuda'):
                            pane.query_one(f'#{bid}', dep.Button).press()
                            await pilot.pause()
                    titles = [t for t, _, _ in app.jobs]
                    self.assertIn('Fetch', titles[0])
                    self.assertIn('llama.cpp', titles[0])
                    self.assertIn('Build', titles[1])
                    self.assertIn('CPU', titles[1])
                    self.assertIn('CUDA', titles[2])
                    self.assertIn(f'sm_{qdeps.CUDA_ARCH}', titles[2])

    async def test_work_raises_normal_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self.app_for(fake_root(tmp))
            with self.patched(tmp):
                async with app.run_test(size=(74, 14)) as pilot:
                    await pilot.pause()
                    pane = app.query_one(dep.DependenciesPane)
                    pane.query_one('#dep-build-cpu', dep.Button).press()
                    await pilot.pause()
                    _, work, _ = app.jobs[0]
                    with mock.patch.object(dep, 'run_tool', side_effect=AssertionError('no shell')):
                        with self.assertRaises(dep.DependencyError) as cm:
                            work(lambda line: None)
                    self.assertIn('pinned', str(cm.exception))

    async def test_refresh_button_reprobes(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self.app_for(fake_root(tmp))
            with self.patched(tmp):
                async with app.run_test(size=(74, 14)) as pilot:
                    await pilot.pause()
                    pane = app.query_one(dep.DependenciesPane)
                    with mock.patch.object(dep, 'package_version', return_value='1.0'):
                        pane.query_one('#dep-refresh', dep.Button).press()
                        await pilot.pause()
                    status = str(pane.query_one('#dep-status', dep.Static).render())
                    self.assertIn('installed', status)
                    self.assertEqual(app.jobs, [])

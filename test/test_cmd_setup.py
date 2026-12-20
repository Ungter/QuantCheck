"""Offline tests for the headless `setup` commands (no installs/builds/network).

    python -m unittest discover -s test -p "test_cmd_setup.py"
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import bundled, cli, cmd_setup, deps as qdeps, engine  # noqa: E402
from quantcheck import setup as qsetup  # noqa: E402

PINNED = qdeps.LLAMA_COMMIT


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


def status_patches(versions=None, tools=None, head=None, nvcc=None, binary=None, gpu=None):
    versions = versions if versions is not None else {}
    tools = tools if tools is not None else {}
    return [
        mock.patch.object(qsetup, 'package_version', side_effect=lambda n: versions.get(n)),
        mock.patch.object(qsetup, 'tool_path', side_effect=lambda n: tools.get(n)),
        mock.patch.object(qsetup, 'tool_version', return_value='1.2'),
        mock.patch.object(qsetup, 'git_head', return_value=head),
        mock.patch.object(qsetup, 'nvcc_path', return_value=nvcc),
        mock.patch.object(qsetup, 'engine_binary', return_value=binary),
        mock.patch.object(engine, 'gpu_info', return_value=gpu),
    ]


class TestSetupStatus(unittest.TestCase):
    def _status(self, **kw):
        root = kw.pop('root', Path('.'))
        patches = status_patches(**kw)
        with contextlib.ExitStack() as st:
            for p in patches:
                st.enter_context(p)
            with mock.patch.object(bundled, 'load_bundled', return_value=({}, {'Q4': {'present': True}})):
                return run_cli(['setup', 'status', '--root', str(root), '--json'])

    def test_json_keys_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / qdeps.LLAMA_DIR / '.git').mkdir(parents=True)
            versions = {n: '1.0' for n in qsetup.CHECKPOINT_PACKAGES}
            versions['numpy'] = '2.0'
            code, out, _ = self._status(root=root, versions=versions, head=PINNED,
                                        tools={'git': '/usr/bin/git', 'cmake': '/usr/bin/cmake'},
                                        nvcc='/usr/bin/nvcc', binary=root / qdeps.ENGINE_BIN,
                                        gpu={'name': 'RTX 3090', 'driver': '570.0'})
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertTrue(doc['ok'])
        for key in ('platform', 'python', 'packages', 'tools', 'llama', 'engine', 'gpu',
                    'ready', 'rows'):
            self.assertIn(key, doc)
        self.assertEqual(doc['packages']['numpy'], '2.0')
        self.assertIsNone(doc['packages']['jinja2'])
        self.assertEqual(doc['tools']['git'], {'path': '/usr/bin/git', 'version': '1.2'})
        self.assertEqual(doc['tools']['cmake'], {'path': '/usr/bin/cmake', 'version': '1.2'})
        self.assertEqual(doc['llama'], {'path': (root / qdeps.LLAMA_DIR).as_posix(), 'head': PINNED,
                                        'pinned': PINNED, 'state': 'ok'})
        self.assertTrue(doc['engine']['present'])
        self.assertEqual(doc['gpu'], {'name': 'RTX 3090', 'driver': '570.0'})
        self.assertEqual(doc['ready'], {'gguf': True, 'checkpoints': True, 'cuda': True})
        names = [r['name'] for r in doc['rows']]
        self.assertIn('llama.cpp', names)

    def test_status_human_text_not_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.ExitStack() as st:
                for p in status_patches():
                    st.enter_context(p)
                st.enter_context(mock.patch.object(bundled, 'load_bundled', side_effect=ValueError('no')))
                code, out, _ = run_cli(['setup', 'status', '--root', tmp])
        self.assertEqual(code, 0)
        self.assertIn('platform:', out)


class TestSetupActions(unittest.TestCase):
    def test_install_plan_has_no_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(qsetup, 'package_version', return_value=None), \
                    mock.patch.object(qsetup, 'run_tool') as run, \
                    mock.patch.object(qsetup, 'install_python') as ip:
                code, out, _ = run_cli(['setup', 'install', '--root', tmp, '--json'])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertEqual(doc['action'], 'plan')
        self.assertIn('numpy', doc['commands'][0])
        run.assert_not_called()
        ip.assert_not_called()

    def test_install_yes_calls_install_python(self):
        with mock.patch.object(qsetup, 'package_version', return_value=None), \
                mock.patch.object(qsetup, 'install_python', return_value='installed numpy') as ip:
            code, out, _ = run_cli(['setup', 'install', '--yes', '--json'])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertEqual(doc['action'], 'install')
        self.assertEqual(doc['result'], 'installed numpy')
        self.assertTrue(doc['commands'])
        ip.assert_called_once()

    def test_install_transformers_yes(self):
        with mock.patch.object(qsetup, 'install_transformers', return_value='ok') as it:
            code, out, _ = run_cli(['setup', 'install', '--transformers', '--yes', '--json'])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)['result'], 'ok')
        self.assertEqual(it.call_args[0][0], cmd_setup._err)

    def test_fetch_plan_and_yes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(qsetup, 'run_tool') as run, \
                    mock.patch.object(qsetup, 'fetch_llama') as fl:
                code, out, _ = run_cli(['setup', 'fetch', '--root', tmp, '--json'])
                self.assertEqual(json.loads(out)['action'], 'plan')
                self.assertEqual(json.loads(out)['commands'][0][:2], ['git', 'clone'])
                run.assert_not_called()
                fl.assert_not_called()
                fl.return_value = 'llama.cpp at pinned x'
                code, out, _ = run_cli(['setup', 'fetch', '--root', tmp, '--yes', '--json'])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)['action'], 'fetch')
        fl.assert_called_once()
        self.assertEqual(Path(fl.call_args[0][0]), Path(tmp))

    def test_build_plan_and_yes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(qsetup, 'build_engine', return_value='built') as be:
                code, out, _ = run_cli(['setup', 'build', '--cpu', '--root', tmp, '--json'])
                self.assertEqual(code, 0)
                doc = json.loads(out)
                self.assertEqual(doc['action'], 'plan')
                self.assertIn('-DGGML_CUDA=OFF', doc['commands'][0])
                be.assert_not_called()
                code, out, _ = run_cli(['setup', 'build', '--cuda', '--root', tmp, '--yes', '--json'])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)['result'], 'built')
        self.assertEqual(Path(be.call_args[0][0]), Path(tmp))
        self.assertTrue(be.call_args[0][1])

    def test_build_metal_only_on_macos(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(cmd_setup.sys, 'platform', 'win32'), \
                    mock.patch.object(qsetup, 'build_engine') as be:
                code, out, _ = run_cli(['setup', 'build', '--metal', '--root', tmp, '--yes', '--json'])
            self.assertEqual(code, 2)
            self.assertFalse(json.loads(out)['ok'])
            be.assert_not_called()
            with mock.patch.object(cmd_setup.sys, 'platform', 'darwin'), \
                    mock.patch.object(qsetup, 'build_engine', return_value='metal') as be:
                code, out, _ = run_cli(['setup', 'build', '--metal', '--root', tmp, '--yes', '--json'])
            self.assertEqual(code, 0)
            be.assert_called_once()

    def test_error_json_and_exit_2(self):
        with mock.patch.object(qsetup, 'fetch_llama', side_effect=qsetup.DependencyError('git not found')):
            code, out, _ = run_cli(['setup', 'fetch', '--yes', '--json'])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out), {'ok': False, 'error': 'git not found'})

    def test_build_requires_a_mode(self):
        code, _, err = run_cli(['setup', 'build', '--yes'])
        self.assertEqual(code, 2)


if __name__ == '__main__':
    unittest.main()

"""Offline tests for the headless `hub` and `models` commands (no network).

    python -m unittest discover -s test -p "test_cmd_hub.py"
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import bundled, cli, hub as qhub  # noqa: E402

SHA = 'b' * 40


def sib(name, size):
    return SimpleNamespace(rfilename=name, size=size)


GGUF = [sib('LFM3-1.7B-BF16.gguf', 3000), sib('LFM3-1.7B-Q4_K_M.gguf', 1000),
        sib('LFM3-1.7B-Q8_0.gguf', 2000), sib('README.md', 10)]
ST = [sib('model-00001-of-00002.safetensors', 1000), sib('model-00002-of-00002.safetensors', 2000),
      sib('config.json', 20), sib('tokenizer.json', 30)]


class FakeApi:
    def __init__(self, siblings, repo='owner/model-GGUF', base='base/model', quant_repos=()):
        self.siblings, self.repo, self.base, self.quant_repos = siblings, repo, base, quant_repos

    def model_info(self, repo, revision='main', files_metadata=False):
        card = {'base_model': self.base, 'base_model_relation': 'quantized'}
        return SimpleNamespace(sha=SHA, siblings=list(self.siblings), cardData=card, tags=[])

    def list_models(self, filter=None, sort=None, limit=None):
        return [SimpleNamespace(id=r, tags=['exl2'] if 'exl2' in r else ['gguf'],
                                library_name=None if 'exl2' in r else 'gguf', downloads=d, likes=0,
                                createdAt='2025-01-01') for r, d in self.quant_repos[:limit]]


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


def fake_dl(cache_dir, repo, sha):
    calls = []
    snap = qhub.snapshot_dir(cache_dir, repo, sha)

    def dl(repo_id, filename, revision, cache_dir):
        calls.append(filename)
        p = snap / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'GGUF')
        return str(p)
    return dl, calls


class HubInspectFind(unittest.TestCase):
    def test_inspect_json(self):
        api = FakeApi(GGUF)
        with mock.patch.object(qhub, '_default_api', return_value=api):
            code, out, _ = run(['hub', 'inspect', 'owner/model-GGUF', '--json'])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertTrue(doc['ok'])
        self.assertEqual(doc['sha'], SHA)
        self.assertEqual(doc['suggestedReference'], 'LFM3-1.7B-BF16.gguf')
        keys = {a['key']: a for a in doc['assets']}
        self.assertEqual(keys['LFM3-1.7B-Q4_K_M.gguf']['size'], 1000)
        self.assertEqual(keys['LFM3-1.7B-Q4_K_M.gguf']['kind'], 'gguf')
        self.assertIsInstance(doc['cautions'], list)

    def test_find_json(self):
        api = FakeApi(GGUF, quant_repos=[('o/a-GGUF', 5), ('o/b-exl2', 9)])
        with mock.patch.object(qhub, '_default_api', return_value=api):
            code, out, _ = run(['hub', 'find', 'base/model', '--limit', '5', '--json'])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertTrue(doc['ok'])
        self.assertEqual(doc['base'], 'base/model')
        rows = {r['repo']: r for r in doc['rows']}
        self.assertTrue(rows['o/a-GGUF']['scorable'])
        self.assertFalse(rows['o/b-exl2']['scorable'])
        self.assertTrue(rows['o/b-exl2']['reason'])

    def test_error_json(self):
        with mock.patch.object(qhub, '_default_api', return_value=FakeApi(GGUF)):
            code, out, _ = run(['hub', 'inspect', 'https://example.com/x', '--json'])
        self.assertEqual(code, 2)
        doc = json.loads(out)
        self.assertEqual(doc['ok'], False)
        self.assertIn('error', doc)


class HubDownload(unittest.TestCase):
    def test_plan_without_yes_does_nothing(self):
        api = FakeApi(GGUF)
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(qhub, '_default_api', return_value=api), \
                 mock.patch.object(qhub, '_default_downloader', side_effect=AssertionError('downloaded')):
                code, out, _ = run(['hub', 'download', 'owner/model-GGUF', '--quant', 'Q4_K_M',
                                    '--cache-dir', tmp, '--json'])
            self.assertEqual(code, 0)
            doc = json.loads(out)
            self.assertEqual(doc['action'], 'plan')
            self.assertTrue(doc['ok'])
            self.assertEqual([a['key'] for a in doc['assets']], ['LFM3-1.7B-Q4_K_M.gguf'])
            self.assertFalse(list(Path(tmp).rglob('*.gguf')))

    def test_quant_and_reference_download_with_run_args(self):
        api = FakeApi(GGUF)
        with tempfile.TemporaryDirectory() as tmp:
            dl, calls = fake_dl(tmp, 'owner/model-GGUF', SHA)
            with mock.patch.object(qhub, '_default_api', return_value=api), \
                 mock.patch.object(qhub, '_default_downloader', return_value=dl):
                code, out, _ = run(['hub', 'download', 'owner/model-GGUF', '--quant', 'q4_k_m',
                                    '--reference', '--cache-dir', tmp, '--yes', '--json'])
            self.assertEqual(code, 0)
            doc = json.loads(out)
            self.assertEqual(doc['action'], 'download')
            names = [r['name'] for r in doc['results']]
            self.assertEqual(sorted(names), ['LFM3-1.7B-BF16', 'LFM3-1.7B-Q4_K_M'])
            for r in doc['results']:
                for k in ('name', 'kind', 'path', 'bytes', 'cached', 'repo', 'revision'):
                    self.assertIn(k, r)
            argv = doc['runArgs']
            self.assertEqual(argv[0], '--reference')
            self.assertTrue(argv[1].endswith('LFM3-1.7B-BF16.gguf'))
            self.assertEqual(argv[2], '--quant')
            self.assertTrue(argv[3].startswith('Q4_K_M='))
            self.assertTrue(argv[3].endswith('LFM3-1.7B-Q4_K_M.gguf'))

    def test_safetensors_default_checkpoint(self):
        api = FakeApi(ST, repo='owner/Model', quant_repos=())
        snap_calls = []

        def snap_dl(**kw):
            snap_calls.append(kw)
            snap = qhub.snapshot_dir(kw['cache_dir'], kw['repo_id'], kw['revision'])
            for name in kw['allow_patterns']:
                p = snap / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b'x')
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(qhub, '_default_api', return_value=api), \
                 mock.patch.object(qhub, '_default_snapshot_downloader', return_value=snap_dl):
                code, out, _ = run(['hub', 'download', 'owner/Model', '--cache-dir', tmp,
                                    '--yes', '--json'])
            self.assertEqual(code, 0)
            doc = json.loads(out)
            self.assertEqual(doc['results'][0]['kind'], 'checkpoint')
            self.assertEqual(doc['runArgs'][0], '--reference')
            self.assertEqual(len(snap_calls), 1)

    def test_unknown_quant_error_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(qhub, '_default_api', return_value=FakeApi(GGUF)):
                code, out, _ = run(['hub', 'download', 'owner/model-GGUF', '--quant', 'Q9_9',
                                    '--cache-dir', tmp, '--yes', '--json'])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)['ok'], False)


class ModelsCommands(unittest.TestCase):
    def _write(self, root, files=()):
        quants = {}
        for q in ('BF16', 'Q8_0', 'Q4_K_M', 'Q3_K_M'):
            rel = f'cache/gguf/LFM3-1.7B-{q}.gguf'
            if q in files:
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(b'x' * 16)
            entry = {'quant': q, 'path': rel, 'bytes': 16}
            if q == 'Q3_K_M':
                entry['derivation'] = {'tool': 'llama-quantize'}
            quants[q] = entry
        doc = {'model': 'LiquidAI/LFM3-1.7B', 'repo': bundled.gguf_dl.REPO,
               'revision': bundled.gguf_dl.REVISION, 'quants': quants}
        p = root / bundled.BUNDLED_REL
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc), encoding='utf-8')
        return p

    def test_models_list_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, files=('BF16',))
            code, out, _ = run(['models', 'list', '--root', tmp, '--json'])
        self.assertEqual(code, 0)
        doc = json.loads(out)
        self.assertTrue(doc['ok'])
        rows = {r['name']: r for r in doc['entries']}
        self.assertTrue(rows['BF16']['present'])
        self.assertEqual(rows['Q8_0']['status'], 'missing')
        self.assertTrue(rows['Q3_K_M']['derived'])
        self.assertEqual(rows['Q3_K_M']['derivedFrom'], 'BF16')

    def test_models_download_plan_no_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, files=())
            with mock.patch.object(bundled, 'download_bundled', side_effect=AssertionError('ran')):
                code, out, _ = run(['models', 'download', '--quants', 'Q8_0,Q3_K_M',
                                    '--root', tmp, '--json'])
            self.assertEqual(code, 0)
            doc = json.loads(out)
            self.assertEqual(doc['action'], 'plan')
            self.assertEqual(doc['fetch'], ['BF16', 'Q8_0'])
            self.assertEqual([d['name'] for d in doc['derive']], ['Q3_K_M'])
            self.assertFalse(list((root / 'cache').rglob('*.gguf')) if (root / 'cache').exists() else [])

    def test_models_download_with_yes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, files=())
            with mock.patch.object(bundled, 'download_bundled', return_value='downloaded BF16, Q4_K_M') as dl:
                code, out, _ = run(['models', 'download', '--root', tmp, '--yes', '--json'])
            self.assertEqual(code, 0)
            self.assertEqual(dl.call_count, 1)
            doc = json.loads(out)
            self.assertEqual(doc['action'], 'download')
            self.assertEqual(doc['result'], 'downloaded BF16, Q4_K_M')
            self.assertEqual(doc['quants'], [bundled.DEFAULT_QUANT])

    def test_models_unknown_quant_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp), files=())
            code, out, _ = run(['models', 'download', '--quants', 'NOPE', '--root', tmp, '--json'])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)['ok'], False)


if __name__ == '__main__':
    unittest.main()

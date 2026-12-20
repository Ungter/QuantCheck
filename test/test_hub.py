"""Offline tests for quantcheck.hub and the Hub TUI pane.

No network, no huggingface_hub and no downloads: the HfApi, hf_hub_download and
snapshot_download entry points are replaced by fakes that write tiny files into
a temporary cache. Widget tests host the pane in a TabPane of a throwaway app
whose screen records run_job and use_download calls; they are skipped when
Textual is not installed.

    python -m unittest discover -s test -p "test_*.py"
"""
import asyncio
import contextlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import hub as qhub  # noqa: E402

SHA = 'a' * 40
EXL3_REPO = 'Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw'
EXL3_URL = 'https://huggingface.co/' + EXL3_REPO


def sibling(name, size):
    return SimpleNamespace(rfilename=name, size=size)


def fake_api(sha=SHA, siblings=()):
    class Api:
        def __init__(self):
            self.calls = []

        def model_info(self, repo, revision='main', files_metadata=False):
            self.calls.append((repo, revision, files_metadata))
            return SimpleNamespace(sha=sha, siblings=list(siblings))
    return Api()


def broken_api(message):
    class Api:
        def model_info(self, *a, **k):
            raise RuntimeError(message)
    return Api()


GGUF_SIBLINGS = [
    sibling('LFM3-1.7B-BF16.gguf', 3000),
    sibling('LFM3-1.7B-Q4_K_M.gguf', 1000),
    sibling('nested/part-Q8_0.gguf', 800),
    sibling('README.md', 100),
    sibling('convert.py', 50),
    sibling('pytorch_model.bin', 2000),
]

ST_SIBLINGS = [
    sibling('model-00001-of-00002.safetensors', 1000),
    sibling('model-00002-of-00002.safetensors', 2000),
    sibling('model.safetensors.index.json', 10),
    sibling('config.json', 20),
    sibling('tokenizer.json', 30),
    sibling('tokenizer.model', 40),
    sibling('modeling_deepseek.py', 50),
    sibling('pytorch_model.bin', 60),
]

EXL3_SIBLINGS = [
    sibling('model-00001-of-00002.safetensors', 100 << 30),
    sibling('model-00002-of-00002.safetensors', 99 << 30),
    sibling('config.json', 200),
    sibling('tokenizer.json', 100),
]


def gguf_inspection():
    return qhub.inspect_url('owner/model-GGUF', api=fake_api(siblings=GGUF_SIBLINGS))


def fake_gguf_downloader(cache_dir, repo, sha, content=b'GGUF'):
    calls = []
    snap = qhub.snapshot_dir(cache_dir, repo, sha)

    def dl(repo_id, filename, revision, cache_dir):
        calls.append((repo_id, filename, revision, cache_dir))
        path = snap / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return str(path)
    return dl, calls


def fake_snapshot_downloader(cache_dir, repo, sha, files):
    calls = []
    snap = qhub.snapshot_dir(cache_dir, repo, sha)

    def dl(**kw):
        calls.append(kw)
        for name in files:
            path = snap / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'x')
        return str(snap)
    return dl, calls


class ParseTest(unittest.TestCase):
    def test_bare_owner_name_and_model_url(self):
        for text in (EXL3_URL, EXL3_REPO, 'https://www.huggingface.co/' + EXL3_REPO + '/'):
            ref = qhub.parse_url(text)
            self.assertEqual(ref['repo'], EXL3_REPO)
            self.assertEqual(ref['revision'], 'main')
            self.assertIsNone(ref['file'])
            self.assertEqual(ref['kind'], 'model')

    def test_tree_blob_and_resolve_links(self):
        ref = qhub.parse_url('https://huggingface.co/owner/model/tree/main/nested')
        self.assertEqual((ref['revision'], ref['subdir'], ref['file']), ('main', 'nested', None))
        ref = qhub.parse_url('https://huggingface.co/owner/model/tree/deadbeef01')
        self.assertEqual(ref['revision'], 'deadbeef01')
        ref = qhub.parse_url('https://huggingface.co/owner/model/blob/main/m-Q4_K_M.gguf?download=true')
        self.assertEqual((ref['revision'], ref['file'], ref['kind']), ('main', 'm-Q4_K_M.gguf', 'blob'))
        ref = qhub.parse_url('https://huggingface.co/owner/model/resolve/main/sub/m.gguf')
        self.assertEqual((ref['revision'], ref['file']), ('main', 'sub/m.gguf'))

    def test_rejects_non_hf_urls_and_traversal(self):
        bad = ['https://example.com/owner/model', 'https://huggingface.co.evil.com/owner/model',
               'ftp://huggingface.co/owner/model', 'https://user:pw@huggingface.co/owner/model',
               'owner/model/blob/main/../../secret.gguf', 'owner/model/tree/%2e%2e',
               'owner', 'owner/model/extra', 'owner/model/tree/', '',
               'C:\\models\\owner', 'owner/model/tree/mai..n']
        for text in bad:
            with self.assertRaises(qhub.HubError, msg=text):
                qhub.parse_url(text)

    def test_rejects_code_and_pickle_file_links(self):
        for name in ('pytorch_model.bin', 'model.pt', 'convert.py', 'run.bat'):
            with self.assertRaises(qhub.HubError, msg=name):
                qhub.parse_url(f'https://huggingface.co/owner/model/resolve/main/{name}')


class InspectTest(unittest.TestCase):
    def test_gguf_repo_pins_commit_and_filters_assets(self):
        api = fake_api(siblings=GGUF_SIBLINGS)
        info = qhub.inspect_url('https://huggingface.co/owner/model-GGUF', api=api)
        self.assertEqual(api.calls, [('owner/model-GGUF', 'main', True)])
        self.assertEqual(info['sha'], SHA)
        self.assertEqual(sorted(info['assets']),
                         ['LFM3-1.7B-BF16.gguf', 'LFM3-1.7B-Q4_K_M.gguf', 'nested/part-Q8_0.gguf'])
        for asset in info['assets'].values():
            self.assertTrue(all(f.endswith('.gguf') for f in asset['files']))
        self.assertEqual(info['assets']['LFM3-1.7B-BF16.gguf']['size'], 3000)
        joined = ' '.join(info['cautions'])
        self.assertIn('code file', joined)
        self.assertIn('pickle weight file', joined)
        self.assertEqual(info['default'], 'LFM3-1.7B-BF16.gguf')

    def test_safetensors_checkpoint_asset(self):
        info = qhub.inspect_url('owner/model', api=fake_api(siblings=ST_SIBLINGS))
        self.assertEqual(list(info['assets']), ['checkpoint'])
        asset = info['assets']['checkpoint']
        self.assertEqual(asset['files'], ['model-00001-of-00002.safetensors',
                                          'model-00002-of-00002.safetensors',
                                          'config.json', 'model.safetensors.index.json',
                                          'tokenizer.json', 'tokenizer.model'])
        self.assertEqual(asset['size'], 3100)
        self.assertNotIn('modeling_deepseek.py', asset['files'])
        self.assertNotIn('pytorch_model.bin', asset['files'])
        self.assertEqual(info['default'], 'checkpoint')

    def test_blob_link_selects_its_asset(self):
        ref = qhub.parse_url('https://huggingface.co/owner/model-GGUF/blob/main/LFM3-1.7B-Q4_K_M.gguf')
        info = qhub.inspect_url(ref['url'], api=fake_api(siblings=GGUF_SIBLINGS))
        self.assertEqual(list(info['assets']), ['LFM3-1.7B-Q4_K_M.gguf'])
        self.assertEqual(info['default'], 'LFM3-1.7B-Q4_K_M.gguf')
        with self.assertRaises(qhub.HubError):
            qhub.inspect_url('https://huggingface.co/owner/model-GGUF/blob/main/missing.gguf',
                             api=fake_api(siblings=GGUF_SIBLINGS))
        with self.assertRaises(qhub.HubError):
            qhub.inspect_url('https://huggingface.co/owner/model-GGUF/blob/main/README.md',
                             api=fake_api(siblings=GGUF_SIBLINGS))

    def test_tree_subdir_scopes_the_assets(self):
        info = qhub.inspect_url('https://huggingface.co/owner/model-GGUF/tree/main/nested',
                                api=fake_api(siblings=GGUF_SIBLINGS))
        self.assertEqual(list(info['assets']), ['nested/part-Q8_0.gguf'])

    def test_split_gguf_groups_parts(self):
        sibs = [sibling('big-00001-of-00002.gguf', 100), sibling('big-00002-of-00002.gguf', 200)]
        info = qhub.inspect_url('owner/model', api=fake_api(siblings=sibs))
        asset = info['assets']['big-00001-of-00002.gguf']
        self.assertEqual(asset['files'], ['big-00001-of-00002.gguf', 'big-00002-of-00002.gguf'])
        self.assertEqual(asset['size'], 300)
        self.assertIn('split 2 parts', asset['label'])
        info = qhub.inspect_url('https://huggingface.co/owner/model/blob/main/big-00002-of-00002.gguf',
                                api=fake_api(siblings=sibs))
        self.assertEqual(info['assets']['big-00001-of-00002.gguf']['files'], asset['files'])

    def test_exl3_example_is_accepted_with_cautions(self):
        info = qhub.inspect_url(EXL3_URL, api=fake_api(siblings=EXL3_SIBLINGS))
        self.assertEqual(info['repo'], EXL3_REPO)
        self.assertEqual(info['sha'], SHA)
        asset = info['assets']['checkpoint']
        self.assertEqual(asset['size'], (199 << 30) + 300)
        joined = ' '.join(info['cautions'])
        self.assertIn('EXL3', joined)
        self.assertIn('Engram', joined)
        self.assertIn('very large download', joined)

    def test_rejects_repos_without_usable_weights(self):
        with self.assertRaises(qhub.HubError) as cm:
            qhub.inspect_url('owner/model', api=fake_api(siblings=[sibling('pytorch_model.bin', 5)]))
        self.assertIn('only pickle weight files', str(cm.exception))
        with self.assertRaises(qhub.HubError):
            qhub.inspect_url('owner/model', api=fake_api(siblings=[sibling('README.md', 5)]))

    def test_lookup_and_pin_failures(self):
        with self.assertRaises(qhub.HubError) as cm:
            qhub.inspect_url('owner/model', api=broken_api('denied for hf_abcdef123456'))
        self.assertIn('lookup failed', str(cm.exception))
        self.assertNotIn('hf_abcdef123456', str(cm.exception))
        with self.assertRaises(qhub.HubError) as cm:
            qhub.inspect_url('owner/model', api=fake_api(sha='deadbeef', siblings=GGUF_SIBLINGS))
        self.assertIn('could not pin an immutable commit', str(cm.exception))

    def test_huggingface_hub_is_optional(self):
        with mock.patch.dict(sys.modules, {'huggingface_hub': None}):
            with self.assertRaises(qhub.HubError) as cm:
                qhub.inspect_url('owner/model')
        self.assertIn('huggingface_hub is not installed', str(cm.exception))

    def test_unsafe_sibling_paths_are_ignored(self):
        sibs = [sibling('../evil.gguf', 5), sibling('ok.gguf', 7)]
        info = qhub.inspect_url('owner/model', api=fake_api(siblings=sibs))
        self.assertEqual(list(info['assets']), ['ok.gguf'])
        self.assertTrue(any('unsafe path' in c for c in info['cautions']))


class PlanTest(unittest.TestCase):
    def test_disk_check_fails_closed_and_passes(self):
        info = gguf_inspection()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(qhub.HubError) as cm:
                qhub.plan_download(info, 'LFM3-1.7B-BF16.gguf', cache_dir=Path(tmp) / 'cache',
                                   free_bytes=1000)
            self.assertIn('insufficient free disk space', str(cm.exception))
            plan = qhub.plan_download(info, 'LFM3-1.7B-BF16.gguf', cache_dir=Path(tmp) / 'cache',
                                      free_bytes=1 << 40)
            self.assertEqual(plan['bytes'], 3000)
            self.assertFalse(plan['cached'])

    def test_unknown_size_fails_closed(self):
        info = qhub.inspect_url('owner/model', api=fake_api(siblings=[sibling('m.gguf', None)]))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(qhub.HubError) as cm:
                qhub.plan_download(info, 'm.gguf', cache_dir=Path(tmp))
        self.assertIn('size of m.gguf is unknown', str(cm.exception))

    def test_cache_reuse_skips_the_disk_check(self):
        info = gguf_inspection()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'cache'
            snap = qhub.snapshot_dir(cache, 'owner/model-GGUF', SHA)
            snap.mkdir(parents=True)
            (snap / 'LFM3-1.7B-BF16.gguf').write_bytes(b'x')
            plan = qhub.plan_download(info, 'LFM3-1.7B-BF16.gguf', cache_dir=cache, free_bytes=0)
            self.assertTrue(plan['cached'])
            self.assertEqual(plan['snapshot_dir'], snap)

    def test_unknown_asset_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(qhub.HubError):
                qhub.plan_download(gguf_inspection(), 'nope', cache_dir=Path(tmp))


class DownloadTest(unittest.TestCase):
    def test_gguf_download_then_cache_reuse(self):
        info = gguf_inspection()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'cache'
            log = []
            dl, calls = fake_gguf_downloader(cache, 'owner/model-GGUF', SHA)
            result = qhub.download(info, 'LFM3-1.7B-Q4_K_M.gguf', cache_dir=cache, log=log.append,
                                   downloader=dl)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1], 'LFM3-1.7B-Q4_K_M.gguf')
            self.assertFalse(result['cached'])
            self.assertEqual(result['path'], qhub.snapshot_dir(cache, 'owner/model-GGUF', SHA)
                             / 'LFM3-1.7B-Q4_K_M.gguf')
            self.assertTrue(result['path'].is_file())
            self.assertTrue(result['path'].read_bytes().startswith(b'GGUF'))
            dl2, calls2 = fake_gguf_downloader(cache, 'owner/model-GGUF', SHA)
            again = qhub.download(info, 'LFM3-1.7B-Q4_K_M.gguf', cache_dir=cache, downloader=dl2)
            self.assertEqual(calls2, [])
            self.assertTrue(again['cached'])
            joined = '\n'.join(log)
            self.assertIn('owner/model-GGUF', joined)
            self.assertIn(SHA, joined)
            self.assertNotIn('hf_', joined)

    def test_split_gguf_downloads_every_part(self):
        sibs = [sibling('big-00001-of-00002.gguf', 100), sibling('big-00002-of-00002.gguf', 200)]
        info = qhub.inspect_url('owner/model', api=fake_api(siblings=sibs))
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'cache'
            dl, calls = fake_gguf_downloader(cache, 'owner/model', SHA)
            result = qhub.download(info, 'big-00001-of-00002.gguf', cache_dir=cache, downloader=dl)
            self.assertEqual(len(calls), 2)
            self.assertEqual(result['path'].name, 'big-00001-of-00002.gguf')

    def test_checkpoint_download_uses_exact_safe_patterns(self):
        info = qhub.inspect_url('owner/model', api=fake_api(siblings=ST_SIBLINGS))
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'cache'
            files = info['assets']['checkpoint']['files']
            dl, calls = fake_snapshot_downloader(cache, 'owner/model', SHA, files)
            result = qhub.download(info, 'checkpoint', cache_dir=cache, snapshot_downloader=dl)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['allow_patterns'], files)
            self.assertNotIn('modeling_deepseek.py', calls[0]['allow_patterns'])
            self.assertNotIn('pytorch_model.bin', calls[0]['allow_patterns'])
            self.assertEqual(result['path'], qhub.snapshot_dir(cache, 'owner/model', SHA))
            self.assertFalse(result['cached'])
            dl2, calls2 = fake_snapshot_downloader(cache, 'owner/model', SHA, files)
            again = qhub.download(info, 'checkpoint', cache_dir=cache, snapshot_downloader=dl2)
            self.assertEqual(calls2, [])
            self.assertTrue(again['cached'])

    def test_failures_raise_hub_error_and_redact_tokens(self):
        info = gguf_inspection()
        with tempfile.TemporaryDirectory() as tmp:
            def failing(repo, filename, revision, cache_dir):
                raise RuntimeError('401 unauthorized for hf_abcdef123456')
            with self.assertRaises(qhub.HubError) as cm:
                qhub.download(info, 'LFM3-1.7B-Q4_K_M.gguf', cache_dir=Path(tmp) / 'cache',
                              downloader=failing)
            self.assertIn('download failed', str(cm.exception))
            self.assertNotIn('hf_abcdef123456', str(cm.exception))

        def empty_snapshot(**kw):
            return kw.get('cache_dir')
        st_info = qhub.inspect_url('owner/model', api=fake_api(siblings=ST_SIBLINGS))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(qhub.HubError) as cm:
                qhub.download(st_info, 'checkpoint', cache_dir=Path(tmp) / 'cache',
                              snapshot_downloader=empty_snapshot)
            self.assertIn('snapshot incomplete', str(cm.exception))

        def ghost(repo, filename, revision, cache_dir):
            return str(Path(cache_dir) / 'ghost.gguf')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(qhub.HubError) as cm:
                qhub.download(info, 'LFM3-1.7B-Q4_K_M.gguf', cache_dir=Path(tmp) / 'cache',
                              downloader=ghost)
            self.assertIn('produced no file', str(cm.exception))


def model_item(repo, downloads=0, likes=0, library=None, tags=(), **extra):
    return SimpleNamespace(id=repo, downloads=downloads, likes=likes, library_name=library,
                           tags=list(tags), createdAt='2026-01-01T00:00:00.000Z', **extra)


class FakeQuantApi:
    def __init__(self, infos=None, items=(), error=None):
        self.infos = infos or {}
        self.items = list(items)
        self.error = error
        self.info_calls, self.list_calls = [], []

    def model_info(self, repo, revision=None, files_metadata=False):
        self.info_calls.append(repo)
        if repo not in self.infos:
            raise RuntimeError(f'404 for {repo}')
        return SimpleNamespace(**self.infos[repo])

    def list_models(self, **kwargs):
        self.list_calls.append(kwargs)
        if self.error:
            raise RuntimeError(self.error)
        return iter(self.items)


BASE = 'LiquidAI/LFM3-1.7B'


class FindQuantsTest(unittest.TestCase):
    def test_base_link_lists_quants_sorted_and_limited(self):
        api = FakeQuantApi(
            infos={BASE: {'tags': ['text-generation', 'base_model:LiquidAI/LFM3-1.7B-Base'],
                          'cardData': {'base_model': 'LiquidAI/LFM3-1.7B-Base'},
                          'library_name': 'transformers'}},
            items=[model_item('b/model-GGUF', 10, 1, 'gguf', ['gguf']),
                   model_item('a/model-GGUF', 900, 5, 'gguf', ['gguf']),
                   model_item('c/model-GGUF', 50, 2, 'gguf', ['gguf'])])
        out = qhub.find_quants('https://huggingface.co/' + BASE, api=api, limit=2)
        self.assertEqual(out['base'], BASE)
        self.assertEqual([r['repo'] for r in out['rows']], ['a/model-GGUF', 'c/model-GGUF'])
        call = api.list_calls[0]
        self.assertEqual(call['filter'], 'base_model:quantized:' + BASE)
        self.assertEqual(call['sort'], 'downloads')
        self.assertEqual(call['limit'], 2)
        row = out['rows'][0]
        self.assertEqual(set(row), {'repo', 'format', 'downloads', 'likes', 'lastModified',
                                    'scorable', 'reason'})
        self.assertEqual((row['downloads'], row['likes']), (900, 5))
        self.assertTrue(row['scorable'])
        self.assertIsNone(row['reason'])

    def test_quant_repo_link_resolves_base_from_tag_or_card(self):
        quant = 'owner/model-GGUF'
        api = FakeQuantApi(infos={quant: {'tags': ['gguf', 'base_model:quantized:' + BASE]}})
        out = qhub.find_quants('https://huggingface.co/%s/blob/main/x-Q4_K_M.gguf' % quant, api=api)
        self.assertEqual(out['base'], BASE)
        self.assertEqual(out['rows'], [])
        self.assertEqual(api.list_calls[0]['filter'], 'base_model:quantized:' + BASE)

        api2 = FakeQuantApi(infos={'owner/awq': {'tags': ['awq'], 'library_name': 'transformers',
                                                  'cardData': {'base_model': BASE,
                                                               'base_model_relation': 'quantized'}}})
        self.assertEqual(qhub.find_quants('owner/awq', api=api2)['base'], BASE)

    def test_formats_and_scorability(self):
        cases = [
            (model_item('o/m-GGUF', library='gguf', tags=['gguf']), 'gguf', True),
            (model_item('o/m-exl3', tags=['exl3']), 'exl3', True),
            (model_item('o/m-exl2', tags=['exl2']), 'exl2', False),
            (model_item('o/m-AWQ', tags=['awq', '4-bit'], library='transformers'), 'awq', True),
            (model_item('o/m-GPTQ', tags=['gptq']), 'gptq', True),
            (model_item('o/m-bnb', tags=['bitsandbytes', '4-bit']), 'bitsandbytes', True),
            (model_item('o/m-fp8', tags=['compressed-tensors', 'fp8']), 'compressed-tensors', True),
            (model_item('o/m-fp8b', library='fp8'), 'fp8', True),
            (model_item('o/m-mlx', tags=['mlx']), 'mlx', False),
            (model_item('o/m-onnx', tags=['onnx']), 'onnx', False),
            (model_item('o/m-plain', tags=['transformers']), 'other', False),
        ]
        api = FakeQuantApi(infos={BASE: {'tags': []}}, items=[c[0] for c in cases])
        rows = {r['repo']: r for r in qhub.find_quants(BASE, api=api)['rows']}
        for item, fmt, scorable in cases:
            row = rows[item.id]
            self.assertEqual(row['format'], fmt, item.id)
            self.assertEqual(row['scorable'], scorable, item.id)
            if scorable:
                self.assertIsNone(row['reason'], item.id)
            else:
                self.assertTrue(row['reason'], item.id)

    def test_find_quants_failures_are_redacted(self):
        api = FakeQuantApi(infos={BASE: {'tags': []}}, error='boom hf_abcdef123456')
        with self.assertRaises(qhub.HubError) as cm:
            qhub.find_quants(BASE, api=api)
        self.assertIn('quant search failed', str(cm.exception))
        self.assertNotIn('hf_abcdef123456', str(cm.exception))
        with self.assertRaises(qhub.HubError):
            qhub.find_quants('owner/missing', api=FakeQuantApi())


class QuantNameTest(unittest.TestCase):
    def test_gguf_quant_name(self):
        cases = {
            'Model-Q4_K_M.gguf': 'Q4_K_M',
            'model.IQ3_XXS-00001-of-00002.gguf': 'IQ3_XXS',
            'deepseek-Q4_K_M-00001-of-00002.gguf': 'Q4_K_M',
            'LFM3-1.7B-BF16.gguf': 'BF16',
            'x-F16.gguf': 'F16',
            'x-F32.gguf': 'F32',
            'x-Q8_0.gguf': 'Q8_0',
            'x-MXFP4.gguf': 'MXFP4',
            'x-IQ4_NL.gguf': 'IQ4_NL',
            'nested/part-Q8_0.gguf': 'Q8_0',
            'model.gguf': None,
            'README.md': None,
            None: None,
        }
        for name, want in cases.items():
            self.assertEqual(qhub.gguf_quant_name(name), want, name)

    def test_suggest_reference(self):
        info = gguf_inspection()
        self.assertEqual(qhub.suggest_reference(info), 'LFM3-1.7B-BF16.gguf')
        f16 = qhub.inspect_url('owner/m', api=fake_api(siblings=[
            sibling('m-Q4_K_M.gguf', 10), sibling('m-F16.gguf', 20)]))
        self.assertEqual(qhub.suggest_reference(f16), 'm-F16.gguf')
        no_ref = qhub.inspect_url('owner/m', api=fake_api(siblings=[sibling('m-Q4_K_M.gguf', 10)]))
        self.assertIsNone(qhub.suggest_reference(no_ref))
        st = qhub.inspect_url('owner/m', api=fake_api(siblings=ST_SIBLINGS))
        self.assertIsNone(qhub.suggest_reference(st))
        self.assertIsNone(qhub.suggest_reference({}))


class DownloadManyTest(unittest.TestCase):
    KEYS = ['LFM3-1.7B-Q4_K_M.gguf', 'LFM3-1.7B-BF16.gguf']

    def test_download_many_fetches_all_and_reuses_cache(self):
        info = gguf_inspection()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'cache'
            log = []
            dl, calls = fake_gguf_downloader(cache, 'owner/model-GGUF', SHA)
            results = qhub.download_many(info, self.KEYS, cache_dir=cache, log=log.append,
                                         downloader=dl)
            self.assertEqual([c[1] for c in calls], self.KEYS)
            self.assertEqual([r['asset'] for r in results], self.KEYS)
            self.assertTrue(all(r['path'].is_file() for r in results))
            self.assertTrue(all(not r['cached'] for r in results))
            dl2, calls2 = fake_gguf_downloader(cache, 'owner/model-GGUF', SHA)
            again = qhub.download_many(info, self.KEYS, cache_dir=cache, downloader=dl2)
            self.assertEqual(calls2, [])
            self.assertTrue(all(r['cached'] for r in again))

    def test_download_many_checks_total_free_space_once(self):
        info = gguf_inspection()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'cache'
            dl, calls = fake_gguf_downloader(cache, 'owner/model-GGUF', SHA)
            # Enough for either asset alone, not for both together.
            free = qhub.DISK_MARGIN_MIN + 100000
            with self.assertRaises(qhub.HubError) as cm:
                qhub.download_many(info, self.KEYS, cache_dir=cache, downloader=dl,
                                   free_bytes=free)
            self.assertIn('insufficient free disk space', str(cm.exception))
            self.assertEqual(calls, [])
            enough = 2 * qhub.DISK_MARGIN_MIN + 100000
            results = qhub.download_many(info, self.KEYS, cache_dir=cache, downloader=dl,
                                         free_bytes=enough)
            self.assertEqual(len(results), 2)
            self.assertEqual(len(calls), 2)

    def test_download_many_rejects_bad_keys(self):
        info = gguf_inspection()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(qhub.HubError):
                qhub.download_many(info, [], cache_dir=Path(tmp))
            with self.assertRaises(qhub.HubError):
                qhub.download_many(info, ['nope.gguf'], cache_dir=Path(tmp), free_bytes=1 << 40)


def textual_available():
    try:
        from quantcheck.tui import textual_available
    except Exception:
        return False
    return textual_available()


@unittest.skipUnless(textual_available(), 'textual not installed')
class TestHubPane(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from quantcheck.tui import hub as hui
        self.hui = hui
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    @contextlib.asynccontextmanager
    async def pane_app(self, pane, size=(80, 26)):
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

    async def test_inspect_and_download_call_the_screen_hooks(self):
        pane = self.hui.HubPane(root=self.dir)
        api = fake_api(siblings=GGUF_SIBLINGS)
        with mock.patch.object(qhub, '_default_api', lambda: api):
            async with self.pane_app(pane) as (pilot, app):
                screen = app.screen
                self.assertTrue(pane.query_one('#hub-download').disabled)
                pane.query_one('#hub-url').value = 'https://huggingface.co/owner/model-GGUF/tree/main'
                await pilot.click('#hub-inspect')
                self.assertTrue(await self.wait_for(pilot, lambda: pane.inspection is not None))
                text = str(pane.query_one('#hub-info').content)
                self.assertIn(SHA, text)
                self.assertIn('pickle', text)
                self.assertFalse(pane.query_one('#hub-download').disabled)
                self.assertFalse(pane.query_one('#hub-asset').disabled)
                self.assertEqual(pane.query_one('#hub-name').value, 'LFM3-1.7B-BF16')
                pane.query_one('#hub-asset').value = 'LFM3-1.7B-Q4_K_M.gguf'
                await pilot.pause()
                self.assertEqual(pane.query_one('#hub-name').value, 'LFM3-1.7B-Q4_K_M')
                pane.query_one('#hub-role').value = 'quant'
                pane.query_one('#hub-name').value = 'Q4_K_M'
                target = self.dir / 'cache' / 'hub' / 'out.gguf'
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b'GGUF')
                result = {'path': target, 'cached': False, 'repo': 'owner/model-GGUF',
                          'revision': SHA, 'asset': 'LFM3-1.7B-Q4_K_M.gguf', 'kind': 'gguf',
                          'files': ['LFM3-1.7B-Q4_K_M.gguf'], 'bytes': 1000, 'name': 'Q4_K_M',
                          'label': 'LFM3-1.7B-Q4_K_M.gguf'}
                with mock.patch.object(qhub, 'download', return_value=result) as dl:
                    await pilot.click('#hub-download')
                    await pilot.pause()
                dl.assert_called_once()
                self.assertEqual(len(screen.jobs), 1)
                self.assertIn('Download', screen.jobs[0])
                self.assertIn(SHA[:12], screen.jobs[0])
                self.assertEqual(screen.used, [('quant', 'Q4_K_M', target)])
                self.assertIn('downloaded: Q4_K_M', str(pane.query_one('#hub-note').content))

    async def test_unsafe_name_and_disk_failure_block_the_job(self):
        pane = self.hui.HubPane(root=self.dir)
        api = fake_api(siblings=GGUF_SIBLINGS)
        with mock.patch.object(qhub, '_default_api', lambda: api):
            async with self.pane_app(pane) as (pilot, app):
                screen = app.screen
                pane.query_one('#hub-url').value = 'owner/model-GGUF'
                await pilot.click('#hub-inspect')
                self.assertTrue(await self.wait_for(pilot, lambda: pane.inspection is not None))
                pane.query_one('#hub-role').value = 'quant'
                pane.query_one('#hub-name').value = '../evil'
                await pilot.click('#hub-download')
                await pilot.pause()
                self.assertEqual(screen.jobs, [])
                note = str(pane.query_one('#hub-note').content)
                self.assertIn('error:', note)
                self.assertIn('path', note)
                pane.query_one('#hub-name').value = 'Q4_K_M'
                with mock.patch.object(qhub, 'plan_download',
                                       side_effect=qhub.HubError('insufficient free disk space')):
                    # A second click can land inside the button's press animation and be ignored.
                    pane.query_one('#hub-download').press()
                    await pilot.pause()
                self.assertEqual(screen.jobs, [])
                self.assertIn('insufficient free disk space',
                              str(pane.query_one('#hub-note').content))

    async def test_invalid_url_and_lookup_error_show_notes(self):
        pane = self.hui.HubPane(root=self.dir)
        async with self.pane_app(pane) as (pilot, app):
            pane.query_one('#hub-url').value = 'https://example.com/owner/model'
            with mock.patch.object(qhub, 'inspect_url',
                                   side_effect=AssertionError('must not be called')):
                await pilot.click('#hub-inspect')
                await pilot.pause()
            self.assertIn('not a Hugging Face link', str(pane.query_one('#hub-note').content))
            self.assertIsNone(pane.inspection)
            self.assertTrue(pane.query_one('#hub-download').disabled)
            pane.query_one('#hub-url').value = 'owner/model'
            with mock.patch.object(qhub, 'inspect_url',
                                   side_effect=qhub.HubError('lookup failed for owner/model: 404')):
                pane.query_one('#hub-inspect').press()   # a second click can be swallowed by the press animation
                self.assertTrue(await self.wait_for(
                    pilot, lambda: 'lookup failed' in str(pane.query_one('#hub-note').content)))
            self.assertIsNone(pane.inspection)
            self.assertFalse(pane.query_one('#hub-inspect').disabled)
            self.assertTrue(pane.query_one('#hub-download').disabled)

    async def test_exl3_link_is_accepted_with_cautions(self):
        pane = self.hui.HubPane(root=self.dir)
        api = fake_api(siblings=EXL3_SIBLINGS)
        with mock.patch.object(qhub, '_default_api', lambda: api):
            async with self.pane_app(pane) as (pilot, app):
                pane.query_one('#hub-url').value = EXL3_URL
                await pilot.click('#hub-inspect')
                self.assertTrue(await self.wait_for(pilot, lambda: pane.inspection is not None))
                text = str(pane.query_one('#hub-info').content)
                self.assertIn(EXL3_REPO, text)
                self.assertIn(SHA, text)
                self.assertIn('EXL3', text)
                self.assertIn('Engram', text)
                self.assertFalse(pane.query_one('#hub-download').disabled)
                self.assertEqual(pane.inspection['assets']['checkpoint']['size'], (199 << 30) + 300)


if __name__ == '__main__':
    unittest.main()

"""Tests for the reference cache: persistent hash cache (model_files), reference
pack cache (refpack) and reference workload-generation cache (outcomes).

No model and no GPU: test/fake_qc_logits.py stands in for qc_logits behind a tiny
wrapper that logs every invocation, so a cache hit is proven by the absence of a
reference invocation (quants, scoring and judging still run).

    python -m unittest discover -s test -p "test_*.py"
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import test_cli as tc  # noqa: E402
from quantcheck import cli, model_files, outcomes, refpack  # noqa: E402

FAKE = str(ROOT / 'test' / 'fake_qc_logits.py')
WRAPPER = (
    "import os, runpy, sys\n"
    "with open(os.environ['QC_INVOKE_LOG'], 'a', encoding='utf-8') as f:\n"
    "    f.write(' '.join(sys.argv[1:]) + '\\n')\n"
    "sys.argv = [{fake!r}] + sys.argv[1:]\n"
    "runpy.run_path({fake!r}, run_name='__main__')\n"
)
FIXED_TIME = time.struct_time((2026, 1, 2, 3, 4, 5, 4, 2, 0))


class CacheCase(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='qc-cache-'))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.cache = self.dir / 'cache'
        self.log = self.dir / 'invocations.log'
        self.wrapper = self.write_wrapper('wrap_qc.py')
        self.ref = self.dir / 'LFM3-1.7B-BF16.gguf'
        self.q4 = self.dir / 'LFM3-1.7B-Q4_K_M.gguf'
        self.q8 = self.dir / 'LFM3-1.7B-Q8_0.gguf'
        tc.write_mini_gguf(self.ref)
        tc.write_mini_gguf(self.q4)
        tc.write_mini_gguf(self.q8, pad=4096)
        self.prompts = self.dir / 'prompts.json'
        self.prompts.write_text(json.dumps({'prompts': [
            {'id': 'p0', 'prompt': 'hello world'}, {'id': 'p1', 'prompt': 'second prompt'}]}),
            encoding='utf-8')
        self.tag = 'mini-qa'
        self.workload = self.dir / f'{self.tag}.jsonl'
        cases = [
            {'id': 'c1', 'messages': [{'role': 'user', 'content': 'say hi'}], 'max_tokens': 4,
             'check': {'type': 'regex', 'pattern': '^[a-z]+$'}},
            {'id': 'c2', 'prompt': 'raw prompt', 'max_tokens': 3,
             'check': {'type': 'regex', 'pattern': '^[a-z]+$'}},
        ]
        self.workload.write_text('\n'.join(json.dumps(c) for c in cases) + '\n', encoding='utf-8')
        self.build = self.dir / 'build'
        self.build.mkdir()
        (self.build / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')
        self.models = self.dir / 'models.json'
        self.models.write_text(json.dumps({
            'model': 'Fake/LFM3-1.7B', 'repo': 'Fake/LFM3-1.7B-GGUF', 'revision': 'rev1',
            'quants': {
                'BF16': {'path': self.ref.as_posix()},
                'Q4_K_M': {'path': self.q4.as_posix()},
                'Q8_0': {'path': self.q8.as_posix()},
            }}), encoding='utf-8')
        self.config = self.dir / 'quantcheck.toml'
        self.config.write_text('max_kld = 0.02\nmax_confident_flip_rate = 0.01\n'
                               'max_outcome_regressions = 1\n', encoding='utf-8')

    def write_wrapper(self, name, extra=''):
        path = self.dir / name
        path.write_text(WRAPPER.format(fake=FAKE) + extra, encoding='utf-8')
        return path

    def common(self, wrapper=None, threads='4'):
        return ['--backend', 'cpu', '--threads', threads, '--llama-repo', str(ROOT),
                '--build-dir', str(self.build), '--bin', sys.executable, '--bin',
                str(wrapper or self.wrapper)]

    def run_args(self, out, extra=(), wrapper=None, threads='4', cache_dir=None):
        return ['run', '--models', str(self.models), '--quants', 'Q8_0,Q4_K_M',
                '--prompts', str(self.prompts), '--workloads', str(self.workload),
                '--out', str(out), '--k', '4', '--steps', '3', '--gen-k', '4',
                '--cache-dir', str(self.cache if cache_dir is None else cache_dir)] + \
            self.common(wrapper, threads) + list(extra)

    def run_cli(self, argv, env=None):
        return tc.run_cli(argv, env=dict({'QC_INVOKE_LOG': str(self.log),
                                          'FAKE_QC_NOISE': '0'}, **(env or {})))

    def log_lines(self):
        if not self.log.exists():
            return []
        return [ln for ln in self.log.read_text(encoding='utf-8').splitlines() if ln.strip()]

    def reset_log(self):
        if self.log.exists():
            self.log.unlink()

    def _calls(self):
        """(model posix path, prompts posix path, line) per logged invocation."""
        out = []
        for line in self.log_lines():
            toks = line.split()
            if '--model' not in toks or '--prompts' not in toks:
                continue
            model = toks[toks.index('--model') + 1].replace('\\', '/')
            prompts = toks[toks.index('--prompts') + 1].replace('\\', '/')
            out.append((model, prompts, line))
        return out

    def ref_work_invocations(self, prompts_part):
        """Reference invocations whose --prompts path contains `prompts_part`."""
        return [ln for model, prompts, ln in self._calls()
                if model == self.ref.as_posix() and prompts_part in prompts]

    def refpack_invocations(self):
        """Reference gen/force calls made by the reference pack builder (not scoring/judging)."""
        return [ln for model, prompts, ln in self._calls()
                if model == self.ref.as_posix() and '/work/' not in prompts
                and prompts.endswith(('prompts.gen.json', 'prompts.force.json'))]

    def ref_outcome_invocations(self):
        return self.ref_work_invocations(f'gen-{self.tag}-BF16/')

    def fidelity(self, out):
        return json.loads((out / 'fidelity.json').read_text(encoding='utf-8'))

    def refpack_cached(self, out):
        return self.fidelity(out)['variants'][0]['referencePack']['cached']


class TestRefpackCache(CacheCase):
    def test_second_run_reuses_refpack_and_reference_generations(self):
        out1 = self.dir / 'run1'
        code, stdout, stderr = self.run_cli(self.run_args(out1))
        self.assertEqual(code, 0, stdout + stderr)
        self.assertEqual(len(self.refpack_invocations()), 2)       # gen + force
        self.assertEqual(len(self.ref_outcome_invocations()), 2)   # chat + raw
        self.assertFalse(self.refpack_cached(out1))
        self.assertNotIn('reused cached', stdout)
        # cache layout: refpack entry, outcomes entry, hash cache
        entries = list((self.cache / 'refpack').glob('*/data.npz'))
        self.assertEqual(len(entries), 1)
        self.assertEqual(len(list((self.cache / 'outcomes').glob('*.json'))), 1)
        self.assertTrue((self.cache / 'hash-cache.json').is_file())
        ref_sha = self.fidelity(out1)['variants'][0]['referencePack']['data']['sha256']

        self.reset_log()
        out2 = self.dir / 'run2'
        code, stdout, stderr = self.run_cli(self.run_args(out2))
        self.assertEqual(code, 0, stdout + stderr)
        self.assertEqual(self.refpack_invocations(), [])
        self.assertEqual(self.ref_outcome_invocations(), [])
        self.assertIn('refpack: reused cached reference (key ', stdout)
        self.assertIn('outcomes: reused cached reference generation (key ', stdout)
        self.assertTrue(self.refpack_cached(out2))
        # quants, scoring and judging still ran
        quant_lines = [ln for model, _, ln in self._calls() if model != self.ref.as_posix()]
        self.assertTrue(quant_lines)
        # the copied pack is self-contained, verified and carries this run's paths
        manifest, _ = refpack.load_refpack(out2 / 'refpack')
        self.assertEqual(manifest['model']['path'], self.ref.as_posix())
        self.assertEqual(manifest['workload']['promptsFile'], self.prompts.as_posix())
        self.assertEqual(manifest['data']['sha256'], ref_sha)
        # the normal stage events arrive at once with done == total
        evs = [json.loads(ln) for ln in (out2 / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
        stages = [e for e in evs if e['type'] == 'stage' and e['stage'] == 'refpack']
        self.assertEqual([e['status'] for e in stages],
                         ['start', 'progress', 'progress', 'progress', 'progress', 'done'])
        self.assertEqual(stages[-1]['done'], stages[-1]['total'])
        self.assertEqual(stages[-1]['total'], 4)
        # the cached reference gives the same outcomes as the fresh one
        o1 = json.loads((out1 / 'outcomes.json').read_text(encoding='utf-8'))
        o2 = json.loads((out2 / 'outcomes.json').read_text(encoding='utf-8'))
        self.assertEqual(o1['presets'], o2['presets'])

    def test_cached_pack_is_byte_identical_to_a_fresh_one(self):
        with mock.patch('time.gmtime', return_value=FIXED_TIME), \
                mock.patch('quantcheck.engine.llama_commit', return_value='f' * 40):
            fresh = self.dir / 'fresh'
            code, stdout, stderr = self.run_cli(self.run_args(fresh, ['--no-cache']))
            self.assertEqual(code, 0, stdout + stderr)
            warm = self.dir / 'warm'                      # miss: builds and stores
            code, stdout, stderr = self.run_cli(self.run_args(warm))
            self.assertEqual(code, 0, stdout + stderr)
            self.reset_log()
            hit = self.dir / 'hit'                        # hit: copies the stored pack
            code, stdout, stderr = self.run_cli(self.run_args(hit))
            self.assertEqual(code, 0, stdout + stderr)
            self.assertEqual(self.refpack_invocations(), [])
            self.assertTrue(self.refpack_cached(hit))
        for name in ('manifest.json', 'data.npz', 'prompts.gen.json', 'gen.jsonl',
                     'prompts.force.json', 'force.jsonl'):
            self.assertEqual((fresh / 'refpack' / name).read_bytes(),
                             (hit / 'refpack' / name).read_bytes(), name)

    def test_corrupted_cache_entries_are_rejected_and_rebuilt(self):
        out1 = self.dir / 'run1'
        code, stdout, stderr = self.run_cli(self.run_args(out1))
        self.assertEqual(code, 0, stdout + stderr)
        entry = next((self.cache / 'refpack').iterdir())
        (entry / 'data.npz').write_bytes(b'garbage')
        ocache = next((self.cache / 'outcomes').glob('*.json'))
        ocache.write_text('not json', encoding='utf-8')
        self.reset_log()
        out2 = self.dir / 'run2'
        code, stdout, stderr = self.run_cli(self.run_args(out2))
        self.assertEqual(code, 0, stdout + stderr)
        self.assertEqual(len(self.refpack_invocations()), 2)
        self.assertEqual(len(self.ref_outcome_invocations()), 2)
        self.assertFalse(self.refpack_cached(out2))
        self.assertNotIn('reused cached', stdout)
        refpack.load_refpack(entry)                        # entry rebuilt and valid again
        self.assertEqual(json.loads(ocache.read_text(encoding='utf-8'))['format'],
                         outcomes.GEN_CACHE_FORMAT)
        self.reset_log()
        out3 = self.dir / 'run3'
        code, stdout, stderr = self.run_cli(self.run_args(out3))
        self.assertEqual(code, 0, stdout + stderr)
        self.assertEqual(self.refpack_invocations(), [])
        self.assertEqual(self.ref_outcome_invocations(), [])
        self.assertTrue(self.refpack_cached(out3))

    def test_key_changes_with_model_prompts_threads_backend_and_binary(self):
        base = dict(model_sha256='a' * 64, model_path='M.gguf', prompts_sha256='b' * 64,
                    engine_id={'kind': 'binary', 'argv': ['x'], 'files': []}, backend='cpu',
                    n_gpu_layers=0, threads=8, reference_logits='force')
        key = refpack.refpack_cache_key(**base)
        self.assertRegex(key, r'^[0-9a-f]{64}$')
        for field, value in (('model_sha256', 'c' * 64), ('model_path', 'N.gguf'),
                             ('prompts_sha256', 'd' * 64), ('backend', 'cuda'),
                             ('n_gpu_layers', 99), ('threads', 4),
                             ('reference_logits', 'gen'),
                             ('engine_id', {'kind': 'binary', 'argv': ['y'], 'files': []})):
            self.assertNotEqual(refpack.refpack_cache_key(**{**base, field: value}), key, field)
        gen = dict(model_sha256='a' * 64, model_path='M.gguf', prompts_sha256='b' * 64, k=8,
                   threads=8, ngl=0, engine_id={'kind': 'binary', 'argv': ['x'], 'files': []})
        gkey = outcomes.generation_cache_key(**gen)
        for field, value in (('model_sha256', 'c' * 64), ('model_path', 'N.gguf'),
                             ('prompts_sha256', 'd' * 64), ('k', 4), ('threads', 4), ('ngl', 99),
                             ('engine_id', {'kind': 'binary', 'argv': ['y'], 'files': []})):
            self.assertNotEqual(outcomes.generation_cache_key(**{**gen, field: value}), gkey, field)
        # engine identity: file hashes for a binary, sources + runtimes for hf_logits
        ident = refpack.engine_identity([sys.executable, str(self.wrapper)])
        self.assertEqual(ident['kind'], 'binary')
        self.assertIn(hashlib.sha256(self.wrapper.read_bytes()).hexdigest(),
                      [f['sha256'] for f in ident['files']])
        hf = refpack.engine_identity([sys.executable, '-m', 'quantcheck.hf_logits'])
        self.assertEqual(hf['kind'], 'hf_logits')
        self.assertIn('hf_logits.py', hf['sources'])
        self.assertIn('torch', hf['runtimes'])

    def test_cache_keys_change_end_to_end(self):
        out1 = self.dir / 'run1'
        code, stdout, stderr = self.run_cli(self.run_args(out1))
        self.assertEqual(code, 0, stdout + stderr)

        def misses(extra=(), wrapper=None, threads='4', out='run-x'):
            self.reset_log()
            target = self.dir / out
            code, stdout, stderr = self.run_cli(self.run_args(target, extra, wrapper, threads))
            self.assertEqual(code, 0, stdout + stderr)
            self.assertNotIn('refpack: reused cached reference', stdout)
            self.assertFalse(self.refpack_cached(target))
            self.assertEqual(len(self.refpack_invocations()), 2)
            return stdout

        misses(threads='2', out='run-threads')                  # CPU numerics depend on threads
        self.prompts.write_text(json.dumps({'prompts': [
            {'id': 'p0', 'prompt': 'hello there'}, {'id': 'p1', 'prompt': 'second prompt'}]}),
            encoding='utf-8')
        misses(out='run-prompts')
        other = self.write_wrapper('wrap_qc_v2.py', '\n# changed binary\n')
        misses(wrapper=other, out='run-binary')
        with open(self.ref, 'ab') as f:                         # model bytes change
            f.write(b'\0' * 64)
        stdout = misses(out='run-model')
        self.assertEqual(len(self.ref_outcome_invocations()), 2)

    def test_no_cache_flag_and_cache_dir_override(self):
        other = self.dir / 'other-cache'
        for name in ('run1', 'run2'):
            out = self.dir / name
            code, stdout, stderr = self.run_cli(
                self.run_args(out, ['--no-cache'], cache_dir=other))
            self.assertEqual(code, 0, stdout + stderr)
            self.assertFalse(self.refpack_cached(out))
            self.assertNotIn('reused cached', stdout)
        self.assertFalse(other.exists())                        # --no-cache writes nothing
        # --cache-dir DIR: entries land there, not in the default location
        out = self.dir / 'run3'
        code, stdout, stderr = self.run_cli(self.run_args(out, cache_dir=other))
        self.assertEqual(code, 0, stdout + stderr)
        self.assertTrue((other / 'refpack').is_dir())
        self.assertTrue((other / 'hash-cache.json').is_file())
        self.assertFalse(self.cache.exists())

    def test_refpack_subcommand_reuses_the_cache(self):
        args = ['refpack', '--model', str(self.ref), '--prompts', str(self.prompts),
                '--out', str(self.dir / 'pack1'), '--k', '4', '--steps', '3',
                '--cache-dir', str(self.cache)] + self.common()
        code, stdout, stderr = self.run_cli(args)
        self.assertEqual(code, 0, stdout + stderr)
        self.assertEqual(len(self.refpack_invocations()), 2)
        self.reset_log()
        args[args.index('--out') + 1] = str(self.dir / 'pack2')
        code, stdout, stderr = self.run_cli(args)
        self.assertEqual(code, 0, stdout + stderr)
        self.assertEqual(self.refpack_invocations(), [])
        self.assertIn('refpack: reused cached reference (key ', stdout)
        refpack.load_refpack(self.dir / 'pack2')
        # --no-cache builds again
        self.reset_log()
        args[args.index('--out') + 1] = str(self.dir / 'pack3')
        args += ['--no-cache']
        code, stdout, stderr = self.run_cli(args)
        self.assertEqual(code, 0, stdout + stderr)
        self.assertEqual(len(self.refpack_invocations()), 2)

    def test_cache_dir_defaults_and_cli_resolution(self):
        self.assertEqual(model_files.default_cache_dir(),
                         model_files.REPO_ROOT / 'cache' / 'reference')
        self.assertTrue(model_files.default_cache_dir().is_absolute())
        parser = cli.build_parser()
        default = parser.parse_args(['refpack', '--model', 'm', '--out', 'o'])
        self.assertEqual(cli._cache_dir(default), model_files.default_cache_dir())
        off = parser.parse_args(['refpack', '--model', 'm', '--out', 'o', '--no-cache'])
        self.assertIsNone(cli._cache_dir(off))
        custom = parser.parse_args(['run', '--cache-dir', str(self.cache)])
        self.assertEqual(cli._cache_dir(custom), self.cache)
        self.assertIsNone(cli._cache_dir(parser.parse_args(['run', '--no-cache'])))


class TestHashCache(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='qc-hash-'))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.cache = self.dir / 'cache'

    def test_hits_without_rehashing_and_invalidates_on_mtime_and_size(self):
        f = self.dir / 'm.gguf'
        f.write_bytes(b'abcdef')
        man1 = model_files.model_manifest(f, cache_dir=self.cache)
        self.assertEqual(man1['sha256'], hashlib.sha256(b'abcdef').hexdigest())
        doc = json.loads((self.cache / 'hash-cache.json').read_text(encoding='utf-8'))
        entry = doc['files'][os.path.abspath(str(f))]
        self.assertEqual(entry['sha256'], man1['sha256'])
        self.assertEqual(entry['size'], 6)
        self.assertEqual(set(entry), {'size', 'mtimeNs', 'fileId', 'sha256'})
        with mock.patch.object(model_files, '_hash_stream', wraps=model_files._hash_stream) as hs:
            man2 = model_files.model_manifest(f, cache_dir=self.cache)
            self.assertEqual(man2, man1)
            hs.assert_not_called()                             # trusted: no re-hash
        # mtime change -> re-hash and refreshed entry
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        with mock.patch.object(model_files, '_hash_stream', wraps=model_files._hash_stream) as hs:
            model_files.model_manifest(f, cache_dir=self.cache)
            self.assertEqual(hs.call_count, 1)
        doc = json.loads((self.cache / 'hash-cache.json').read_text(encoding='utf-8'))
        self.assertEqual(doc['files'][os.path.abspath(str(f))]['mtimeNs'], st.st_mtime_ns + 5_000_000_000)
        # size change -> new hash
        f.write_bytes(b'abcdefghij')
        man3 = model_files.model_manifest(f, cache_dir=self.cache)
        self.assertEqual(man3['sha256'], hashlib.sha256(b'abcdefghij').hexdigest())
        self.assertEqual(man3['bytes'], 10)
        # verify=True always re-hashes even when the cache entry matches
        with mock.patch.object(model_files, '_hash_stream', wraps=model_files._hash_stream) as hs:
            model_files.model_manifest(f, cache_dir=self.cache, verify=True)
            self.assertEqual(hs.call_count, 1)
        # no cache_dir -> plain streaming hash, no cache files
        self.assertEqual(model_files.model_sha256(f), hashlib.sha256(b'abcdefghij').hexdigest())
        # corrupt cache file -> ignored and rebuilt
        (self.cache / 'hash-cache.json').write_text('{not json', encoding='utf-8')
        self.assertEqual(model_files.model_sha256(f, cache_dir=self.cache),
                         hashlib.sha256(b'abcdefghij').hexdigest())
        doc = json.loads((self.cache / 'hash-cache.json').read_text(encoding='utf-8'))
        self.assertEqual(doc['format'], model_files.HASH_CACHE_FORMAT)
        self.assertIn(os.path.abspath(str(f)), doc['files'])

    def test_directory_manifest_rehashes_only_changed_assets(self):
        root = self.dir / 'model'
        root.mkdir()
        (root / 'config.json').write_text('{}', encoding='utf-8')
        (root / 'tokenizer.json').write_text('{"v": 1}', encoding='utf-8')
        (root / 'model.safetensors').write_bytes(b'weights-1')
        man1 = model_files.model_manifest(root, cache_dir=self.cache)
        self.assertEqual(man1['kind'], 'directory')
        with mock.patch.object(model_files, '_hash_stream', wraps=model_files._hash_stream) as hs:
            self.assertEqual(model_files.model_manifest(root, cache_dir=self.cache), man1)
            hs.assert_not_called()
        (root / 'model.safetensors').write_bytes(b'weights-2-longer')
        with mock.patch.object(model_files, '_hash_stream', wraps=model_files._hash_stream) as hs:
            man2 = model_files.model_manifest(root, cache_dir=self.cache)
            self.assertEqual(hs.call_count, 1)                  # only the changed asset
        self.assertNotEqual(man2['sha256'], man1['sha256'])
        self.assertEqual(model_files.model_manifest(root, cache_dir=self.cache, verify=True), man2)


class TestVerifyReceiptIgnoresCache(CacheCase):
    def test_verify_receipt_rehashes_despite_a_matching_cache_entry(self):
        out = self.dir / 'run'
        code, stdout, stderr = self.run_cli(self.run_args(out, ['--config', str(self.config)]))
        self.assertEqual(code, 0, stdout + stderr)
        self.assertTrue((out / 'receipt.json').is_file())
        data = self.ref.read_bytes()
        st = self.ref.stat()
        tampered = data[:-1] + (b'\x01' if data[-1:] != b'\x01' else b'\x02')
        self.ref.write_bytes(tampered)
        os.utime(self.ref, ns=(st.st_atime_ns, st.st_mtime_ns))   # same size, mtime, file id
        # the hash cache would trust the stale digest for this fingerprint...
        self.assertEqual(model_files.model_manifest(self.ref, cache_dir=self.cache)['sha256'],
                         hashlib.sha256(data).hexdigest())
        # ...verify=True does not, and verify-receipt fails closed
        self.assertEqual(
            model_files.model_manifest(self.ref, cache_dir=self.cache, verify=True)['sha256'],
            hashlib.sha256(tampered).hexdigest())
        code, stdout, stderr = self.run_cli(['verify-receipt', '--receipt', str(out / 'receipt.json')])
        self.assertEqual(code, 1, stdout + stderr)
        self.assertIn('sha256 mismatch', stdout)


if __name__ == '__main__':
    unittest.main()

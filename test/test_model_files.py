"""Tests for quantcheck/model_files.py and its integration in refpack, scorer and receipt.

No model and no GPU: test/fake_qc_logits.py stands in for build/bin/qc_logits.
"""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import model_files, receipt, refpack, scorer  # noqa: E402

FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]
PROMPTS = ['hello', 'world']
K = 4
STEPS = 3


def write_model_dir(root, *, sharded=False, extra=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps({'model_type': 'test'}), encoding='utf-8')
    (root / 'tokenizer.json').write_text(json.dumps({'version': '1.0'}), encoding='utf-8')
    if sharded:
        (root / 'model-00001-of-00002.safetensors').write_bytes(b'w1' * 100)
        (root / 'model-00002-of-00002.safetensors').write_bytes(b'w2' * 100)
        (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {
            'a': 'model-00001-of-00002.safetensors',
            'b': 'model-00002-of-00002.safetensors'}}), encoding='utf-8')
    else:
        (root / 'model.safetensors').write_bytes(b'weights' * 100)
    for rel, data in (extra or {}).items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


class ModelFilesUnit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_file_hash_and_size_match_plain_file(self):
        f = self.dir / 'm.gguf'
        f.write_bytes(b'fake weights')
        self.assertEqual(model_files.model_sha256(f), hashlib.sha256(b'fake weights').hexdigest())
        self.assertEqual(model_files.model_size(f), f.stat().st_size)
        man = model_files.model_manifest(f)
        self.assertEqual(man['kind'], 'file')
        self.assertNotIn('assets', man)

    def test_directory_digest_is_deterministic_and_name_sensitive(self):
        a = write_model_dir(self.dir / 'a')
        b = write_model_dir(self.dir / 'b')
        da = model_files.model_sha256(a)
        self.assertEqual(da, model_files.model_sha256(b))
        self.assertRegex(da, r'^[0-9a-f]{64}$')
        # rename an asset: same content, different name -> different digest
        (b / 'model.safetensors').rename(b / 'other.safetensors')
        self.assertNotEqual(da, model_files.model_sha256(b))
        # content change -> different digest
        c = write_model_dir(self.dir / 'c')
        (c / 'model.safetensors').write_bytes(b'other weights' * 100)
        self.assertNotEqual(da, model_files.model_sha256(c))

    def test_directory_includes_shards_tokenizer_config_and_ignores_cache(self):
        root = write_model_dir(self.dir / 'model', sharded=True, extra={
            'README.md': b'docs', 'convert.py': b'code', '.git/config': b'git',
            '.cache/blob.json': b'cache', 'chat_template.jinja': b'{{ messages }}'})
        man = model_files.model_manifest(root)
        self.assertEqual(man['kind'], 'directory')
        paths = [a['path'] for a in man['assets']]
        self.assertEqual(paths, ['chat_template.jinja', 'config.json',
                                 'model-00001-of-00002.safetensors',
                                 'model-00002-of-00002.safetensors',
                                 'model.safetensors.index.json', 'tokenizer.json'])
        self.assertEqual(man['bytes'], sum(a['bytes'] for a in man['assets']))
        self.assertEqual(model_files.model_size(root), man['bytes'])
        self.assertEqual(model_files.model_sha256(root), man['sha256'])

    def test_symlinked_assets_are_followed_and_dir_symlinks_not_recursed(self):
        blobs = self.dir / 'blobs'
        blobs.mkdir()
        blob = blobs / 'weightblob'
        blob.write_bytes(b'weights' * 100)
        outside = self.dir / 'outside'
        outside.mkdir()
        (outside / 'extra.safetensors').write_bytes(b'outside')
        plain = write_model_dir(self.dir / 'plain')
        snap = self.dir / 'snap'
        write_model_dir(snap)
        (snap / 'model.safetensors').unlink()
        try:
            os.symlink(blob, snap / 'model.safetensors')
            os.symlink(outside, snap / 'linked')
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f'symlinks unavailable: {exc}')
        self.assertEqual(model_files.model_sha256(snap), model_files.model_sha256(plain))
        (snap / 'broken.safetensors').symlink_to(blobs / 'missing-blob')
        with self.assertRaises(model_files.ModelFilesError) as ctx:
            model_files.model_sha256(snap)
        self.assertIn('broken symlink', str(ctx.exception))

    def test_rejects_missing_empty_unreadable_and_incomplete(self):
        with self.assertRaises(model_files.ModelFilesError) as ctx:
            model_files.model_sha256(self.dir / 'missing')
        self.assertIn('not found', str(ctx.exception))
        empty = self.dir / 'empty'
        empty.mkdir()
        with self.assertRaises(model_files.ModelFilesError) as ctx:
            model_files.model_sha256(empty)
        self.assertIn('no inference assets', str(ctx.exception))
        only_docs = self.dir / 'docs'
        only_docs.mkdir()
        (only_docs / 'README.md').write_text('x', encoding='utf-8')
        with self.assertRaises(model_files.ModelFilesError):
            model_files.model_sha256(only_docs)
        no_config = write_model_dir(self.dir / 'noconfig')
        (no_config / 'config.json').unlink()
        with self.assertRaises(model_files.ModelFilesError) as ctx:
            model_files.model_sha256(no_config)
        self.assertIn('config.json', str(ctx.exception))
        no_tok = write_model_dir(self.dir / 'notok')
        (no_tok / 'tokenizer.json').unlink()
        with self.assertRaises(model_files.ModelFilesError) as ctx:
            model_files.model_sha256(no_tok)
        self.assertIn('tokenizer', str(ctx.exception))
        no_weights = self.dir / 'noweights'
        no_weights.mkdir()
        (no_weights / 'config.json').write_text('{}', encoding='utf-8')
        (no_weights / 'tokenizer.json').write_text('{}', encoding='utf-8')
        with self.assertRaises(model_files.ModelFilesError) as ctx:
            model_files.model_sha256(no_weights)
        self.assertIn('safetensors', str(ctx.exception))
        missing_shard = write_model_dir(self.dir / 'sharded', sharded=True)
        (missing_shard / 'model-00002-of-00002.safetensors').unlink()
        with self.assertRaises(model_files.ModelFilesError) as ctx:
            model_files.model_sha256(missing_shard)
        self.assertIn('missing shard', str(ctx.exception))
        zero = write_model_dir(self.dir / 'zero')
        (zero / 'model.safetensors').write_bytes(b'')
        with self.assertRaises(model_files.ModelFilesError) as ctx:
            model_files.model_sha256(zero)
        self.assertIn('empty model asset', str(ctx.exception))
        f = self.dir / 'unreadable.gguf'
        f.write_bytes(b'x')
        with mock.patch('builtins.open', side_effect=PermissionError('denied')):
            with self.assertRaises(model_files.ModelFilesError) as ctx:
                model_files.model_sha256(f)
        self.assertIn('cannot read', str(ctx.exception))


class ModelFilesIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.build = self.dir / 'build'
        self.build.mkdir()
        (self.build / 'CMakeCache.txt').write_text(
            'GGML_CUDA:BOOL=ON\nCMAKE_CUDA_ARCHITECTURES:STRING=86\nCMAKE_BUILD_TYPE:STRING=Release\n',
            encoding='utf-8')
        self.gpu = {'name': 'Fake GPU', 'driver': '1.0'}
        self.prompts = self.dir / 'prompts.json'
        self.prompts.write_text(json.dumps({'prompts': PROMPTS}), encoding='utf-8')

    def tearDown(self):
        self.tmp.cleanup()

    def _dirs(self, tag):
        ref = write_model_dir(self.dir / f'{tag}-LFM3-BF16-dir', sharded=True)
        quant = write_model_dir(self.dir / f'{tag}-LFM3-Q4-dir',
                                extra={'chat_template.jinja': b'{{ messages }}'})
        return ref, quant

    def _run(self, tag):
        ref, quant = self._dirs(tag)
        pack = self.dir / f'{tag}-pack'
        common = dict(binary=FAKE_BIN, threads=8, ngl=0, llama_repo=str(ROOT),
                      build_dir=self.build, gpu=self.gpu)
        manifest = refpack.build_refpack(ref, self.prompts, pack, k=K, steps=STEPS, **common)
        result = scorer.score(pack, quant, workdir=self.dir / f'{tag}-work', **common)
        return ref, quant, pack, manifest, result

    def test_refpack_and_scorer_record_directory_manifest(self):
        ref, quant, pack, manifest, result = self._run('ok')
        self.assertEqual(manifest['model']['kind'], 'directory')
        self.assertEqual(manifest['model']['sha256'], model_files.model_sha256(ref))
        self.assertEqual(manifest['model']['bytes'], model_files.model_size(ref))
        self.assertEqual(len(manifest['model']['assets']), 5)
        self.assertEqual(result['quant']['kind'], 'directory')
        self.assertEqual(result['quant']['sha256'], model_files.model_sha256(quant))
        self.assertEqual(result['quant']['bytes'], model_files.model_size(quant))
        self.assertEqual(len(result['quant']['assets']), 4)
        loaded, _ = refpack.load_refpack(pack)
        self.assertEqual(loaded['model']['sha256'], manifest['model']['sha256'])

    def _receipt_doc(self, ref, quant, pack, manifest, result):
        # Non-GGUF provenance: no llama.cpp commit, runtime build flag.
        eng = {'llamaCommit': None, 'buildFlags': {'runtime': 'transformers'},
               'backend': 'CPU', 'n_gpu_layers': 0, 'threads': 8, 'threadsBatch': 8,
               'device': '-', 'gpu': None, 'driver': None}
        fid = {
            'format': 'quantcheck-fidelity/1', 'model': 'Fake/Model', 'repo': 'Fake/Repo',
            'revision': 'rev1', 'llamaCommit': None,
            'variants': [{'chat': False, 'referencePack': {
                'dir': str(pack), 'model': manifest['model'], 'workload': manifest['workload'],
                'engine': eng, 'data': manifest['data']},
                'quants': {'Q4': {'quant': result['quant'], 'engine': result['engine'],
                                  'metrics': result['metrics']}}}],
        }
        out = {'format': 'quantcheck-outcomes/1', 'model': 'Fake/Model', 'engine': eng,
               'weights': {'Q4': result['quant']}, 'presets': []}
        doc = receipt.build_receipt(fid, out, binary=[sys.executable], commands=[],
                                    root=self.dir, nvcc='no-such-nvcc')
        return doc

    def test_receipt_verifies_directory_models_and_detects_asset_changes(self):
        ref, quant, pack, manifest, result = self._run('rcpt')
        doc = self._receipt_doc(ref, quant, pack, manifest, result)
        self.assertEqual(doc['engine']['llamaCommit'], None)
        self.assertEqual(doc['engine']['runtime'], 'transformers')
        self.assertEqual(doc['engine']['buildFlags'], {'runtime': 'transformers'})
        models = {m['name']: m for m in doc['models']}
        self.assertEqual(models['BF16']['kind'], 'directory')
        self.assertEqual(len(models['BF16']['assets']), 5)
        self.assertEqual(models['Q4']['kind'], 'directory')
        rpath = self.dir / 'receipt.json'
        rpath.write_text(json.dumps(doc), encoding='utf-8')
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertTrue(res['ok'], res['failures'])

        # changed asset
        weights = quant / 'model.safetensors'
        original = weights.read_bytes()
        weights.write_bytes(original + b'!')
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertFalse(res['ok'])
        self.assertEqual([(f['reason'], f.get('asset')) for f in res['failures']],
                         [('sha256 mismatch', 'model.safetensors')])
        weights.write_bytes(original)

        # added asset
        added = quant / 'extra.json'
        added.write_text('{}', encoding='utf-8')
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertEqual([(f['reason'], f.get('asset')) for f in res['failures']],
                         [('added', 'extra.json')])
        added.unlink()

        # missing asset (tokenizer file removed -> model itself incomplete)
        tok = ref / 'tokenizer.json'
        tok_bytes = tok.read_bytes()
        tok.unlink()
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertFalse(res['ok'])
        self.assertEqual(res['failures'][0]['what'], 'model BF16')
        self.assertIn('invalid model', res['failures'][0]['reason'])
        tok.write_bytes(tok_bytes)

        # missing optional asset (model stays complete)
        jinja = quant / 'chat_template.jinja'
        jinja_bytes = jinja.read_bytes()
        jinja.unlink()
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertEqual([(f['reason'], f.get('asset')) for f in res['failures']],
                         [('missing', 'chat_template.jinja')])
        jinja.write_bytes(jinja_bytes)

        # renamed asset (same content, new name; model stays complete)
        jinja.rename(quant / 'template.jinja')
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertEqual(sorted((f['reason'], f.get('asset'), f.get('renamedTo'))
                                for f in res['failures']),
                         [('renamed', 'chat_template.jinja', 'template.jinja')])
        (quant / 'template.jinja').rename(jinja)

        # missing model directory
        quant.rename(self.dir / 'moved-quant')
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertIn(('missing', 'model Q4'),
                      [(f['reason'], f['what']) for f in res['failures']])


if __name__ == '__main__':
    unittest.main()

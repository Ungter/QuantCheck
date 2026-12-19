"""Unit tests for tools/gguf_download.py: downloads, derivation and manifests.

No network, no llama-quantize: hf_hub_download is replaced by a fake writing
small GGUF files, llama-quantize by test/fake_llama_quantize.py.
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
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'test'))

import gguf_download as dl  # noqa: E402

FAKE_QUANTIZE = ROOT / 'test' / 'fake_llama_quantize.py'


def fake_hub(files):
    """hf_hub_download stand-in: writes each file once, returns its snapshot path."""
    written = set()

    def hub(repo, filename, revision, cache_dir):
        if filename not in written:
            path = Path(cache_dir) / 'snapshots' / revision / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files[filename])
            written.add(filename)
        return Path(cache_dir) / 'snapshots' / revision / filename

    return hub


class DownloadTest(unittest.TestCase):
    def test_download_quants_returns_snapshot_paths(self):
        files = {dl.quant_file(q): f'GGUF-{q}'.encode() for q in dl.DOWNLOAD_QUANTS}
        with tempfile.TemporaryDirectory() as tmp:
            paths = dl.download_quants(Path(tmp) / 'cache', hub=fake_hub(files))
            self.assertEqual(sorted(paths), sorted(dl.DOWNLOAD_QUANTS))
            for q, p in paths.items():
                self.assertTrue(p.is_file(), p)

    def test_download_failure_fails_closed(self):
        def broken(repo, filename, revision, cache_dir):
            raise OSError('network down')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                dl.download_quants(Path(tmp) / 'cache', hub=broken)
            self.assertIn('download failed', str(ctx.exception))
            self.assertIn('network down', str(ctx.exception))

    def test_sha256_file_streams_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'x.bin'
            p.write_bytes(b'abc' * 1000)
            self.assertEqual(dl.sha256_file(p), hashlib.sha256(b'abc' * 1000).hexdigest())

    def test_rel_path_inside_and_outside_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inside = root / 'cache' / 'a.gguf'
            inside.parent.mkdir(parents=True)
            inside.write_bytes(b'x')
            self.assertEqual(dl.rel_path(inside, root), 'cache/a.gguf')
            outside = root.parent / 'outside.gguf'
            self.assertEqual(dl.rel_path(outside, root), Path(os.path.abspath(outside)).as_posix())

    def test_rel_path_keeps_snapshot_path_not_blob_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blob = root / 'cache' / 'blobs' / 'abc'
            snap = root / 'cache' / 'snapshots' / 'rev' / 'm.gguf'
            blob.parent.mkdir(parents=True)
            snap.parent.mkdir(parents=True)
            blob.write_bytes(b'GGUF')
            try:
                os.symlink(blob, snap)
            except (OSError, NotImplementedError):
                self.skipTest('symlinks not available')
            self.assertEqual(dl.rel_path(snap, root), 'cache/snapshots/rev/m.gguf')


class DeriveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.base = self.dir / 'base.gguf'
        self.base.write_bytes(b'GGUF-BF16')

    def tearDown(self):
        self.tmp.cleanup()

    def test_derives_missing_quant(self):
        out = dl.derive_quants({'BF16': self.base}, self.dir, FAKE_QUANTIZE)
        self.assertEqual(list(out), ['Q3_K_M'])
        self.assertTrue(out['Q3_K_M'].is_file())
        self.assertIn(b'Q3_K_M', out['Q3_K_M'].read_bytes())

    def test_reuses_existing_output_without_running_quantize(self):
        target = self.dir / dl.quant_file('Q3_K_M')
        target.write_bytes(b'GGUF-kept')
        out = dl.derive_quants({'BF16': self.base}, self.dir, self.dir / 'no-such.exe')
        self.assertEqual(out['Q3_K_M'].read_bytes(), b'GGUF-kept')

    def test_quantize_failure_fails_closed(self):
        with mock.patch.dict(os.environ, {'FAKE_QUANTIZE_FAULT': 'fail'}):
            with self.assertRaises(SystemExit) as ctx:
                dl.derive_quants({'BF16': self.base}, self.dir, FAKE_QUANTIZE)
        self.assertIn('llama-quantize failed for Q3_K_M', str(ctx.exception))
        self.assertIn('injected failure', str(ctx.exception))

    def test_missing_quantize_bin_fails_closed(self):
        with self.assertRaises(SystemExit) as ctx:
            dl.derive_quants({'BF16': self.base}, self.dir, self.dir / 'no-such.exe')
        self.assertIn('--quantize-bin', str(ctx.exception))
        self.assertIn('not found', str(ctx.exception))


class ManifestTest(unittest.TestCase):
    def test_manifest_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / 'cache'
            files = {dl.quant_file(q): f'GGUF-{q}'.encode() for q in dl.ALL_QUANTS}
            paths = dl.download_quants(cache, hub=fake_hub(files))
            paths.update(dl.derive_quants(paths, cache, FAKE_QUANTIZE))
            manifest = dl.build_manifest(paths, llama_commit='abc123',
                                         build_flags={'GGML_CUDA': 'ON'}, root=root)
            self.assertEqual(manifest['repo'], dl.REPO)
            self.assertEqual(manifest['revision'], dl.REVISION)
            self.assertEqual(manifest['llamaCommit'], 'abc123')
            self.assertEqual(manifest['buildFlags'], {'GGML_CUDA': 'ON'})
            self.assertEqual(manifest['provenanceNa'], ['backend', 'threads', 'gpu', 'driver'])
            self.assertEqual(sorted(manifest['quants']), sorted(dl.ALL_QUANTS))
            bf16 = manifest['quants']['BF16']
            self.assertNotIn('derivation', bf16)
            self.assertEqual(bf16['sha256'], hashlib.sha256(files[dl.quant_file('BF16')]).hexdigest())
            self.assertEqual(bf16['bytes'], len(files[dl.quant_file('BF16')]))
            self.assertEqual(bf16['revision'], dl.REVISION)
            self.assertTrue(bf16['path'].startswith('cache/'))
            q3 = manifest['quants']['Q3_K_M']
            self.assertIn('derived from LFM3-1.7B-BF16.gguf with llama-quantize', q3['source'])
            self.assertIn('abc123', q3['source'])
            self.assertEqual(q3['sha256'], dl.sha256_file(paths['Q3_K_M']))
            self.assertEqual(q3['derivation']['tool'], 'llama-quantize')
            self.assertEqual(q3['derivation']['llamaCommit'], 'abc123')
            self.assertEqual(q3['derivation']['buildFlags'], {'GGML_CUDA': 'ON'})

    def test_read_build_flags_missing_cache_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(dl.read_build_flags(tmp), {})
            (Path(tmp) / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\nCMAKE_GENERATOR:INTERNAL=Visual Studio 17 2022\n',
                                                      encoding='utf-8')
            self.assertEqual(dl.read_build_flags(tmp),
                             {'CMAKE_GENERATOR': 'Visual Studio 17 2022', 'GGML_CUDA': 'ON'})

    def test_main_writes_manifest_and_models_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / 'cache'
            files = {dl.quant_file(q): f'GGUF-{q}'.encode() for q in dl.DOWNLOAD_QUANTS}
            models_out = root / 'docs' / 'models.json'
            real_download = dl.download_quants
            with mock.patch.object(dl, 'llama_commit_from_checkout', return_value='deadbee'), \
                 mock.patch.object(dl, 'download_quants',
                                   lambda cache_dir: real_download(cache_dir, hub=fake_hub(files))):
                rc = dl.main(['--cache', str(cache), '--quantize-bin', str(FAKE_QUANTIZE),
                              '--models-out', str(models_out)])
            self.assertEqual(rc, 0)
            manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
            copy = json.loads(models_out.read_text(encoding='utf-8'))
            self.assertEqual(manifest, copy)
            self.assertEqual(manifest['llamaCommit'], 'deadbee')
            self.assertEqual(sorted(manifest['quants']), sorted(dl.ALL_QUANTS))


if __name__ == '__main__':
    unittest.main()

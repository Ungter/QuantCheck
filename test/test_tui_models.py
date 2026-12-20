"""Tests for the TUI models pane: manifest parsing, run-argument building, the
fail-closed validations, the explicit bundled download (selection scope, BF16
base, derived-quant constraints) and the Textual widget itself.

Fully offline: download_quants and derive_quants are replaced by fakes (the
download button is exercised with download_bundled mocked), and everything else
reads tiny files from a temporary root. Widget tests are skipped when Textual
is not installed; they host the pane in a TabPane of a throwaway app whose
screen records run_job calls and runs work synchronously.

    python -m unittest discover -s test -p "test_*.py"
"""
import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck.tui import textual_available

if not textual_available():
    raise unittest.SkipTest('textual not installed')

from quantcheck.tui import models as m  # noqa: E402



def write_manifest(path, *, q8_present=False, q4_present=False):
    """Small manifest in the tools/gguf_download.py schema; some files on disk."""
    root = Path(path).parent
    bf16 = root / 'bf16.gguf'
    bf16.write_bytes(b'B' * 4096)
    if q8_present:
        (root / 'q8.gguf').write_bytes(b'Q' * 2048)
    if q4_present:
        (root / 'q4.gguf').write_bytes(b'4' * 1024)
    quants = {
        'BF16': {'path': str(bf16), 'bytes': 4096},
        'Q8_0': {'path': 'q8.gguf', 'bytes': 2048},
        'Q4_K_M': {'path': str(root / 'q4.gguf'), 'bytes': 1024},
        'Q3_K_M': {'path': 'cache/LFM3-1.7B-Q3_K_M.gguf', 'bytes': 512,
                   'derivation': {'tool': 'llama-quantize'}},
    }
    doc = {'model': 'Test/Model', 'repo': 'Test/Model-GGUF', 'revision': 'a' * 40,
           'llamaCommit': 'b' * 40, 'quants': quants}
    Path(path).write_text(json.dumps(doc), encoding='utf-8')
    return doc


class TestFmtBytes(unittest.TestCase):
    def test_units(self):
        self.assertEqual(m.fmt_bytes(0), '0 B')
        self.assertEqual(m.fmt_bytes(512), '512 B')
        self.assertEqual(m.fmt_bytes(914905056), '872.52 MiB')
        self.assertEqual(m.fmt_bytes(3466626336), '3.23 GiB')

    def test_largest_unit(self):
        self.assertEqual(m.fmt_bytes(3 * 1024 ** 4), '3.00 TiB')

    def test_wrong_byte_types_become_unknown(self):
        for bad in (None, '?', 'oops', -5, float('nan'), float('inf'), [1024]):
            self.assertEqual(m.fmt_bytes(bad), '?')
        self.assertEqual(m.fmt_bytes('1024'), '1.00 KiB')      # lenient with numeric strings


class TestSafeLabel(unittest.TestCase):
    def test_accepts_normal_names(self):
        for name in ('Q4_K_M', 'QAD-Q4_0', 'q8.0'):
            self.assertEqual(m.safe_label(name), name)

    def test_rejects_traversal_whitespace_operators_and_bf16(self):
        for bad in ('', '   ', None, 'Q 4', 'a/b', 'a\\b', '..', 'x=y', '-q', 'a\x00b',
                    'BF16', 'bf16'):
            with self.assertRaises(ValueError):
                m.safe_label(bad)

    def test_message_names_the_problem(self):
        with self.assertRaises(ValueError) as cm:
            m.safe_label('../etc/passwd')
        self.assertIn('must not be a path', str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            m.safe_label('q8 0')
        self.assertIn('unsafe', str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            m.safe_label('BF16')
        self.assertIn('reserved', str(cm.exception))


class TestBuildArguments(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ref = self.dir / 'ref.gguf'
        self.q = self.dir / 'q.gguf'
        self.ref.write_bytes(b'r')
        self.q.write_bytes(b'q')

    def test_tokens_match_the_run_cli(self):
        argv = m.build_arguments(str(self.ref), [('Q8_0', str(self.q))])
        self.assertEqual(argv, ['--reference', self.ref.as_posix(),
                                '--quant', f'Q8_0={self.q.as_posix()}'])

    def test_repeats_quant_per_entry(self):
        argv = m.build_arguments(str(self.ref), [('Q8_0', str(self.q)), ('Q4_K_M', str(self.ref))])
        self.assertEqual(argv[2::2], ['--quant', '--quant'])
        self.assertIn('Q4_K_M=' + self.ref.as_posix(), argv)

    def test_empty_selection_and_missing_files(self):
        with self.assertRaises(ValueError) as cm:
            m.build_arguments(str(self.ref), [])
        self.assertIn('at least one quant', str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            m.build_arguments(str(self.dir / 'nope.gguf'), [('Q8_0', str(self.q))])
        self.assertIn('reference GGUF or checkpoint not found', str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            m.build_arguments(str(self.ref), [('Q8_0', str(self.dir / 'nope.gguf'))])
        self.assertIn("quant 'Q8_0' not found", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            m.build_arguments('  ', [('Q8_0', str(self.q))])
        self.assertIn('enter a path', str(cm.exception))

    def test_labels_are_validated_and_deduplicated(self):
        with self.assertRaises(ValueError):
            m.build_arguments(str(self.ref), [('Q 8', str(self.q))])
        with self.assertRaises(ValueError):
            m.build_arguments(str(self.ref), [('a/b', str(self.q))])
        with self.assertRaises(ValueError):
            m.build_arguments(str(self.ref), [('BF16', str(self.ref))])
        with self.assertRaises(ValueError) as cm:
            m.build_arguments(str(self.ref), [('Q8_0', str(self.q)), ('q8_0', str(self.q))])
        self.assertIn('duplicate', str(cm.exception))


class TestLoadManifest(unittest.TestCase):
    def test_valid_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'models.json'
            doc = write_manifest(path)
            self.assertEqual(m.load_manifest(path), doc)

    def test_bad_manifests_fail_with_useful_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with self.assertRaises(ValueError) as cm:
                m.load_manifest(d / 'missing.json')
            self.assertIn('not found', str(cm.exception))
            bad = d / 'bad.json'
            bad.write_text('{oops', encoding='utf-8')
            with self.assertRaises(ValueError) as cm:
                m.load_manifest(bad)
            self.assertIn('cannot read', str(cm.exception))
            noquants = d / 'noq.json'
            noquants.write_text('{"repo": "x"}', encoding='utf-8')
            with self.assertRaises(ValueError) as cm:
                m.load_manifest(noquants)
            self.assertIn('quants', str(cm.exception))
            entryless = d / 'entryless.json'
            entryless.write_text('{"quants": {"Q8_0": {"bytes": 1}}}', encoding='utf-8')
            with self.assertRaises(ValueError) as cm:
                m.load_manifest(entryless)
            self.assertIn("has no 'path'", str(cm.exception))


class TestManifestEntries(unittest.TestCase):
    def test_paths_bytes_and_derived_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            doc = write_manifest(d / 'models.json', q8_present=True)
            entries = m.manifest_entries(doc, d)
            self.assertTrue(entries['BF16']['present'])
            self.assertTrue(entries['Q8_0']['present'])
            self.assertFalse(entries['Q4_K_M']['present'])
            self.assertEqual((entries['Q8_0']['bytes'], entries['Q4_K_M']['bytes']), (2048, 1024))
            self.assertIsNone(entries['Q8_0']['derived_from'])
            self.assertEqual(entries['Q3_K_M']['derived_from'], 'BF16')

    def test_relative_paths_resolve_against_the_manifest_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'rel.gguf').write_bytes(b'x')
            doc = {'quants': {'Q8_0': {'path': 'rel.gguf', 'bytes': 1}}}
            entries = m.manifest_entries(doc, d, bases=(d / 'sub', d))
            self.assertTrue(entries['Q8_0']['present'])
            self.assertEqual(entries['Q8_0']['path'], d / 'rel.gguf')
            missing = m.manifest_entries({'quants': {'Q8_0': {'path': 'nope.gguf'}}}, d)
            self.assertFalse(missing['Q8_0']['present'])
            self.assertEqual(missing['Q8_0']['path'], d / 'nope.gguf')

    def test_absolute_paths_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'a.gguf'
            f.write_bytes(b'x')
            entries = m.manifest_entries({'quants': {'Q8_0': {'path': str(f)}}}, 'Z:/nowhere')
            self.assertTrue(entries['Q8_0']['present'])


class TestQuantPrompt(unittest.TestCase):
    def test_present_derived_and_missing(self):
        self.assertEqual(m.quant_prompt('Q8_0', {'bytes': 2048, 'present': True, 'derived_from': None}),
                         'Q8_0 — 2.00 KiB')
        self.assertEqual(m.quant_prompt('Q3_K_M', {'bytes': 512, 'present': False, 'derived_from': 'BF16'}),
                         'Q3_K_M — 512 B, derived from BF16, missing')
        self.assertEqual(m.quant_prompt('Q4', {'bytes': None, 'present': True, 'derived_from': None}),
                         'Q4 — ?')


class FakeHub:
    """Stands in for hf_hub_download: writes the file into cache_dir and records the call."""

    def __init__(self):
        self.calls = []

    def __call__(self, repo, filename, revision, cache_dir):
        self.calls.append((repo, filename, revision, cache_dir))
        out = Path(cache_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b'D' * 100)
        return out


class TestDownloadBundled(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.manifest = write_manifest(self.dir / 'models.json')
        self.qbin = self.dir / 'qbin.exe'
        self.qbin.write_bytes(b'x')                      # derive_quants checks for the binary

    def fake_quantize(self):
        def run(cmd):
            Path(cmd[-2]).write_bytes(b'd' * 300)
            return mock.Mock(returncode=0)
        return run

    def test_downloads_only_selected_missing_plus_bf16_and_derives(self):
        hub = FakeHub()
        logs = []
        result = m.download_bundled(self.manifest, ['Q8_0', 'Q3_K_M'], self.dir, log=logs.append,
                                    hub=hub, quantize_bin_path=self.qbin, quantize=self.fake_quantize())
        fetched = [c[1] for c in hub.calls]
        self.assertEqual(fetched, ['LFM3-1.7B-Q8_0.gguf'])            # only the selected missing quant
        self.assertNotIn('LFM3-1.7B-Q4_K_M.gguf', fetched)            # unselected stays untouched
        self.assertNotIn('LFM3-1.7B-Q3_K_M.gguf', fetched)            # derived locally, never downloaded
        self.assertTrue((self.dir / 'cache' / 'gguf' / 'LFM3-1.7B-Q3_K_M.gguf').is_file())
        self.assertIn('downloaded Q8_0', result)
        self.assertIn('derived Q3_K_M', result)
        self.assertTrue(any('derived from BF16' in line for line in logs))

    def test_present_selected_weights_are_not_downloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            doc = write_manifest(d / 'models.json', q4_present=True)
            hub = FakeHub()
            result = m.download_bundled(doc, ['Q4_K_M'], d, hub=hub,
                                        quantize_bin_path=d / 'absent.exe')
            self.assertIn('nothing to download', result)
            self.assertEqual(hub.calls, [])

    def test_bf16_alone_is_fetched_when_the_reference_is_missing(self):
        (self.dir / 'bf16.gguf').unlink()
        hub = FakeHub()
        result = m.download_bundled(self.manifest, [], self.dir, hub=hub,
                                    quantize_bin_path=self.qbin, quantize=self.fake_quantize())
        self.assertEqual([c[1] for c in hub.calls], ['LFM3-1.7B-BF16.gguf'])
        self.assertIn('downloaded BF16', result)

    def test_missing_quantize_binary_is_surfaced_not_raised(self):
        hub = FakeHub()
        logs = []
        result = m.download_bundled(self.manifest, ['Q3_K_M'], self.dir, log=logs.append, hub=hub,
                                    quantize_bin_path=self.dir / 'absent.exe')
        self.assertIn('skipped', result)
        self.assertTrue(any('skipped' in line for line in logs))
        self.assertFalse((self.dir / 'cache' / 'gguf' / 'LFM3-1.7B-Q3_K_M.gguf').exists())

    def test_download_failure_raises_a_normal_exception(self):
        def bad_hub(*_a, **_kw):
            raise Exception('boom')

        with self.assertRaises(RuntimeError) as cm:
            m.download_bundled(self.manifest, ['Q8_0'], self.dir, hub=bad_hub)
        self.assertIn('download failed', str(cm.exception))
        self.assertIn('boom', str(cm.exception))

    def test_unknown_selection_fails_closed(self):
        with self.assertRaises(ValueError) as cm:
            m.download_bundled(self.manifest, ['Q9_9'], self.dir)
        self.assertIn('unknown quant', str(cm.exception))


class TestModelsPaneWidget(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    @contextlib.asynccontextmanager
    async def pane_app(self, pane, size=(74, 14)):
        from textual.app import App
        from textual.screen import Screen
        from textual.widgets import TabPane, TabbedContent

        class ModelsScreen(Screen):
            def __init__(self, pane):
                super().__init__()
                self.pane = pane
                self.jobs = []
                self.job_logs = []
                self.job_errors = []

            def compose(self):
                with TabbedContent():
                    yield TabPane('Models', self.pane)

            def run_job(self, title, work, done):
                self.jobs.append(title)
                logs = []
                try:
                    result = work(logs.append)
                except Exception as exc:
                    self.job_errors.append(str(exc))
                else:
                    self.job_logs.extend(logs)
                    done(result)

        class Host(App):
            def __init__(self):
                super().__init__()
                self.pane = pane

            def on_mount(self):
                self.push_screen(ModelsScreen(pane))

        app = Host()
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            yield pilot, app

    async def test_bundled_defaults_at_small_and_large_sizes(self):
        pane = m.ModelsPane()
        async with self.pane_app(pane, size=(74, 14)) as (pilot, app):
            quants = pane.query_one('#models-quants')
            self.assertEqual(quants.option_count, 6)                 # every manifest quant except BF16
            self.assertEqual(set(quants.selected), {'Q4_K_M'})       # the single reasonable default
            self.assertEqual(pane._entries['Q3_K_M']['derived_from'], 'BF16')
            self.assertFalse(pane.query_one('#models-download').disabled)
            self.assertTrue(pane.query_one('#models-manifest-box').has_class('models-off'))
            self.assertTrue(str(pane.query_one('#models-ref-line').content)
                            .startswith('BF16 (reference) — '))
            details = str(pane.query_one('#models-details-body').content)
            self.assertIn('llama-quantize', details)
            self.assertIn('Q3_K_M = BF16 + llama-quantize', details)
            self.assertIn('nothing is downloaded automatically', details)
            summary = pane.summary()
            self.assertIn('LFM3-1.7B', summary)
            self.assertIn('Q4_K_M', summary)
        async with self.pane_app(m.ModelsPane(), size=(160, 40)) as (pilot, app):
            pass                                                     # larger sizes compose too

    async def test_local_mode_form_adds_validated_quants(self):
        ref = self.dir / 'ref.gguf'
        quant = self.dir / 'q8.gguf'
        ref.write_bytes(b'r')
        quant.write_bytes(b'q' * 3000)
        pane = m.ModelsPane(root=self.dir)
        async with self.pane_app(pane) as (pilot, app):
            pane.set_source('local')
            await pilot.pause()
            self.assertFalse(pane.query_one('#models-local-box').has_class('models-off'))
            self.assertTrue(pane.query_one('#models-download').disabled)
            pane.query_one('#models-ref').value = str(ref)
            pane.query_one('#models-quant-name').value = 'Q8_0'
            pane.query_one('#models-quant-path').value = str(quant)
            await pilot.click('#models-add')
            await pilot.pause()
            self.assertEqual(set(pane.query_one('#models-quants').selected), {'Q8_0'})
            self.assertEqual(pane._local['Q8_0'][1], 3000)
            argv = pane.arguments()
            self.assertEqual(argv[:2], ['--reference', ref.as_posix()])
            self.assertEqual(argv[2:], ['--quant', f'Q8_0={quant.as_posix()}'])
            self.assertIn('local files', pane.summary())
            self.assertIn('1 quant: Q8_0', pane.summary())
            self.assertIn('present', str(pane.query_one('#models-ref-line').content))

    async def test_local_mode_validation_errors_are_surfaced(self):
        pane = m.ModelsPane(root=self.dir)
        async with self.pane_app(pane, size=(120, 40)) as (pilot, app):
            pane.set_source('local')
            await pilot.pause()
            note = pane.query_one('#models-note')
            pane.query_one('#models-quant-name').value = 'Q 8'
            pane.query_one('#models-quant-path').value = str(self.dir / 'nope.gguf')
            await pilot.click('#models-add')
            self.assertIn('unsafe', str(note.content))
            self.assertEqual(pane.query_one('#models-quants').option_count, 0)
            pane.query_one('#models-quant-name').value = 'Q8_0'
            await pilot.pause(0.3)                                    # let the Add button's -active
            await pilot.click('#models-add')                          # click animation expire
            self.assertIn('not found', str(note.content))
            good = self.dir / 'a.gguf'
            good.write_bytes(b'a')
            pane.query_one('#models-quant-path').value = str(good)
            await pilot.pause(0.3)
            await pilot.click('#models-add')                          # Q8_0 lands and is selected
            pane.query_one('#models-quant-name').value = 'Q8_0'       # same label again
            await pilot.pause(0.3)
            await pilot.click('#models-add')
            self.assertIn('duplicate', str(note.content))
            self.assertEqual(pane.query_one('#models-quants').option_count, 1)

    async def test_manifest_mode_loads_custom_json_and_reports_missing(self):
        write_manifest(self.dir / 'models.json', q8_present=True)     # Q8_0 on disk, Q4_K_M not
        pane = m.ModelsPane(root=self.dir)
        async with self.pane_app(pane, size=(120, 40)) as (pilot, app):
            pane.set_source('manifest')
            await pilot.pause()
            self.assertFalse(pane.query_one('#models-manifest-box').has_class('models-off'))
            self.assertTrue(pane.query_one('#models-download').disabled)
            pane.query_one('#models-manifest-path').value = str(self.dir / 'models.json')
            await pilot.click('#models-load')
            await pilot.pause()
            quants = pane.query_one('#models-quants')
            self.assertEqual(quants.option_count, 3)                  # BF16 is the reference, not a quant
            self.assertIn('Test/Model', pane.summary())
            self.assertIn('4.00 KiB · present', str(pane.query_one('#models-ref-line').content))
            with self.assertRaises(ValueError) as cm:                 # default Q4_K_M is missing on disk
                pane.arguments()
            self.assertIn("quant 'Q4_K_M' file is missing", str(cm.exception))
            self.assertIn('fix its path in the manifest', str(cm.exception))
            quants.deselect('Q4_K_M')
            quants.select('Q8_0')
            await pilot.pause()
            argv = pane.arguments()
            self.assertEqual(argv[2:], ['--quant', f"Q8_0={(self.dir / 'q8.gguf').as_posix()}"])

    async def test_bundled_mode_never_keeps_a_custom_manifest(self):
        write_manifest(self.dir / 'models.json')
        pane = m.ModelsPane()
        async with self.pane_app(pane, size=(120, 40)) as (pilot, app):
            pane.set_source('manifest')
            await pilot.pause()
            pane.query_one('#models-manifest-path').value = str(self.dir / 'models.json')
            await pilot.click('#models-load')
            await pilot.pause()
            self.assertEqual(pane._manifest['repo'], 'Test/Model-GGUF')
            pane.set_source('bundled')
            await pilot.pause()
            self.assertEqual(pane._manifest['repo'], 'LiquidAI/LFM3-1.7B-GGUF')
            self.assertEqual(pane.query_one('#models-quants').option_count, 6)

    async def test_bundled_mode_fails_closed_without_the_bundled_file(self):
        write_manifest(self.dir / 'models.json')
        pane = m.ModelsPane(root=self.dir)                            # tmp root has no docs manifest
        async with self.pane_app(pane, size=(120, 40)) as (pilot, app):
            pane.set_source('manifest')
            await pilot.pause()
            pane.query_one('#models-manifest-path').value = str(self.dir / 'models.json')
            await pilot.click('#models-load')
            await pilot.pause()
            pane.set_source('bundled')
            await pilot.pause()
            self.assertIsNone(pane._manifest)
            self.assertEqual(pane.query_one('#models-quants').option_count, 0)
            self.assertIn('error: model manifest not found',
                          str(pane.query_one('#models-note').content))
            with self.assertRaises(ValueError) as cm:
                pane.arguments()
            self.assertIn('bundled manifest missing', str(cm.exception))
            self.assertEqual(pane.summary(), 'no model selected yet')

    async def test_download_uses_run_job_and_only_bundled_mode(self):
        write_manifest(self.dir / 'models.json')
        pane = m.ModelsPane(root=self.dir)
        async with self.pane_app(pane, size=(120, 40)) as (pilot, app):
            screen = app.screen
            pane.set_source('manifest')
            await pilot.pause()
            self.assertTrue(pane.query_one('#models-download').disabled)
            pane.set_source('bundled')
            await pilot.pause()
            pane._load_manifest(self.dir / 'models.json')             # Q4_K_M is missing here
            pane._refresh()
            await pilot.pause()
            with mock.patch.object(m, 'download_bundled', return_value='downloaded X') as dl:
                await pilot.click('#models-download')
                await pilot.pause()
            self.assertEqual(len(screen.jobs), 1)
            self.assertIn('Download', screen.jobs[0])
            self.assertIn('Q4_K_M', screen.jobs[0])
            dl.assert_called_once()
            self.assertEqual(pane.last_result, 'downloaded X')
            self.assertIn('downloaded X', str(pane.query_one('#models-note').content))
            # nothing missing among the selection -> still no job
            screen.jobs.clear()
            write_manifest(self.dir / 'full-models.json', q4_present=True)
            pane._load_manifest(self.dir / 'full-models.json')
            pane._refresh()
            await pilot.pause()
            pane.query_one('#models-download').press()    # a second click can be swallowed by the press animation
            await pilot.pause()
            self.assertEqual(screen.jobs, [])
            self.assertIn('nothing to download', str(pane.query_one('#models-note').content))

    async def test_summary_and_arguments_on_a_bare_pane(self):
        pane = m.ModelsPane()
        self.assertEqual(pane.summary(), 'no model selected yet')
        with self.assertRaises(ValueError) as cm:
            pane.arguments()
        self.assertIn('no source selected', str(cm.exception))


if __name__ == '__main__':
    unittest.main()

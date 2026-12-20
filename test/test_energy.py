"""Unit tests for tools/energy.py and its use in tools/gguf_paired_llama.py.

No hardware needed: RAPL sysfs trees are faked in temporary directories and
counters are simulated to exercise wrap handling.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import energy  # noqa: E402
import gguf_paired_llama  # noqa: E402


def make_package(root: Path, rel: str, name: str, max_range: int, value: int) -> Path:
    pkg = root / rel
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / 'name').write_text(name + '\n', encoding='ascii')
    (pkg / 'max_energy_range_uj').write_text(f'{max_range}\n', encoding='ascii')
    (pkg / 'energy_uj').write_text(f'{value}\n', encoding='ascii')
    return pkg


class FakeReader:
    """Serves scripted counter values per file, raising if exhausted."""

    def __init__(self, script):
        self.script = {str(Path(k)): list(v) for k, v in script.items()}

    def __call__(self, path):
        key = str(Path(path))
        values = self.script.get(key)
        if values:
            return values.pop(0)
        return int(Path(path).read_text(encoding='ascii').strip())


class RaplWrapTest(unittest.TestCase):
    def test_single_package_wrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = make_package(root, 'intel-rapl/intel-rapl0', 'package-0', 1000, 900)
            meter = energy.open_meter('rapl', rapl_root=root)
            self.assertEqual(meter.scope, 'cpu-package')
            self.assertEqual(meter.paths, [str(pkg.resolve())])   # temp dirs can be symlinks or short names
            start = meter.start()
            self.assertEqual(start, 0)
            # 900 -> 100 wraps across max_energy_range_uj=1000: delta = 200 uJ.
            (pkg / 'energy_uj').write_text('100\n', encoding='ascii')
            self.assertAlmostEqual(meter.stop(start), 200e-6, places=12)
            # 100 -> 950 no wrap: delta = 850 uJ, cumulative 1050 uJ.
            (pkg / 'energy_uj').write_text('950\n', encoding='ascii')
            self.assertAlmostEqual(meter.stop(start), 1050e-6, places=12)

    def test_wrap_within_measured_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = make_package(root, 'intel-rapl0', 'package-0', 500, 450)
            energy_path = pkg / 'energy_uj'
            # init reads 450, start reads 450, stop reads 50 -> wrap delta = 100 uJ.
            reader = FakeReader({energy_path: [450, 450, 50]})
            meter = energy.RaplMeter([pkg], reader=reader)
            start = meter.start()
            joules = meter.stop(start)
            self.assertAlmostEqual(joules, (50 + 500 - 450) / 1e6, places=12)

    def test_periodic_samples_catch_multiple_wraps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = make_package(root, 'intel-rapl0', 'package-0', 1000, 900)
            energy_path = pkg / 'energy_uj'
            # init, start, sample1, sample2, stop: spans two full counter ranges.
            reader = FakeReader({energy_path: [900, 900, 100, 50, 900]})
            meter = energy.RaplMeter([pkg], reader=reader)
            start = meter.start()
            meter.sample()
            meter.sample()
            self.assertAlmostEqual(meter.stop(start), 2000e-6, places=12)

    def test_alias_package_counted_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_package(root, 'intel-rapl0', 'package-0', 1000, 0)
            make_package(root, 'intel-rapl-mmio0', 'package-0', 1000, 0)
            packages = energy.find_rapl_packages(root)
            self.assertEqual(len(packages), 1)
            meter = energy.open_meter('rapl', rapl_root=root)
            self.assertEqual(len(meter.paths), 1)

    def test_invalid_counter_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = make_package(root, 'intel-rapl0', 'package-0', 1000, 1000)
            with self.assertRaises(energy.MeterError) as ctx:
                energy.open_meter('rapl', rapl_root=root)
            self.assertIn('invalid energy_uj', str(ctx.exception))

    def test_multiple_packages_summed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p0 = make_package(root, 'intel-rapl/intel-rapl0', 'package-0', 1000, 900)
            p1 = make_package(root, 'intel-rapl/intel-rapl1', 'package-1', 2000, 100)
            meter = energy.open_meter('rapl', rapl_root=root)
            self.assertEqual(len(meter.paths), 2)
            start = meter.start()
            (p0 / 'energy_uj').write_text('50\n', encoding='ascii')    # wrap: 150 uJ
            (p1 / 'energy_uj').write_text('400\n', encoding='ascii')   # 300 uJ
            self.assertAlmostEqual(meter.stop(start), 450e-6, places=12)

    def test_non_package_domains_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_package(root, 'intel-rapl/intel-rapl0', 'package-0', 1000, 0)
            make_package(root, 'intel-rapl/intel-rapl0/intel-rapl0-0', 'core', 1000, 0)
            make_package(root, 'intel-rapl/intel-rapl0/intel-rapl0-1', 'dram', 1000, 0)
            packages = energy.find_rapl_packages(root)
            self.assertEqual([p.name for p in packages], ['intel-rapl0'])


class MeterErrorTest(unittest.TestCase):
    def test_none_meter_is_opt_in_noop(self):
        self.assertIsNone(energy.open_meter('none'))
        self.assertEqual(energy.describe_meter(None),
                         {'kind': 'none', 'scope': None, 'paths': [], 'packages': 0})

    def test_missing_meter_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(energy.MeterError) as ctx:
                energy.open_meter('rapl', rapl_root=Path(tmp) / 'absent')
            self.assertIn('no RAPL CPU-package meter found', str(ctx.exception))
            self.assertIn('absent', str(ctx.exception))

    @unittest.skipIf(sys.platform != 'win32', 'Windows-only: the default RAPL root is absent')
    def test_windows_request_fails_with_clear_error(self):
        with self.assertRaises(energy.MeterError) as ctx:
            energy.open_meter('rapl')
        msg = str(ctx.exception)
        self.assertIn('no RAPL CPU-package meter found', msg)
        self.assertIn('Windows', msg)
        self.assertIn('requires Linux', msg)

    def test_permission_denied_is_reported(self):
        with mock.patch.object(Path, 'read_text',
                               side_effect=PermissionError(13, 'Permission denied')):
            with self.assertRaises(energy.MeterError) as ctx:
                energy.read_counter(Path('/sys/class/powercap/intel-rapl:0/energy_uj'))
            msg = str(ctx.exception)
            self.assertIn('permission denied', msg)
            self.assertIn('energy_uj', msg)

    def test_missing_wrap_range_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = make_package(root, 'intel-rapl0', 'package-0', 1000, 0)
            (pkg / 'max_energy_range_uj').unlink()
            with self.assertRaises(energy.MeterError) as ctx:
                energy.open_meter('rapl', rapl_root=root)
            self.assertIn('max_energy_range_uj', str(ctx.exception))

    def test_unreadable_counter_is_reported(self):
        with mock.patch.object(Path, 'read_text', side_effect=OSError(5, 'I/O error')):
            with self.assertRaises(energy.MeterError) as ctx:
                energy.read_counter(Path('/sys/class/powercap/intel-rapl0/energy_uj'))
            msg = str(ctx.exception)
            self.assertIn('cannot read', msg)
            self.assertIn('energy_uj', msg)

    def test_describe_meter_identifies_scope_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = make_package(root, 'intel-rapl/intel-rapl0', 'package-0', 1000, 0)
            meter = energy.open_meter('rapl', rapl_root=root)
            info = energy.describe_meter(meter)
            self.assertEqual(info['kind'], 'rapl')
            self.assertEqual(info['scope'], 'cpu-package')
            self.assertEqual(info['paths'], [str((pkg / 'energy_uj').resolve())])
            self.assertEqual(info['packages'], 1)

    def test_cli_fails_clearly_when_rapl_requested_but_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(energy, 'DEFAULT_RAPL_ROOT', Path(tmp) / 'absent'), \
                 mock.patch.object(sys, 'argv', ['gguf_paired_llama.py', '--energy-meter', 'rapl']):
                with self.assertRaises(SystemExit) as ctx:
                    gguf_paired_llama.main()
            self.assertIn('--energy-meter rapl', str(ctx.exception))
            self.assertIn('no RAPL CPU-package meter found', str(ctx.exception))


class JoulesPerTokenTest(unittest.TestCase):
    def test_joules_per_token(self):
        self.assertAlmostEqual(energy.joules_per_token(12.0, 24), 0.5)
        self.assertAlmostEqual(energy.joules_per_token(1.5, 3), 0.5)

    def test_none_without_energy_or_tokens(self):
        self.assertIsNone(energy.joules_per_token(None, 24))
        self.assertIsNone(energy.joules_per_token(12.0, 0))


class PairedMedianEnergyTest(unittest.TestCase):
    def test_paired_medians_and_ratios(self):
        dense = [{'energyJoules': j, 'joulesPerToken': j / 20} for j in (10.0, 12.0, 14.0)]
        screen = [{'energyJoules': j, 'joulesPerToken': j / 20} for j in (5.0, 6.0, 7.0)]
        med = energy.paired_median_energy(dense, screen)
        self.assertAlmostEqual(med['joules']['dense'], 12.0)
        self.assertAlmostEqual(med['joules']['screen'], 6.0)
        self.assertAlmostEqual(med['joules']['ratio'], 0.5)
        self.assertAlmostEqual(med['joulesPerToken']['dense'], 0.6)
        self.assertAlmostEqual(med['joulesPerToken']['screen'], 0.3)
        self.assertAlmostEqual(med['joulesPerToken']['ratio'], 0.5)

    def test_none_without_meter(self):
        dense = [{'energyJoules': None, 'joulesPerToken': None}] * 3
        screen = [{'energyJoules': None, 'joulesPerToken': None}] * 3
        self.assertIsNone(energy.paired_median_energy(dense, screen))


if __name__ == '__main__':
    unittest.main()

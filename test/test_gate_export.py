"""Regression tests: recorded gate validation, the shared report command builder
(CLI run + TUI export), receipt replay on the fake binary and the TUI gate roundtrip.

    python -m unittest discover -s test -p test_gate_export.py
"""
import contextlib
import io
import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import test_cli as tc  # noqa: E402
from test_tui import FAKE_BIN, FakeRun  # noqa: E402
from quantcheck import checkpoints, cli, config, events, replay  # noqa: E402
from quantcheck.tui import export as texport  # noqa: E402


def base_thresholds(**over):
    thr = {'source': None, 'marginThreshold': 0.6931471805599453, 'maxKld': 0.02,
           'maxConfidentFlipRate': 0.01, 'maxOutcomeRegressions': {'default': 1, 'presets': {}},
           'requireTemplateMatch': False, 'judgeUnusualRatio': 0.1,
           'judgeImplausibleRatio': 0.01, 'maxImplausibleRate': None}
    thr.update(over)
    return thr


class TestCheckedThresholdsGate(unittest.TestCase):
    def test_gate_absent_defaults_and_valid_modes_pass(self):
        self.assertEqual(texport.checked_thresholds(base_thresholds())['gate'], 'default')
        for mode in config.GATE_MODES:
            self.assertEqual(
                texport.checked_thresholds(base_thresholds(gate=mode))['gate'], mode)

    def test_invalid_gate_fails_closed(self):
        for bad in ('loose', 'STRICT', '', None, 1, True):
            with self.assertRaises(texport.ExportError) as ctx:
                texport.checked_thresholds(base_thresholds(gate=bad))
            self.assertIn('gate', str(ctx.exception))
            self.assertIn('invalid', str(ctx.exception))


class TestReportCommandBuilder(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-gate-')
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name) / 'with space'
        self.dir.mkdir()

    def test_shared_builder_quotes_and_lists_every_effective_threshold(self):
        thr = base_thresholds(source='my cfg.toml', maxKld=0.03, maxConfidentFlipRate=0.05,
                              maxImplausibleRate=0.25,
                              maxOutcomeRegressions={'default': 2, 'presets': {'qa-exact': 4}},
                              marginThreshold=0.5, gate='strict')
        run_dir = self.dir / 'run dir'
        outs = [self.dir / n for n in ('report.json', 'report.html', 'receipt.json')]
        noise = self.dir / 'noise floor.json'
        binary = [sys.executable, str(self.dir / 'fake bin.py')]
        cmd = cli.report_command(run_dir, *outs, thr, noise_floor_path=noise, binary=binary)
        self.assertEqual(cmd, texport._report_command(
            run_dir, *outs, thr, noise, binary=binary))
        argv = shlex.split(cmd)
        self.assertEqual(argv[:3], ['python', '-m', 'quantcheck'])
        self.assertEqual(argv[3], 'report')
        pairs = {argv[i]: argv[i + 1] for i in range(4, len(argv) - 1)
                 if argv[i].startswith('--') and argv[i] != '--strict-gate'}
        self.assertEqual(pairs['--run'], run_dir.as_posix())
        self.assertEqual(pairs['--config'], 'my cfg.toml')
        self.assertEqual(pairs['--max-kld'], repr(0.03))
        self.assertEqual(pairs['--max-confident-flip-rate'], repr(0.05))
        self.assertEqual(pairs['--max-implausible-rate'], repr(0.25))
        self.assertEqual(pairs['--max-outcome-regressions'], '2')
        self.assertEqual(pairs['--margin-threshold'], repr(0.5))
        self.assertEqual(pairs['--noise-floor'], noise.as_posix())
        self.assertEqual(pairs['--out'], outs[0].as_posix())
        self.assertEqual(pairs['--html'], outs[1].as_posix())
        self.assertEqual(pairs['--receipt'], outs[2].as_posix())
        self.assertIn('--strict-gate', argv)
        presets = [argv[i + 1] for i, a in enumerate(argv) if a == '--preset-regressions']
        self.assertEqual(presets, ['qa-exact=4'])
        bins = [argv[i + 1] for i, a in enumerate(argv) if a == '--bin']
        self.assertEqual(bins, binary)
        # the first part stays unquoted, paths with spaces are quoted
        self.assertTrue(cmd.startswith('python -m quantcheck report '))
        self.assertIn(shlex.quote(str(self.dir / 'fake bin.py')), cmd)

    def test_no_config_still_emits_overrides_and_default_gate_has_no_flag(self):
        thr = base_thresholds(maxKld=0.01, maxOutcomeRegressions={'default': 0, 'presets': {}},
                              gate='default')
        cmd = cli.report_command('run', 'r.json', 'r.html', 'rc.json', thr)
        argv = shlex.split(cmd)
        self.assertNotIn('--config', argv)
        self.assertNotIn('--strict-gate', argv)
        self.assertNotIn('--bin', argv)   # default binary
        self.assertEqual(argv[argv.index('--max-kld') + 1], repr(0.01))
        self.assertEqual(argv[argv.index('--max-outcome-regressions') + 1], '0')
        self.assertEqual(argv[argv.index('--margin-threshold') + 1],
                         repr(thr['marginThreshold']))

    def test_checkpoint_command_never_gets_bin_flag(self):
        thr = base_thresholds()
        cp = checkpoints.command()
        cmd = cli.report_command('run', 'r.json', 'r.html', 'rc.json', thr, binary=cp)
        self.assertNotIn('--bin', shlex.split(cmd))
        cmd2 = cli.report_command('run', 'r.json', 'r.html', 'rc.json', thr, binary=cp,
                                  checkpoint=True)
        self.assertNotIn('--bin', shlex.split(cmd2))
        # a checkpoint binary with checkpoint=True is also left alone when it differs
        cmd3 = cli.report_command('run', 'r.json', 'r.html', 'rc.json', thr,
                                  binary=['py', 'engine.py'], checkpoint=True)
        self.assertNotIn('--bin', shlex.split(cmd3))


class TestRunExportRoundtrip(FakeRun, unittest.TestCase):
    def do_run(self, extra=(), *, expected=0, with_config=True):
        args = self.run_args(extra=extra)
        if not with_config:
            i = args.index('--config')
            del args[i:i + 2]
        code, stdout, stderr = tc.run_cli(args)
        self.assertEqual(code, expected, stdout + stderr)
        return replay.load_events(self.out / events.EVENTS_FILE)[0]

    def replay_report(self, command):
        argv = shlex.split(command)
        self.assertEqual(argv[:4], ['python', '-m', 'quantcheck', 'report'])
        return tc.run_cli(argv[3:])

    def test_receipt_report_command_replays_on_fake_binary(self):
        out = self.out
        self.do_run()
        rc_path = out / 'receipt.json'
        rc = json.loads(rc_path.read_text(encoding='utf-8'))
        cmd = next(c['command'] for c in rc['commands'] if c['label'] == 'report')
        argv = shlex.split(cmd)
        self.assertEqual(argv[argv.index('--config') + 1], self.config.as_posix())
        bins = [argv[i + 1] for i, a in enumerate(argv) if a == '--bin']
        self.assertEqual(bins, FAKE_BIN)
        self.assertNotIn('--strict-gate', argv)
        before = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        code, stdout, stderr = self.replay_report(cmd)
        self.assertEqual(code, 0, stdout + stderr)
        after = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(after['verdict'], before['verdict'])
        self.assertEqual(after['thresholds']['gate'], 'default')
        self.assertEqual(after['thresholds']['maxKld'], 0.02)
        # the replayed report rebuilt the receipt around the fake binary; it verifies
        code, stdout, stderr = tc.run_cli(['verify-receipt', '--receipt', str(rc_path)])
        self.assertEqual(code, 0, stdout + stderr)
        rc2 = json.loads(rc_path.read_text(encoding='utf-8'))
        self.assertEqual([b['path'] for b in rc2['binaries']],
                         [Path(t).as_posix() for t in FAKE_BIN])

    def test_run_without_config_records_effective_overrides(self):
        out = self.out
        self.do_run(['--max-kld', '0.05', '--max-outcome-regressions', '2',
                     '--preset-regressions', 'mini-qa=3'], with_config=False)
        rc = json.loads((out / 'receipt.json').read_text(encoding='utf-8'))
        cmd = next(c['command'] for c in rc['commands'] if c['label'] == 'report')
        argv = shlex.split(cmd)
        self.assertNotIn('--config', argv)
        self.assertEqual(argv[argv.index('--max-kld') + 1], repr(0.05))
        self.assertEqual(argv[argv.index('--max-outcome-regressions') + 1], '2')
        self.assertEqual(argv[argv.index('--preset-regressions') + 1], 'mini-qa=3')
        code, stdout, stderr = self.replay_report(cmd)
        self.assertEqual(code, 0, stdout + stderr)
        rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(rep['thresholds']['maxKld'], 0.05)
        self.assertEqual(rep['thresholds']['maxOutcomeRegressions'],
                         {'default': 2, 'presets': {'mini-qa': 3}})

    def test_tui_export_strict_gate_roundtrip_and_invalid_gate(self):
        out = self.out
        # Zero flips pass the default gate at zero but fail strict at equality.
        start = self.do_run(['--strict-gate', '--max-confident-flip-rate', '0'], expected=1)
        thr = start['thresholds']
        self.assertEqual(thr['gate'], 'strict')
        original = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        dest = self.dir / 'export'
        with contextlib.redirect_stdout(io.StringIO()):
            res = texport.export_run(out, ['cpu'], dest, thr, binary=FAKE_BIN)
        self.assertEqual([r['passed'] for r in res], [False])
        for folder in (out, dest):
            rc = json.loads((folder / 'receipt.json').read_text(encoding='utf-8'))
            cmd = next(c['command'] for c in rc['commands'] if c['label'] == 'report')
            self.assertIn('--strict-gate', shlex.split(cmd))
            exported = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(exported['verdict'], original['verdict'])
            code, stdout, stderr = self.replay_report(cmd)
            self.assertEqual(code, 1, stdout + stderr)
            self.assertIn('borderline: 95% CI', stdout)
            self.assertNotIn('0.0 > 0.0', stdout)
            replayed = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(replayed['thresholds'], thr)
            self.assertEqual(replayed['verdict'], original['verdict'])
        code, stdout, stderr = tc.run_cli(['verify-receipt', '--receipt', str(dest / 'receipt.json')])
        self.assertEqual(code, 0, stdout + stderr)
        # absent gate in the recording defaults to 'default' and emits no --strict-gate
        legacy = {k: v for k, v in thr.items() if k != 'gate'}
        cmd2 = texport._report_command(out, dest / 'a.json', dest / 'a.html', dest / 'a.rc',
                                       texport.checked_thresholds(legacy), None, binary=FAKE_BIN)
        self.assertNotIn('--strict-gate', shlex.split(cmd2))
        # an invalid recorded gate fails closed on export
        with self.assertRaises(texport.ExportError) as ctx:
            texport.export_run(out, ['cpu'], dest, dict(thr, gate='loose'), binary=FAKE_BIN)
        self.assertIn('gate', str(ctx.exception))
        self.assertIn('invalid', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()

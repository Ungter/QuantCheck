"""Machine-readable results: `run --json`, `summary`, `report --json`, `share --json`."""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_cli as tc  # noqa: E402
from test_tui import GPU, FakeRun  # noqa: E402
from quantcheck import summary  # noqa: E402


class TestRunJson(FakeRun, unittest.TestCase):
    def run_json(self, extra=(), noise='0'):
        code, out, err = tc.run_cli(self.run_args('run', ['--json', *extra]), env={'FAKE_QC_NOISE': noise})
        lines = [line for line in out.splitlines() if line.strip()]
        self.assertEqual(len(lines), 1, out)          # nothing but the JSON object on stdout
        return code, json.loads(lines[0]), err

    def test_passing_run_prints_one_summary(self):
        code, doc, err = self.run_json()
        self.assertEqual((code, doc['ok'], doc['exitCode'], doc['passed']), (0, True, 0, True))
        self.assertIn('run:', err)                     # progress went to stderr
        self.assertEqual({q['name'] for q in doc['quants']}, {'Q8_0', 'Q4_K_M'})
        q = doc['quants'][0]
        for key in ('sizeBytes', 'meanKld', 'top1Agreement', 'flips', 'regressions', 'implausibleRate',
                    'acceptance', 'tokensPerSecond', 'peakMemoryBytes', 'gate', 'failures'):
            self.assertIn(key, q)
        self.assertEqual(doc['files']['report'], 'report.json')
        self.assertEqual(doc['files']['receipt'], 'receipt.json')
        self.assertEqual(doc['recommendation']['quant'], doc['smallestPassingQuant'])

    def test_failing_thresholds_keep_exit_code_1(self):
        self.config.write_text('max_kld = 0.0000001\n', encoding='utf-8')
        code, doc, _ = self.run_json(noise='0.5')
        self.assertEqual((code, doc['exitCode'], doc['passed']), (1, 1, False))
        self.assertTrue(all(q['gate'] == 'fail' and q['failures'] for q in doc['quants']))
        self.assertIsNone(doc['recommendation'])

    def test_multi_backend_summary(self):
        argv = self.run_args('run', ['--json', '--backends', 'cuda,cpu'])
        i = argv.index('--backend')
        del argv[i:i + 2]
        with mock.patch('quantcheck.engine.gpu_info', return_value=GPU):
            code, out, err = tc.run_cli(argv, env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, err[-800:])
        doc = json.loads(out)
        self.assertEqual(doc['backends'], ['cuda', 'cpu'])
        self.assertEqual(sorted({q['backend'] for q in doc['quants']}), ['cpu', 'cuda'])
        self.assertEqual(doc['files']['devices'], 'devices.json')

    def test_summary_share_and_errors(self):
        code, doc, _ = self.run_json()
        self.assertEqual(code, 0)
        code, out, _ = tc.run_cli(['summary', '--run', str(self.out)])
        self.assertEqual(code, 0)
        self.assertIn('PASS', out)
        self.assertIn('recommendation:', out)
        code, out, _ = tc.run_cli(['summary', '--run', str(self.out), '--budget-gb', '0', '--json'])
        self.assertIsNone(json.loads(out)['recommendation'])          # nothing fits a tiny budget
        code, out, _ = tc.run_cli(['share', '--run', str(self.out), '--json'])
        self.assertEqual((code, json.loads(out)['path'].endswith('results.html')), (0, True))
        code, out, _ = tc.run_cli(['summary', '--run', str(self.dir / 'missing'), '--json'])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)['ok'], False)

    def test_recommend_prefers_quality_within_budget(self):
        quants = [{'name': 'A', 'backend': 'cpu', 'gate': 'pass', 'sizeBytes': 1e9, 'peakMemoryBytes': 2e9,
                   'meanKld': 0.01, 'tokensPerSecond': 10},
                  {'name': 'B', 'backend': 'cpu', 'gate': 'pass', 'sizeBytes': 2e9, 'peakMemoryBytes': 3e9,
                   'meanKld': 0.001, 'tokensPerSecond': 5},
                  {'name': 'C', 'backend': 'cpu', 'gate': 'fail', 'sizeBytes': 5e8, 'peakMemoryBytes': 1e9,
                   'meanKld': 0.5, 'tokensPerSecond': 20}]
        self.assertEqual(summary.recommend(quants)['quant'], 'A')               # smallest passing
        self.assertEqual(summary.recommend(quants, 3.5e9)['quant'], 'B')        # best KLD that fits
        self.assertEqual(summary.recommend(quants, 2.5e9)['quant'], 'A')
        self.assertIsNone(summary.recommend(quants, 1.5e9))                     # only a failing quant fits


if __name__ == '__main__':
    unittest.main()

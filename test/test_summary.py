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

    def test_recommend_returns_smallest_and_best_quality_without_budget(self):
        quants = [{'name': 'A', 'backend': 'cpu', 'gate': 'pass', 'sizeBytes': 2e9,
                    'peakMemoryBytes': None, 'meanKld': 0.01, 'tokensPerSecond': 30},
                   {'name': 'B', 'backend': 'cpu', 'gate': 'pass', 'sizeBytes': 4e9,
                    'peakMemoryBytes': None, 'meanKld': 0.001, 'tokensPerSecond': 5}]
        rec = summary.recommend(quants)
        self.assertEqual(rec['quant'], 'A')                                   # smallest eligible
        self.assertEqual(rec['smallest']['quant'], 'A')
        self.assertEqual(rec['bestQuality']['quant'], 'B')                    # lowest KLD
        self.assertIn('lowest KLD', rec['bestQuality']['reason'])
        self.assertIn('smallest passing quant', rec['reason'])

    def test_recommend_excludes_unknown_size_and_unknown_kld(self):
        quants = [{'name': 'unknown-size', 'backend': 'cpu', 'gate': 'pass',
                    'sizeBytes': None, 'meanKld': 0.001},
                   {'name': 'unknown-kld', 'backend': 'cpu', 'gate': 'pass',
                    'sizeBytes': 1e9, 'meanKld': None},
                   {'name': 'known', 'backend': 'cpu', 'gate': 'pass',
                    'sizeBytes': 2e9, 'meanKld': 0.01}]
        rec = summary.recommend(quants)
        self.assertEqual(rec['quant'], 'known')
        self.assertIn('unknown-size (unknown size)', rec['reason'])
        self.assertIn('unknown-kld (unknown KLD)', rec['reason'])
        self.assertIsNone(summary.recommend(quants[:2]))

    def test_recommend_requires_passing_on_every_backend(self):
        quants = [{'name': 'A', 'backend': 'cuda', 'gate': 'pass', 'sizeBytes': 1e9,
                    'peakMemoryBytes': 1e9, 'meanKld': 0.001},
                   {'name': 'A', 'backend': 'cpu', 'gate': 'fail', 'sizeBytes': 1e9,
                    'peakMemoryBytes': 1e9, 'meanKld': 0.001},
                   {'name': 'B', 'backend': 'cuda', 'gate': 'pass', 'sizeBytes': 2e9,
                    'peakMemoryBytes': 2e9, 'meanKld': 0.01},
                   {'name': 'B', 'backend': 'cpu', 'gate': 'pass', 'sizeBytes': 2e9,
                    'peakMemoryBytes': 2e9, 'meanKld': 0.01}]
        rec = summary.recommend(quants)
        self.assertEqual(rec['quant'], 'B')                                  # A is better but fails on cpu
        self.assertIn('A (does not pass on every backend (cpu))', rec['reason'])
        self.assertIn('passes on every backend', rec['reason'])

    def test_recommend_budget_uses_peak_memory_else_file_size(self):
        quants = [{'name': 'A', 'backend': 'cpu', 'gate': 'pass', 'sizeBytes': 1e9,
                    'peakMemoryBytes': 3e9, 'meanKld': 0.001},
                   {'name': 'B', 'backend': 'cpu', 'gate': 'pass', 'sizeBytes': 2e9,
                    'peakMemoryBytes': None, 'meanKld': 0.002}]
        rec = summary.recommend(quants, 2.5e9)
        self.assertEqual(rec['quant'], 'B')                                  # A needs 3 GB of memory
        self.assertEqual((rec['footprintBytes'], rec['footprintKind']), (2e9, 'file size'))
        self.assertEqual(summary.recommend(quants, 4e9)['quant'], 'A')

    def test_recommend_ungated_run_uses_every_quant(self):
        quants = [{'name': 'A', 'backend': 'cpu', 'gate': None, 'sizeBytes': 2e9, 'meanKld': 0.01},
                  {'name': 'B', 'backend': 'cpu', 'gate': None, 'sizeBytes': 4e9, 'meanKld': 0.001}]
        rec = summary.recommend(quants)
        self.assertEqual(rec['quant'], 'A')
        self.assertIn('no thresholds set', rec['reason'])

    def test_strict_gate_run_reports_intervals_and_labels(self):
        code, doc, err = self.run_json(extra=['--strict-gate'])
        self.assertEqual(code, 0, err[-800:])
        rep = json.loads((self.out / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(rep['thresholds']['gate'], 'strict')
        self.assertEqual(rep['verdict']['gate'], 'strict')
        self.assertTrue(rep['verdict']['passed'])
        for q in rep['fidelity']['perQuant']:
            self.assertEqual(q['uncertainty']['unit'], 'prompt')
            self.assertEqual(q['uncertainty']['resamples'], 2000)
            self.assertIsNotNone(q['uncertainty']['kldCi'])
            self.assertIsNotNone(q['uncertainty']['confidentFlipRateCi'])
            self.assertEqual({c['confidence'] for c in q['checks']}, {'clear pass'})
            self.assertIn('mcnemarPValue', rep['outcomes']['presets'][0]['perQuant'][0])
        for row in doc['quants']:
            self.assertEqual(row['confidence'], 'clear pass')
            self.assertIsNotNone(row['uncertainty']['kldCi'])
        html = (self.out / 'report.html').read_text(encoding='utf-8')
        self.assertIn('strict gate', html)
        self.assertIn('clear pass', html)


class TestCommittedRuns(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[1]
    LIVE = ROOT / 'docs' / 'results' / 'quant-check' / 'tui' / 'live-lfm3'

    def test_live_lfm3_summary_recommends_one_quant_for_both_backends(self):
        doc = summary.summarize(self.LIVE)
        self.assertEqual(doc['backends'], ['cuda', 'cpu'])
        rec = doc['recommendation']
        self.assertIsNotNone(rec)
        self.assertEqual(rec['quant'], 'Q8_0')
        self.assertIn('passes on every backend', rec['reason'])
        gates = {(q['name'], q['backend']): q['gate'] for q in doc['quants']}
        self.assertTrue(all(gates[('Q8_0', b)] == 'pass' for b in ('cuda', 'cpu')))
        # the TUI helper picks the same quant from the same rows
        from quantcheck.tui import tradeoffs
        rows = [dict(q, quant=q['name'], passed=q['gate'] == 'pass')
                for q in doc['quants'] if q['gate'] is not None]
        key, reason = tradeoffs.recommend(rows, None)
        self.assertEqual(key[0], rec['quant'])
        self.assertIn(rec['quant'], reason)


class TestRowsConfidence(unittest.TestCase):
    def report(self, outcome_confidence):
        return {
            'fidelity': {'perQuant': [{'quant': 'Q4_K_M', 'bytes': 1e9, 'kldMean': 0.01,
                                       'checks': [{'metric': 'kld', 'confidence': 'clear pass'}]}]},
            'outcomes': {'presets': [{'preset': 'p1', 'perQuant': [
                {'quant': 'Q4_K_M', 'confidence': outcome_confidence, 'regression': 0}]}]},
            'verdict': {'passingQuants': ['Q4_K_M'], 'failures': []},
        }

    def fidelity(self):
        return {'variants': [{'quants': {'Q4_K_M': {
            'quant': {'bytes': 1e9}, 'metrics': {'kld': {'mean': 0.01}},
            'performance': {'peakMemoryBytes': 0, 'tokensPerSecond': 5.0}}}}]}

    def test_fidelity_rows_include_gated_outcome_confidence(self):
        rows = summary._quant_rows('cpu', self.fidelity(), None, self.report('borderline'))
        self.assertEqual(rows[0]['confidence'], 'borderline')
        rows = summary._quant_rows('cpu', self.fidelity(), None, self.report('clear fail'))
        self.assertEqual(rows[0]['confidence'], 'clear fail')

    def test_report_rows_include_gated_outcome_confidence(self):
        rows = summary._report_quant_rows('cpu', self.report('clear fail'))
        self.assertEqual(rows[0]['confidence'], 'clear fail')
        rows = summary._report_quant_rows('cpu', self.report('clear pass'))
        self.assertEqual(rows[0]['confidence'], 'clear pass')

    def test_missing_report_or_outcomes_give_no_outcome_confidence(self):
        rows = summary._quant_rows('cpu', self.fidelity(), None, None)
        self.assertIsNone(rows[0]['confidence'])
        doc = self.report('borderline')
        del doc['outcomes']
        self.assertEqual(summary._report_quant_rows('cpu', doc)[0]['confidence'], 'clear pass')
        self.assertEqual(summary._quant_rows('cpu', self.fidelity(), None, doc)[0]['confidence'],
                         'clear pass')                               # checks only, no outcome labels


class TestRecommendFootprint(unittest.TestCase):
    def row(self, name, backend='cpu', gate='pass', size=1e9, peak=None, kld=0.01, tps=10):
        return {'name': name, 'backend': backend, 'gate': gate, 'sizeBytes': size,
                'peakMemoryBytes': peak, 'meanKld': kld, 'tokensPerSecond': tps}

    def test_zero_or_negative_peak_falls_back_to_file_size(self):
        quants = [self.row('A', size=4e9, peak=0, kld=0.001),
                  self.row('B', size=1e9, peak=-5, kld=0.01)]
        rec = summary.recommend(quants, 2e9)
        self.assertEqual(rec['quant'], 'B')                 # A's zero sample is 4 GB on disk
        self.assertIsNone(summary.recommend(quants, 0))     # nothing fits 0 GB
        rec = summary.recommend(quants, 4e9)
        self.assertEqual((rec['quant'], rec['footprintBytes'], rec['footprintKind']),
                         ('A', 4e9, 'file size'))
        self.assertIn('file size 4.00 GB', rec['bestQuality']['reason'])

    def test_zero_peak_on_one_backend_uses_that_backends_file_size(self):
        quants = [self.row('A', 'cuda', size=1e9, peak=2e9, kld=0.001),
                  self.row('A', 'cpu', size=5e9, peak=0, kld=0.001),
                  self.row('B', 'cuda', size=1e9, peak=1e9, kld=0.01),
                  self.row('B', 'cpu', size=1e9, peak=1e9, kld=0.01)]
        self.assertEqual(summary.recommend(quants, 3e9)['quant'], 'B')
        rec = summary.recommend(quants, 5.5e9)
        self.assertEqual((rec['quant'], rec['footprintBytes'], rec['footprintKind']),
                         ('A', 5e9, 'file size'))

    def test_top_level_footprint_describes_primary_pick(self):
        quants = [self.row('A', size=3e9, peak=4e9, kld=0.001),
                  self.row('B', size=1e9, peak=1.5e9, kld=0.01)]
        rec = summary.recommend(quants)
        self.assertEqual(rec['quant'], 'B')                 # primary is the smallest
        self.assertEqual((rec['footprintBytes'], rec['footprintKind']), (1.5e9, 'peak memory'))
        self.assertIn('peak memory 4.00 GB', rec['bestQuality']['reason'])
        rec = summary.recommend(quants, 5e9)
        self.assertEqual((rec['quant'], rec['footprintBytes'], rec['footprintKind']),
                         ('A', 4e9, 'peak memory'))

    def test_ungated_recommendation_never_claims_every_backend_pass(self):
        quants = [self.row('A', gate=None, size=2e9, peak=2e9, kld=0.01),
                  self.row('B', gate=None, size=4e9, peak=4e9, kld=0.001)]
        rec = summary.recommend(quants)
        self.assertEqual(rec['quant'], 'A')
        self.assertNotIn('passes on every backend', rec['reason'])
        self.assertNotIn('passes on every backend', rec['bestQuality']['reason'])
        self.assertIn('no thresholds set', rec['bestQuality']['reason'])
        rec = summary.recommend(quants, 10e9)
        self.assertEqual(rec['quant'], 'B')
        self.assertNotIn('passes on every backend', rec['reason'])


if __name__ == '__main__':
    unittest.main()

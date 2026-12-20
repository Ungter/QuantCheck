"""Tests for the shareable results page (quantcheck/share.py, `share` CLI, TUI export).

    python -X utf8 -m unittest discover -s test -p "test_*.py"
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import test_cli as tc  # noqa: E402  (mini GGUF writer and in-process CLI runner)
from quantcheck import cli, outputs, replay, share  # noqa: E402
from quantcheck.tui import export as texport  # noqa: E402

FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]
MALICIOUS = '</script><img src=x onerror=alert(1)>'
THRESHOLDS = {
    'source': None, 'marginThreshold': 0.6931471805599453,
    'maxKld': 0.02, 'maxConfidentFlipRate': 0.01,
    'maxOutcomeRegressions': {'default': 1, 'presets': {}},
    'requireTemplateMatch': False,
    'judgeUnusualRatio': 0.1, 'judgeImplausibleRatio': 0.01,
    'maxImplausibleRate': None,
}


def page_data(html_text):
    marker = '<script type="application/json" id="qc-data">'
    start = html_text.index(marker) + len(marker)
    end = html_text.index('</script>', start)
    return json.loads(html_text[start:end])


def judgement(tokens):
    """[(text, cls, ratio, rank)] -> stored {'tokens': [...], 'summary': {...}}."""
    out = []
    counts = {'ok': 0, 'unusual': 0, 'implausible': 0}
    for text, cls, ratio, rank in tokens:
        counts[cls] += 1
        entry = {'text': text, 'refLogprob': -0.1, 'refRank': rank, 'ratio': ratio, 'class': cls}
        if cls != 'ok':
            entry['alternatives'] = [{'text': 'altA', 'logprob': -0.2},
                                     {'text': 'altB', 'logprob': -1.5}]
        out.append(entry)
    n = len(out)
    return {'tokens': out, 'summary': {
        'tokens': n, 'ok': counts['ok'], 'unusual': counts['unusual'],
        'implausible': counts['implausible'], 'implausibleRate': counts['implausible'] / n,
        'acceptance': 0.75, 'refNll': 1.25}}


def answers_judgement():
    return judgement([('hello', 'ok', 1.0, 1), (' ', 'ok', 0.9, 1),
                      ('world', 'unusual', 0.05, 4), ('!', 'implausible', 0.001, 9)])


def quant_doc(name, kld, bytes_, *, passed=None, performance=None):
    q = {
        'quant': {'name': name, 'bytes': bytes_, 'sha256': 'a' * 64, 'path': f'/models/{name}.gguf'},
        'engine': {'backend': 'CPU', 'threads': 4},
        'metrics': {
            'positions': 8, 'k': 4,
            'kld': {'mean': kld, 'max': kld * 2},
            'flips': {'confidentRateOfPositions': 0.005, 'confident': 1, 'nearTie': 1,
                      'total': 2, 'refMargins': [1.2, 0.1]},
            'top1Agreement': {'agree': 7, 'total': 8},
        },
        'judgement': answers_judgement()['summary'],
        'chatTemplate': {'sha256': 'b' * 64, 'referenceSha256': 'b' * 64, 'matches': True},
    }
    if performance is not None:
        q['performance'] = performance
    return q


def fidelity_doc(quants, *, engine=None, created='2026-01-02T03:04:05Z'):
    engine = engine or {'backend': 'CPU', 'threads': 4, 'gpu': 'Fake GPU', 'driver': '1.0',
                        'llamaCommit': 'c' * 40, 'buildFlags': {'GGML_CUDA': True}}
    return {
        'format': 'quantcheck-fidelity/1', 'createdUtc': created,
        'model': 'Fake/LFM3-1.7B', 'repo': 'Fake/LFM3-1.7B-GGUF', 'revision': 'rev1',
        'llamaCommit': 'c' * 40, 'k': 4, 'steps': 3, 'marginThreshold': 0.6931471805599453,
        'expectedOrder': list(quants), 'overallMeanKld': {n: q['metrics']['kld']['mean'] for n, q in quants.items()},
        'variants': [{
            'chat': False,
            'referencePack': {
                'dir': 'refpack', 'format': 'quantcheck-refpack/1', 'tool': 'qc_logits gen',
                'model': {'path': '/models/BF16.gguf', 'sha256': 'd' * 64, 'bytes': 3_000_000_000},
                'workload': {'promptLabels': ['p0', 'p1']},
                'engine': engine,
            },
            'quants': quants,
        }],
    }


def outcomes_doc(names, *, regressions=None):
    regressions = regressions or {}
    quants = {}
    for name in names:
        regs = regressions.get(name, [])
        quants[name] = {
            'quant': name, 'sha256': 'a' * 64, 'engine': {'backend': 'CPU'},
            'summary': {'cases': 2, 'quantPassed': 2 - len(regs),
                        'outcomes': {'unchanged_pass': 2 - len(regs), 'unchanged_fail': 0,
                                     'regression': len(regs), 'improvement': 0},
                        'divergence': {'identical': 2 - len(regs), 'medianFirstPosition': None}},
            'regressions': regs, 'improvements': [],
            'cases': [{'id': 'c1', 'class': 'unchanged_pass', 'firstDivergence': None,
                       'kind': 'identical', 'refMargin': None},
                      {'id': 'c2', 'class': 'unchanged_pass', 'firstDivergence': None,
                       'kind': 'identical', 'refMargin': None}],
        }
    return {
        'format': 'quantcheck-outcomes/1', 'createdUtc': '2026-01-02T03:05:00Z',
        'model': 'Fake/LFM3-1.7B', 'engine': {'backend': 'CPU', 'threads': 4},
        'weights': {}, 'expectedOrder': list(names),
        'presets': [{'file': 'workloads/mini-qa.jsonl', 'sha256': 'e' * 64, 'caseCount': 2,
                     'promptsSha256': 'f' * 64, 'reference': {'quant': 'BF16'},
                     'quants': quants}],
    }


def outputs_doc(names, *, prompt=MALICIOUS):
    j = answers_judgement()
    prompts = [{
        'index': 0, 'id': 'p0', 'prompt': prompt,
        'reference': {'text': 'hello world!', 'tokens': [1, 2, 3]},
        'quants': {n: {'text': 'hello world!', 'tokens': [1, 2, 3], 'firstDivergence': None,
                       'judgement': j} for n in names},
    }, {
        'index': 1, 'id': 'p1', 'prompt': 'second prompt',
        'reference': {'text': 'ok', 'tokens': [4]},
        'quants': {n: {'text': 'ok', 'tokens': [4], 'firstDivergence': None,
                       'judgement': judgement([('ok', 'ok', 1.0, 1)])} for n in names},
    }]
    cases = [{
        'preset': 'mini-qa', 'id': 'c1',
        'reference': {'text': 'hi', 'tokens': [5]},
        'quants': {n: {'text': 'hi', 'tokens': [5], 'firstDivergence': None,
                       'judgement': judgement([('hi', 'ok', 1.0, 1)])} for n in names},
    }]
    return {'format': outputs.OUTPUTS_FORMAT, 'createdUtc': '2026-01-02T03:06:00Z',
            'model': 'Fake/LFM3-1.7B', 'reference': 'BF16', 'prompts': prompts, 'cases': cases}


def receipt_doc():
    return {
        'format': 'quantcheck-receipt/1', 'createdUtc': '2026-01-02T03:07:00Z',
        'model': {'name': 'Fake/LFM3-1.7B'},
        'models': [{'role': 'reference', 'name': 'BF16', 'path': 'models/BF16.gguf',
                    'sha256': 'd' * 64, 'bytes': 3_000_000_000},
                   {'role': 'quant', 'name': 'Q8_0', 'path': 'models/Q8_0.gguf',
                    'sha256': 'a' * 64, 'bytes': 2_000_000_000}],
        'workloads': [{'kind': 'prompts', 'name': 'prompts', 'path': 'prompts.json',
                       'fileSha256': '1' * 64, 'contentSha256': '2' * 64}],
        'refpack': {'dir': 'refpack', 'format': 'quantcheck-refpack/1',
                    'manifestSha256': '3' * 64, 'dataFile': 'data.npz', 'dataSha256': '4' * 64},
        'binaries': [{'path': 'build/bin/qc_logits.exe', 'sha256': '5' * 64, 'bytes': 1000}],
        'engine': {'backend': 'CPU'}, 'environment': {'os': 'TestOS', 'python': '3.12'},
        'noiseFloor': {'status': 'not measured'},
        'commands': [{'label': 'run', 'command': 'python -m quantcheck run --out run'},
                     {'label': 'verify-receipt',
                      'command': 'python -m quantcheck verify-receipt --receipt run/receipt.json'}],
    }


def write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding='utf-8')


def make_run(root, *, names=('Q8_0', 'Q4_K_M'), with_outputs=True, with_report=True,
             with_receipt=True, with_performance=False, with_events=False, prompt=MALICIOUS):
    """Synthetic run directory: fidelity + outcomes (+ outputs/report/receipt)."""
    root = Path(root)
    quants = {}
    for i, name in enumerate(names):
        perf = None
        if with_performance:
            perf = {'tokensPerSecond': 42.5 - i * 10, 'decodeTokens': 16, 'decodeSeconds': 0.4,
                    'peakMemoryBytes': 1_500_000_000 - i * 500_000_000,
                    'memoryKind': 'rss', 'sizeBytes': 2_000_000_000 - i * 1_000_000_000}
        quants[name] = quant_doc(name, 0.001 * (i + 1), 2_000_000_000 - i * 1_000_000_000,
                                 performance=perf)
    fid = fidelity_doc(quants)
    out = outcomes_doc(names)
    write_json(root / 'fidelity.json', fid)
    write_json(root / 'outcomes.json', out)
    if with_outputs:
        write_json(root / 'outputs.json', outputs_doc(names, prompt=prompt))
    if with_report:
        rep = json.loads(json.dumps(_report(fid, out)))
        write_json(root / 'report.json', rep)
    if with_receipt:
        write_json(root / 'receipt.json', receipt_doc())
    if with_events:
        write_json(root / 'run.json', {'format': 'quantcheck-run/1',
                                       'command': 'python -m quantcheck run --out run'})
        (root / 'events.jsonl').write_text(
            json.dumps({'type': 'run_start', 'thresholds': THRESHOLDS}) + '\n', encoding='utf-8')
    return root


def _report(fid, out):
    from quantcheck import report
    return report.build_report(fid, out, THRESHOLDS)


class ShareSynthetic(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-share-')
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_page_builds_with_judged_answers(self):
        run = make_run(self.dir / 'run')
        path = share.build_page(run)
        self.assertEqual(path, run / 'results.html')
        html = path.read_text(encoding='utf-8')
        self.assertTrue(html.startswith('<!DOCTYPE html>'))
        self.assertIn('<svg', html)
        self.assertIn('prefers-color-scheme', html)
        self.assertNotIn('<script src', html)
        self.assertNotIn('<link', html)
        data = page_data(html)
        self.assertTrue(data['verdict']['gated'])
        self.assertTrue(data['verdict']['passed'])
        self.assertEqual(data['verdict']['smallestQuant'], 'Q4_K_M')
        self.assertEqual(data['model'], 'Fake/LFM3-1.7B')
        self.assertIn('Fake GPU', data['engineText'])
        self.assertEqual(data['backendNames'], ['cpu'])
        prompts = data['backends']['cpu']['prompts']
        self.assertEqual(len(prompts), 2)
        j = prompts[0]['quants']['Q8_0']['judgement']
        classes = [t['c'] for t in j['tokens']]
        self.assertEqual(classes, ['ok', 'ok', 'unusual', 'implausible'])
        bad = j['tokens'][3]
        self.assertEqual(bad['c'], 'implausible')
        self.assertLess(bad['r'], 0.01)
        self.assertEqual(bad['k'], 9)
        self.assertEqual(bad['a'][0][0], 'altA')
        self.assertEqual(j['summary']['implausible'], 1)
        self.assertEqual(len(data['backends']['cpu']['cases']), 1)
        # the static legend and the script refer to all three token classes
        for cls in ('ok', 'unusual', 'implausible'):
            self.assertIn(cls, html)
        # receipt hashes and the verify command are in the page
        rc = data['provenance']['receipt']
        self.assertIsNotNone(rc)
        self.assertEqual(len(rc['sha256']), 64)
        self.assertIn('verify-receipt', rc['verifyCommand'])
        self.assertEqual(rc['models'][0]['sha256'], 'd' * 64)
        self.assertEqual(rc['file'], 'receipt.json')

    def test_malicious_prompt_is_escaped(self):
        run = make_run(self.dir / 'run', prompt=MALICIOUS)
        path = share.build_page(run)
        html = path.read_text(encoding='utf-8')
        self.assertNotIn('</script><img', html)
        self.assertNotIn('<img src=x', html)
        self.assertEqual(html.count('</script>'), 2)   # data block + script only
        self.assertIn('\\u003c/script\\u003e\\u003cimg src=x onerror=alert(1)\\u003e', html)
        data = page_data(html)
        self.assertEqual(data['backends']['cpu']['prompts'][0]['prompt'], MALICIOUS)

    def test_works_without_outputs_performance_report_receipt(self):
        run = make_run(self.dir / 'run', with_outputs=False, with_report=False,
                       with_receipt=False)
        path = share.build_page(run, self.dir / 'out' / 'page.html')
        self.assertEqual(path, self.dir / 'out' / 'page.html')
        data = page_data(path.read_text(encoding='utf-8'))
        self.assertFalse(data['verdict']['gated'])
        self.assertIsNone(data['verdict']['passed'])
        self.assertFalse(data['backends']['cpu']['hasOutputs'])
        self.assertEqual(data['backends']['cpu']['prompts'], [])
        self.assertIsNone(data['provenance']['receipt'])
        self.assertIsNone(data['quants'][0]['performance'])
        self.assertEqual(data['quants'][0]['regressions'], {'mini-qa': 0})
        # ungated quants, no performance columns content
        self.assertIsNone(data['quants'][0]['passed'])

    def test_report_absent_uses_thresholds_from_events(self):
        run = make_run(self.dir / 'run', with_report=False, with_events=True)
        path = share.build_page(run)
        data = page_data(path.read_text(encoding='utf-8'))
        self.assertTrue(data['verdict']['gated'])
        self.assertTrue(data['verdict']['passed'])
        self.assertEqual(data['verdict']['smallestQuant'], 'Q4_K_M')
        self.assertTrue(all(q['passed'] for q in data['quants']))
        self.assertEqual(data['provenance']['runCommand'], 'python -m quantcheck run --out run')

    def test_performance_rendered_when_present(self):
        run = make_run(self.dir / 'run', with_performance=True)
        data = page_data(share.build_page(run).read_text(encoding='utf-8'))
        perf = data['quants'][0]['performance']
        self.assertAlmostEqual(perf['tokensPerSecond'], 42.5)
        self.assertEqual(perf['memoryKind'], 'rss')
        self.assertEqual(perf['sizeBytes'], 2_000_000_000)
        self.assertEqual(data['quants'][1]['performance']['sizeBytes'], 1_000_000_000)

    def test_truncation_caps_tokens_per_answer(self):
        run = make_run(self.dir / 'run')
        long_tokens = [('t', 'ok', 1.0, 1)] * (share.MAX_ANSWER_TOKENS + 5)
        doc = outputs_doc(['Q8_0', 'Q4_K_M'], prompt='short')
        for p in doc['prompts']:
            for q in p['quants'].values():
                q['judgement'] = judgement(long_tokens)
        write_json(run / 'outputs.json', doc)
        data = page_data(share.build_page(run).read_text(encoding='utf-8'))
        j = data['backends']['cpu']['prompts'][0]['quants']['Q8_0']['judgement']
        self.assertEqual(len(j['tokens']), share.MAX_ANSWER_TOKENS)
        self.assertEqual(j['total'], share.MAX_ANSWER_TOKENS + 5)
        self.assertTrue(j['truncated'])
        self.assertEqual(j['summary']['tokens'], share.MAX_ANSWER_TOKENS + 5)

    def test_multi_backend_selector(self):
        run = make_run(self.dir / 'run')
        cpu = run / 'backends' / 'cpu'
        write_json(cpu / 'fidelity.json', fidelity_doc(
            {'Q8_0': quant_doc('Q8_0', 0.002, 2_000_000_000)},
            engine={'backend': 'CPU', 'threads': 8, 'gpu': 'Fake GPU', 'llamaCommit': 'c' * 40}))
        write_json(cpu / 'outcomes.json', outcomes_doc(['Q8_0']))
        cpu_out = outputs_doc(['Q8_0'], prompt='cpu prompt')
        write_json(cpu / 'outputs.json', cpu_out)
        write_json(cpu / 'report.json', _report(
            json.loads((cpu / 'fidelity.json').read_text(encoding='utf-8')),
            json.loads((cpu / 'outcomes.json').read_text(encoding='utf-8'))))
        devices = {
            'format': 'quantcheck-devices/1', 'backends': ['cuda', 'cpu'], 'primary': 'cuda',
            'gpu': 'Fake GPU',
            'quants': {
                'Q8_0': {'backends': {
                    'cuda': {'meanKld': 0.001, 'top1Agree': 7, 'positions': 8, 'flips': 2,
                             'nearTie': 1, 'confident': 1, 'regressions': {'mini-qa': 0},
                             'passed': True},
                    'cpu': {'meanKld': 0.002, 'top1Agree': 6, 'positions': 8, 'flips': 3,
                            'nearTie': 2, 'confident': 1, 'regressions': {'mini-qa': 0},
                            'passed': True},
                }},
                'Q4_K_M': {'backends': {
                    'cuda': {'meanKld': 0.002, 'top1Agree': 7, 'positions': 8, 'flips': 2,
                             'nearTie': 1, 'confident': 1, 'regressions': {'mini-qa': 0},
                             'passed': True},
                    'cpu': {'meanKld': 0.004, 'top1Agree': 6, 'positions': 8, 'flips': 3,
                            'nearTie': 2, 'confident': 1, 'regressions': {'mini-qa': 0},
                            'passed': True},
                }},
            },
            'verdict': {'gated': True, 'passed': True, 'smallestQuant': 'Q8_0',
                        'backends': {'cuda': {'passed': True, 'smallestQuant': 'Q8_0', 'exitCode': 0},
                                     'cpu': {'passed': True, 'smallestQuant': 'Q8_0', 'exitCode': 0}}},
        }
        write_json(run / 'devices.json', devices)
        data = page_data(share.build_page(run).read_text(encoding='utf-8'))
        self.assertEqual(data['backendNames'], ['cuda', 'cpu'])
        self.assertEqual(data['primaryBackend'], 'cuda')
        self.assertIn('cuda, cpu', data['devicesText'])
        self.assertEqual(data['backends']['cpu']['prompts'][0]['prompt'], 'cpu prompt')
        self.assertEqual(data['backends']['cuda']['prompts'][0]['prompt'], MALICIOUS)
        self.assertEqual(len(data['devices']['rows']), 2)
        self.assertTrue(data['devices']['rows'][0]['backends']['cpu']['passed'])
        self.assertEqual(data['devices']['rows'][0]['backends']['cpu']['meanKld'], 0.002)

    def test_regressions_section(self):
        reg = {'id': 'c2', 'firstDivergence': {'position': 1, 'kind': 'token'},
               'refMargin': 2.5, 'refText': 'ref text', 'quantText': 'quant text',
               'refReason': 'pass', 'quantReason': 'fail'}
        run = make_run(self.dir / 'run')
        out = outcomes_doc(['Q8_0', 'Q4_K_M'], regressions={'Q4_K_M': [reg]})
        write_json(run / 'outcomes.json', out)
        fid = json.loads((run / 'fidelity.json').read_text(encoding='utf-8'))
        from quantcheck import report
        strict = dict(THRESHOLDS, maxOutcomeRegressions={'default': 0, 'presets': {}})
        write_json(run / 'report.json', report.build_report(fid, out, strict))
        data = page_data(share.build_page(run).read_text(encoding='utf-8'))
        self.assertEqual(len(data['regressions']), 1)
        self.assertEqual(data['regressions'][0]['quant'], 'Q4_K_M')
        self.assertEqual(data['regressions'][0]['quantText'], 'quant text')
        self.assertEqual(data['quants'][1]['regressions'], {'mini-qa': 1})
        self.assertFalse(data['quants'][1]['passed'])

    def test_missing_fidelity_raises(self):
        with self.assertRaises(share.ShareError):
            share.build_page(self.dir / 'nothing')
        empty = self.dir / 'empty'
        empty.mkdir()
        with self.assertRaises(share.ShareError):
            share.build_page(empty)
        (empty / 'fidelity.json').write_text('{"format": "other/1"}', encoding='utf-8')
        with self.assertRaises(share.ShareError):
            share.build_page(empty)


class ShareCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-share-cli-')
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_cli_share_exit_codes(self):
        run = make_run(self.dir / 'run')
        code, out, err = tc.run_cli(['share', '--run', str(run)])
        self.assertEqual(code, 0, out + err)
        self.assertIn('wrote', out)
        self.assertTrue((run / 'results.html').is_file())
        custom = self.dir / 'elsewhere' / 'page.html'
        code, out, err = tc.run_cli(['share', '--run', str(run), '--out', str(custom)])
        self.assertEqual(code, 0, out + err)
        self.assertTrue(custom.is_file())
        code, out, err = tc.run_cli(['share', '--run', str(self.dir / 'missing')])
        self.assertEqual(code, 2)
        self.assertIn('error:', err)
        empty = self.dir / 'empty'
        empty.mkdir()
        code, out, err = tc.run_cli(['share', '--run', str(empty)])
        self.assertEqual(code, 2)
        self.assertIn('fidelity', err)
        code, out, err = tc.run_cli(['share'])
        self.assertEqual(code, 2)


class ShareFromRun(unittest.TestCase):
    """A real fake-binary run -> outputs.json with judgements -> share + TUI export."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-share-run-')
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.ref = self.dir / 'LFM3-1.7B-BF16.gguf'
        tc.write_mini_gguf(self.ref)
        tc.write_mini_gguf(self.dir / 'LFM3-1.7B-Q4_K_M.gguf')
        tc.write_mini_gguf(self.dir / 'LFM3-1.7B-Q8_0.gguf', pad=4096)
        self.prompts = self.dir / 'prompts.json'
        self.prompts.write_text(json.dumps({'prompts': [
            {'id': 'p0', 'prompt': 'hello world'},
            {'id': 'p1', 'prompt': 'second ' + MALICIOUS}]}), encoding='utf-8')
        self.workload = self.dir / 'mini-qa.jsonl'
        check = {'type': 'regex', 'pattern': '^[a-z]+$'}
        self.workload.write_text(''.join(json.dumps(c) + '\n' for c in [
            {'id': 'c1', 'messages': [{'role': 'user', 'content': 'say hi'}], 'max_tokens': 4,
             'check': check}]), encoding='utf-8')
        (self.dir / 'build').mkdir()
        (self.dir / 'build' / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')
        self.models = self.dir / 'models.json'
        self.models.write_text(json.dumps({'model': 'Fake/LFM3-1.7B', 'quants': {
            'BF16': {'path': self.ref.as_posix()},
            'Q4_K_M': {'path': (self.dir / 'LFM3-1.7B-Q4_K_M.gguf').as_posix()},
            'Q8_0': {'path': (self.dir / 'LFM3-1.7B-Q8_0.gguf').as_posix()}}}), encoding='utf-8')
        self.config = self.dir / 'quantcheck.toml'
        self.config.write_text('max_kld = 0.02\nmax_confident_flip_rate = 0.01\n'
                               'max_outcome_regressions = 1\n', encoding='utf-8')
        self.out = self.dir / 'run'

    def run_args(self):
        return ['run', '--models', str(self.models), '--quants', 'Q8_0,Q4_K_M',
                '--prompts', str(self.prompts), '--workloads', str(self.workload),
                '--out', str(self.out), '--k', '4', '--steps', '3', '--gen-k', '4',
                '--backend', 'cpu', '--threads', '4', '--llama-repo', str(ROOT),
                '--build-dir', str(self.dir / 'build'), '--bin', FAKE_BIN[0], '--bin', FAKE_BIN[1],
                '--config', str(self.config), '--no-cache']

    def test_share_and_tui_export_write_results_html(self):
        code, out, err = tc.run_cli(self.run_args(), env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, out + err)
        code, out, err = tc.run_cli(['share', '--run', str(self.out)])
        self.assertEqual(code, 0, out + err)
        html = (self.out / 'results.html').read_text(encoding='utf-8')
        self.assertNotIn('</script><img', html)
        data = page_data(html)
        self.assertTrue(data['verdict']['passed'])
        self.assertEqual(data['verdict']['smallestQuant'], 'Q4_K_M')
        prompts = data['backends']['cpu']['prompts']
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1]['prompt'], 'second ' + MALICIOUS)
        j = prompts[0]['quants']['Q8_0']['judgement']
        self.assertIsNotNone(j)
        self.assertEqual(j['summary']['tokens'], len(j['tokens']))
        self.assertIn('ok', [t['c'] for t in j['tokens']])
        self.assertEqual(len(data['backends']['cpu']['cases']), 1)
        self.assertIsNotNone(data['backends']['cpu']['cases'][0]['quants']['Q8_0']['judgement'])
        rc = data['provenance']['receipt']
        # The sharer's folders are replaced by <run> so the page can be published.
        self.assertEqual(rc['verifyCommand'], 'python -m quantcheck verify-receipt --receipt <run>/receipt.json')

        # TUI export also writes results.html next to report.html
        start = replay.load_events(self.out / 'events.jsonl')[0]
        dest = self.dir / 'export'
        with contextlib.redirect_stdout(io.StringIO()):
            res = texport.export_run(self.out, ['cpu'], dest, start['thresholds'], binary=FAKE_BIN)
        self.assertEqual(res[0]['files'][-1], dest / 'results.html')
        self.assertTrue((dest / 'results.html').is_file())
        edata = page_data((dest / 'results.html').read_text(encoding='utf-8'))
        verify = edata['provenance']['receipt']['verifyCommand']
        self.assertTrue(verify.endswith('/export/receipt.json'), verify)
        self.assertNotIn(Path.home().as_posix(), verify)
        self.assertEqual(edata['verdict'], data['verdict'])


class TestPrivacy(unittest.TestCase):
    def test_shared_page_hides_local_folders(self):
        run = Path(tempfile.mkdtemp(prefix='qc-share-private-'))
        self.addCleanup(shutil.rmtree, run, ignore_errors=True)
        doc = {'local': str(run / 'outputs.json'), 'home': str(Path.home() / 'models' / 'm.gguf'),
               'nested': [str(Path.cwd() / 'cache' / 'm.gguf').replace('\\', '/')]}
        clean = share._strip_local_paths(doc, run)
        self.assertEqual(clean['local'].replace('\\', '/'), '<run>/outputs.json')
        self.assertTrue(clean['home'].replace('\\', '/').startswith('~/'))
        self.assertTrue(clean['nested'][0].startswith('./'))
        if os.name == 'nt':
            # Windows temp paths often arrive as 8.3 short names (C:/Users/RUNNER~1/...).
            long_dir = run / 'a folder with a long name'
            long_dir.mkdir()
            import ctypes
            buf = ctypes.create_unicode_buffer(32768)
            if ctypes.windll.kernel32.GetShortPathNameW(str(long_dir), buf, len(buf)) and buf.value != str(long_dir):
                short = share._strip_local_paths({'p': buf.value + '\\x.json'}, run)['p']
                self.assertTrue(short.replace('\\', '/').startswith('<run>/'), short)
        self.assertEqual(share._public_model_name(
            'G:/x/cache/hub/models--org--Model-1B/snapshots/' + 'a' * 40), 'org/Model-1B')
        self.assertEqual(share._public_model_name('D:/models/llama-q4.gguf'), 'llama-q4.gguf')


if __name__ == '__main__':
    unittest.main()

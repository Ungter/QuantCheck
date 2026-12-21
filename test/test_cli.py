"""Tests for phase 4: thresholds config, detokenizer, report, receipt and the CLI.

No model and no GPU: test/fake_qc_logits.py stands in for build/bin/qc_logits and
a hand-built minimal GGUF provides a real chat template and token table.

    python -m unittest discover -s test -p "test_*.py"
"""
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import fake_qc_logits as fake  # noqa: E402
from quantcheck import cli, config, detok, report, receipt  # noqa: E402

FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]

MINI_TMPL = (
    "{{- bos_token -}}"
    "{%- for m in messages -%}"
    "{%- if m.role == 'system' -%}"
    "<|im_start|>system\n{{ m.content }}"
    "{%- if tools %}\n<tools>\n"
    "{%- for t in tools %}{{ (t.function if t.function is defined else t) | tojson }}\n{% endfor -%}"
    "</tools>{% endif -%}"
    "<|im_end|>\n"
    "{%- elif m.role == 'user' -%}"
    "<|im_start|>user\n{{ m.content }}<|im_end|>\n"
    "{%- elif m.role == 'assistant' -%}"
    "{% generation %}<|im_start|>assistant\n{{ m.content }}<|im_end|>\n{% endgeneration %}"
    "{%- else -%}"
    "<|im_start|>tool\n{{ m.content }}<|im_end|>\n"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "<|im_start|>assistant\n<think>{{ '</think>' if not enable_thinking else '' }}"
    "{%- endif -%}"
)

VOCAB = ['<pad>', '<|im_end|>', '<|startoftext|>', 'hello', '\u0120world', '\u010a']


def write_mini_gguf(path, template=MINI_TMPL, pad=0, vocab=VOCAB):
    def s(x):
        b = x.encode('utf-8')
        return struct.pack('<Q', len(b)) + b

    kvs = [
        ('general.architecture', 4, struct.pack('<I', 1)),
        ('tokenizer.chat_template', 8, s(template)),
        ('tokenizer.ggml.tokens', 9, struct.pack('<IQ', 8, len(vocab)) + b''.join(s(t) for t in vocab)),
        ('tokenizer.ggml.bos_token_id', 4, struct.pack('<I', 2)),
        ('tokenizer.ggml.eos_token_id', 4, struct.pack('<I', 1)),
    ]
    out = struct.pack('<IIQQ', 0x46554747, 3, 0, len(kvs))
    for key, vtype, val in kvs:
        out += s(key) + struct.pack('<I', vtype) + val
    Path(path).write_bytes(out + b'\0' * pad)


class TmpDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-cli-')
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)


class TestConfig(TmpDir):
    def test_toml_and_json_roundtrip(self):
        toml = self.dir / 'qc.toml'
        toml.write_text('max_kld = 0.02\nmax_confident_flip_rate = 0.005\n'
                        'max_outcome_regressions = 0\n[preset_regressions]\nqa-exact = 8\n',
                        encoding='utf-8')
        cfg = config.load_config(toml)
        self.assertEqual(cfg['maxKld'], 0.02)
        self.assertEqual(cfg['maxConfidentFlipRate'], 0.005)
        self.assertEqual(cfg['maxOutcomeRegressions'], {'default': 0, 'presets': {'qa-exact': 8}})
        self.assertTrue(config.has_thresholds(cfg))
        js = self.dir / 'qc.json'
        js.write_text(json.dumps({'max_kld': 0.1, 'margin_threshold': 1.0}), encoding='utf-8')
        cfg2 = config.load_config(js)
        self.assertEqual(cfg2['maxKld'], 0.1)
        self.assertEqual(cfg2['marginThreshold'], 1.0)
        self.assertIsNone(cfg2['maxConfidentFlipRate'])

    def test_bad_configs_fail_closed(self):
        cases = [
            ('unknown.toml', 'max_kkld = 0.1\n', 'unknown key'),
            ('type.toml', 'max_kld = "fast"\n', 'must be a number'),
            ('range.toml', 'max_confident_flip_rate = 2.0\n', 'must be <='),
            ('neg.toml', 'max_outcome_regressions = -1\n', 'must be >='),
            ('int.toml', 'max_outcome_regressions = 1.5\n', 'must be an integer'),
            ('table.toml', 'preset_regressions = 3\n', 'must be a table'),
            ('broken.toml', 'max_kld = [\n', 'invalid TOML'),
        ]
        for name, text, needle in cases:
            p = self.dir / name
            p.write_text(text, encoding='utf-8')
            with self.assertRaises(config.ConfigError, msg=name) as ctx:
                config.load_config(p)
            self.assertIn(needle, str(ctx.exception), name)
        bad = self.dir / 'qc.yaml'
        bad.write_text('max_kld: 1\n', encoding='utf-8')
        with self.assertRaises(config.ConfigError) as ctx:
            config.load_config(bad)
        self.assertIn('must be .toml or .json', str(ctx.exception))
        with self.assertRaises(config.ConfigError):
            config.load_config(self.dir / 'missing.toml')

    def test_flags_override_config_and_validation(self):
        base = config.parse_config({'max_kld': 0.5, 'max_outcome_regressions': 3,
                                    'preset_regressions': {'qa-exact': 8}}, 'base')
        merged = config.merge_config(base, max_kld=0.1, max_confident_flip_rate=0.01,
                                     preset_regressions={'qa-exact': 2})
        self.assertEqual(merged['maxKld'], 0.1)
        self.assertEqual(merged['maxConfidentFlipRate'], 0.01)
        self.assertEqual(merged['maxOutcomeRegressions'],
                         {'default': 3, 'presets': {'qa-exact': 2}})
        self.assertEqual(base['maxKld'], 0.5)
        with self.assertRaises(config.ConfigError):
            config.merge_config(base, max_kld=-1.0)
        with self.assertRaises(config.ConfigError):
            config.merge_config(base, max_confident_flip_rate=1.5)
        self.assertEqual(config.parse_preset_regressions(['qa-exact=8', 'tool-calls=0']),
                         {'qa-exact': 8, 'tool-calls': 0})
        for bad in ('qa-exact', '=3', 'qa-exact=x', 'qa-exact=-1'):
            with self.assertRaises(config.ConfigError, msg=bad):
                config.parse_preset_regressions([bad])
        self.assertFalse(config.has_thresholds(config.default_config()))


class TestDetok(TmpDir):
    def test_byte_level_bpe_and_specials(self):
        self.assertEqual(detok.decode(VOCAB, [3, 4, 5, 3]), 'hello world\nhello')
        self.assertEqual(detok.decode(['\u2581hi', '<0x0A>', '<|im_end|>'], [0, 1, 2]),
                         ' hi\n<|im_end|>')

    def test_load_vocab_and_fail_closed(self):
        p = self.dir / 'mini.gguf'
        write_mini_gguf(p)
        vocab = detok.load_vocab(p)
        self.assertEqual(vocab[3], 'hello')
        with self.assertRaises(detok.DetokError):
            detok.decode(vocab, [999])
        with self.assertRaises(detok.DetokError):
            detok.decode([], [0])
        with self.assertRaises(detok.DetokError):
            detok.decode(vocab, ['x'])
        bad = self.dir / 'bad.gguf'
        bad.write_bytes(b'NOTGGUF')
        with self.assertRaises(detok.DetokError):
            detok.load_vocab(bad)


def _metrics(kld, conf, near, positions=100, agree=None):
    agree = positions - conf - near if agree is None else agree
    return {
        'positions': positions, 'k': 8, 'marginThreshold': 0.6931471805599453,
        'top1Agreement': {'agree': agree, 'total': positions, 'rate': agree / positions},
        'kld': {'mean': kld},
        'flips': {'total': conf + near, 'nearTie': near, 'confident': conf,
                  'confidentRateOfPositions': conf / positions},
        'flipExamples': [
            {'prompt': 0, 'pos': 1, 'refToken': 3, 'quantToken': 4, 'refTokenLabel': 3,
             'refMargin': 2.5, 'class': 'confident', 'refText': 'hello', 'quantText': ' world',
             'context': 'say '},
            {'prompt': 0, 'pos': 2, 'refToken': 4, 'quantToken': 3, 'refTokenLabel': 4,
             'refMargin': 0.1, 'class': 'near_tie'},
        ],
    }


def _fidelity(quants):
    return {
        'format': 'quantcheck-fidelity/1', 'model': 'Fake/Model', 'repo': 'Fake/Repo',
        'revision': 'rev1', 'llamaCommit': 'a' * 40, 'marginThreshold': 0.6931471805599453,
        'kldMethod': 'lower bound', 'expectedOrder': list(quants),
        'variants': [{
            'chat': False,
            'referencePack': {'dir': 'packs/ref', 'model': {'path': 'ref.gguf', 'sha256': 'b' * 64,
                                                            'bytes': 1000},
                              'workload': {'promptsFile': 'prompts.json', 'promptsSha256': 'c' * 64,
                                           'promptLabels': ['p0']},
                              'engine': {'llamaCommit': 'a' * 40, 'buildFlags': {}, 'backend': 'CUDA',
                                         'n_gpu_layers': 99, 'threads': 8, 'threadsBatch': 8,
                                         'device': 'GPU', 'gpu': 'Fake GPU', 'driver': '1.0'},
                              'data': {'sha256': 'd' * 64}},
            'quants': {name: {'quant': {'path': f'{name}.gguf', 'sha256': 'e' * 64, 'bytes': info[1]},
                              'engine': {}, 'metrics': _metrics(*info[0])}
                       for name, info in quants.items()},
        }],
    }


def _outcomes(quants, regressions):
    return {
        'format': 'quantcheck-outcomes/1', 'model': 'Fake/Model', 'engine': {},
        'weights': {name: {'path': f'{name}.gguf', 'sha256': 'e' * 64, 'bytes': info[1]}
                    for name, info in quants.items()},
        'presets': [{
            'file': 'workloads/qa.jsonl', 'sha256': 'f' * 64, 'caseCount': 10,
            'promptsSha256': '0' * 64,
            'quants': {name: {
                'summary': {'cases': 10,
                            'outcomes': {'unchanged_pass': 10 - regressions.get(name, 0),
                                         'unchanged_fail': 0, 'regression': regressions.get(name, 0),
                                         'improvement': 0},
                            'divergence': {'identical': 5, 'medianFirstPosition': 2}},
                'regressions': [{'id': 'case-1', 'refMargin': 1.25,
                                 'firstDivergence': {'position': 1, 'kind': 'token'},
                                 'refText': '7', 'quantText': '70', 'refReason': 'exact match',
                                 'quantReason': 'not accepted'}][:regressions.get(name, 0)],
            } for name in quants},
        }],
    }


class TestReport(TmpDir):
    def setUp(self):
        super().setUp()
        self.quants = {'Q8_0': ((0.001, 0, 1), 2000), 'Q4_K_M': ((0.05, 5, 3), 1000)}
        self.thresholds = config.parse_config(
            {'max_kld': 0.02, 'max_confident_flip_rate': 0.005,
             'preset_regressions': {'qa': 2}}, 'test.toml')

    def test_verdict_smallest_quant_and_failures(self):
        rep = report.build_report(_fidelity(self.quants), _outcomes(self.quants, {}),
                                  self.thresholds, created='2026-01-01T00:00:00Z')
        self.assertEqual(rep['format'], 'quantcheck-report/1')
        v = rep['verdict']
        self.assertTrue(v['passed'])   # one quant (Q8_0) meets every threshold
        self.assertEqual(v['passingQuants'], ['Q8_0'])
        self.assertEqual(v['smallestQuant'], 'Q8_0')
        metrics_failed = sorted((f['metric'], f['quant']) for f in v['failures'])
        self.assertEqual(metrics_failed, [('confident_flip_rate', 'Q4_K_M'), ('kld', 'Q4_K_M')])
        self.assertEqual(rep['noiseFloor']['status'], 'not measured')
        self.assertIn('Q4_K_M', [e['quant'] for e in rep['flagged']['confidentFlips']])
        self.assertEqual(rep['flagged']['confidentFlips'][0]['refMargin'], 2.5)
        self.assertEqual(rep['flagged']['confidentFlips'][0]['promptLabel'], 'p0')
        self.assertEqual(rep['flagged']['confidentFlips'][0]['refText'], 'hello')
        per = {q['quant']: q for q in rep['fidelity']['perQuant']}
        self.assertFalse(per['Q4_K_M']['passed'])
        self.assertTrue(per['Q8_0']['passed'])

    def test_outcome_regression_threshold_per_preset(self):
        quants = {'Q8_0': ((0.001, 0, 1), 2000), 'Q4_K_M': ((0.01, 0, 1), 1000)}
        rep = report.build_report(_fidelity(quants), _outcomes(quants, {'Q4_K_M': 5}),
                                  self.thresholds)
        self.assertEqual(rep['verdict']['passingQuants'], ['Q8_0'])
        fail = rep['verdict']['failures'][0]
        self.assertEqual((fail['metric'], fail['preset'], fail['value'], fail['threshold']),
                         ('outcome_regressions', 'qa', 5, 2))
        row = rep['outcomes']['presets'][0]['perQuant'][1]
        self.assertEqual(row['regression'], 5)
        self.assertFalse(row['passed'])
        self.assertEqual(rep['flagged']['regressions'][0]['refMargin'], 1.25)

    def test_unknown_size_is_not_labelled_smallest_quant(self):
        quants = {'Q8_0': ((0.001, 0, 1), 2000), 'Q4_K_M': ((0.01, 0, 1), None)}
        rep = report.build_report(_fidelity(quants), _outcomes(quants, {}), self.thresholds)
        v = rep['verdict']
        self.assertTrue(v['passed'])
        self.assertEqual(v['passingQuants'], ['Q8_0', 'Q4_K_M'])
        self.assertIsNone(v['smallestQuant'])
        self.assertIsNone(v['smallestQuantBytes'])
        self.assertIn('unknown size for Q4_K_M', v['smallestQuantNote'])
        html = report.report_with_html(rep, None)
        self.assertIn('unknown size for Q4_K_M', html)

    def test_no_thresholds_and_bad_inputs_fail_closed(self):
        with self.assertRaises(report.ReportError) as ctx:
            report.build_report(_fidelity(self.quants), _outcomes(self.quants, {}),
                                config.default_config())
        self.assertIn('no thresholds', str(ctx.exception))
        bad = _fidelity(self.quants)
        bad['format'] = 'nope'
        with self.assertRaises(report.ReportError):
            report.build_report(bad, _outcomes(self.quants, {}), self.thresholds)
        bad_out = _outcomes(self.quants, {})
        bad_out['presets'][0]['quants'].pop('Q8_0')
        with self.assertRaises(report.ReportError) as ctx:
            report.build_report(_fidelity(self.quants), bad_out, self.thresholds)
        self.assertIn('no results for quant Q8_0', str(ctx.exception))

    def test_html_is_self_contained_and_escaped(self):
        quants = {'Q8_0<script>': ((0.001, 0, 1), 2000)}
        fid = _fidelity(quants)
        fid['variants'][0]['quants']['Q8_0<script>']['metrics']['flipExamples'][0]['refText'] = '<b>x</b>'
        rep = report.build_report(fid, _outcomes(quants, {}), self.thresholds)
        html = report.report_with_html(rep, None)
        self.assertTrue(html.startswith('<!doctype html>'))
        self.assertIn('<svg', html)
        self.assertIn('</svg>', html)
        self.assertIn('Q8_0&lt;script&gt;', html)
        self.assertIn('&lt;b&gt;x&lt;/b&gt;', html)
        self.assertNotIn('<script', html)
        self.assertNotIn('<link', html)
        self.assertNotIn('src=', html)
        self.assertNotIn('url(', html)
        self.assertIn('not measured', html)


class TestReceiptUnit(TmpDir):
    def test_verify_detects_tampering_and_missing(self):
        model = self.dir / 'm.gguf'
        model.write_bytes(b'weights')
        binp = self.dir / 'tool.bin'
        binp.write_bytes(b'binary')
        pack = self.dir / 'pack'
        pack.mkdir()
        (pack / 'data.npz').write_bytes(b'data')
        (pack / 'manifest.json').write_text(json.dumps(
            {'format': 'quantcheck-refpack/1',
             'data': {'file': 'data.npz', 'sha256': receipt.sha256_file(pack / 'data.npz')},
             'workload': {'promptsSha256': 'c' * 64},
             'model': {'sha256': receipt.sha256_file(model)}}), encoding='utf-8')
        wl = self.dir / 'w.jsonl'
        wl.write_text(json.dumps({'id': 'c1', 'prompt': 'hi', 'max_tokens': 2,
                                  'check': {'type': 'exact', 'answer': 'a'}}) + '\n', encoding='utf-8')
        quants = {'Q8_0': ((0.001, 0, 1), 2000)}
        fid = _fidelity(quants)
        qfile = self.dir / 'Q8_0.gguf'
        qfile.write_bytes(b'quant')
        fid['variants'][0]['quants']['Q8_0']['quant'] = {
            'path': str(qfile), 'sha256': receipt.sha256_file(qfile), 'bytes': qfile.stat().st_size}
        fid['variants'][0]['referencePack']['dir'] = str(pack)
        fid['variants'][0]['referencePack']['model'] = {
            'path': str(model), 'sha256': receipt.sha256_file(model), 'bytes': model.stat().st_size}
        fid['variants'][0]['referencePack']['data'] = {
            'sha256': receipt.sha256_file(pack / 'data.npz')}
        fid['variants'][0]['referencePack']['workload']['promptsFile'] = str(wl)
        out = _outcomes(quants, {})
        out['presets'][0]['file'] = str(wl)
        out['presets'][0]['sha256'] = 'f' * 64
        out['weights'] = {}
        doc = receipt.build_receipt(fid, out, binary=[str(binp)],
                                    commands=[{'label': 'run', 'command': 'python -m quantcheck run'}],
                                    root=self.dir, nvcc='no-such-nvcc')
        self.assertEqual(doc['format'], 'quantcheck-receipt/1')
        self.assertEqual(doc['engine']['llamaCommit'], 'a' * 40)
        self.assertEqual(len(doc['models']), 2)
        self.assertEqual(doc['binaries'][0]['path'], binp.as_posix())
        self.assertEqual(doc['workloads'][1]['kind'], 'workload')
        self.assertIsNone(doc['environment']['cudaVersion'])
        rpath = self.dir / 'receipt.json'
        rpath.write_text(json.dumps(doc), encoding='utf-8')
        res = receipt.verify_receipt(rpath, root=self.dir)
        # workload contentSha256 is deliberately wrong in this synthetic doc
        self.assertEqual([f['reason'] for f in res['failures']], ['content sha256 mismatch'])
        out['presets'][0]['sha256'] = receipt.workloads.load_workload(wl)['sha256']
        doc = receipt.build_receipt(fid, out, binary=[str(binp)], commands=[], root=self.dir,
                                    nvcc='no-such-nvcc')
        rpath.write_text(json.dumps(doc), encoding='utf-8')
        self.assertTrue(receipt.verify_receipt(rpath, root=self.dir)['ok'])
        model.write_bytes(b'weights2')
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertFalse(res['ok'])
        self.assertEqual(res['failures'][0]['reason'], 'sha256 mismatch')
        model.unlink()
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertEqual(res['failures'][0]['reason'], 'missing')
        rpath.write_text('{"format": "nope"}', encoding='utf-8')
        with self.assertRaises(receipt.ReceiptError):
            receipt.verify_receipt(rpath, root=self.dir)

    def test_build_receipt_fails_closed(self):
        quants = {'Q8_0': ((0.001, 0, 1), 2000)}
        fid = _fidelity(quants)
        out = _outcomes(quants, {})
        out['engine'] = {'llamaCommit': 'z' * 40, 'backend': 'CUDA', 'n_gpu_layers': 99,
                         'threads': 8}
        with self.assertRaises(receipt.ReceiptError) as ctx:
            receipt.build_receipt(fid, out, binary=[str(ROOT / 'test' / 'fake_qc_logits.py')],
                                  root=self.dir)
        self.assertIn('differs between fidelity and outcomes', str(ctx.exception))


def run_cli(argv, env=None):
    out, err = io.StringIO(), io.StringIO()
    old = dict(os.environ)
    if env:
        os.environ.update(env)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
    finally:
        os.environ.clear()
        os.environ.update(old)
    return code, out.getvalue(), err.getvalue()


class TestCli(TmpDir):
    def setUp(self):
        super().setUp()
        self.ref = self.dir / 'LFM3-1.7B-BF16.gguf'
        self.q4 = self.dir / 'LFM3-1.7B-Q4_K_M.gguf'
        self.q8 = self.dir / 'LFM3-1.7B-Q8_0.gguf'
        write_mini_gguf(self.ref)
        write_mini_gguf(self.q4)
        write_mini_gguf(self.q8, pad=4096)
        self.prompts = self.dir / 'prompts.json'
        self.prompts.write_text(json.dumps({'prompts': [
            {'id': 'p0', 'prompt': 'hello world'}, {'id': 'p1', 'prompt': 'second prompt'}]}),
            encoding='utf-8')
        self.workload = self.dir / 'mini-qa.jsonl'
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

    def common(self):
        return ['--backend', 'cpu', '--threads', '4', '--llama-repo', str(ROOT),
                '--build-dir', str(self.build)] + ['--bin'] + FAKE_BIN[:1] + ['--bin', FAKE_BIN[1]]

    def refpack_args(self, out):
        return ['refpack', '--model', str(self.ref), '--prompts', str(self.prompts),
                '--out', str(out), '--k', '4', '--steps', '3'] + self.common()

    def run_args(self, out, extra=()):
        return ['run', '--models', str(self.models), '--quants', 'Q8_0,Q4_K_M',
                '--prompts', str(self.prompts), '--workloads', str(self.workload),
                '--out', str(out), '--k', '4', '--steps', '3', '--gen-k', '4'] + \
            self.common() + list(extra)

    def test_refpack_subcommand(self):
        out = self.dir / 'pack'
        code, stdout, stderr = run_cli(self.refpack_args(out), env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, stderr)
        self.assertIn('positions', stdout)
        manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['workload']['positions'], 6)
        self.assertEqual(manifest['workload']['k'], 4)

    def test_run_report_pass_end_to_end(self):
        out = self.dir / 'run'
        code, stdout, stderr = run_cli(self.run_args(out, ['--config', str(self.config)]),
                                       env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, stdout + stderr)
        for name in ('fidelity.json', 'outcomes.json', 'run.json', 'report.json',
                     'report.html', 'receipt.json'):
            self.assertTrue((out / name).is_file(), name)
        rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        self.assertTrue(rep['verdict']['passed'])
        self.assertEqual(rep['verdict']['smallestQuant'], 'Q4_K_M')
        self.assertEqual(rep['verdict']['passingQuants'], ['Q8_0', 'Q4_K_M'])
        self.assertEqual(rep['noiseFloor']['status'], 'not measured')
        self.assertEqual(rep['model'], 'Fake/LFM3-1.7B')
        self.assertEqual(rep['outcomes']['presets'][0]['perQuant'][0]['regression'], 0)
        html = (out / 'report.html').read_text(encoding='utf-8')
        self.assertIn('<svg', html)
        self.assertNotIn('<script', html)
        rc = json.loads((out / 'receipt.json').read_text(encoding='utf-8'))
        self.assertEqual(rc['format'], 'quantcheck-receipt/1')
        self.assertEqual(len(rc['models']), 3)
        self.assertEqual(rc['engine']['backend'], 'CPU')
        self.assertTrue(any(c['label'] == 'run' for c in rc['commands']))
        self.assertTrue(any(c['label'].startswith('tool: refpack') for c in rc['commands']))
        # verify-receipt re-checks the hashes of the run directory
        code, stdout, stderr = run_cli(['verify-receipt', '--receipt', str(out / 'receipt.json')])
        self.assertEqual(code, 0, stdout + stderr)
        self.assertIn('hashes verified', stdout)

    def test_report_threshold_fail_exit_1(self):
        out = self.dir / 'run'
        code, _, stderr = run_cli(self.run_args(out), env={'FAKE_QC_NOISE': '2.0'})
        self.assertEqual(code, 0, stderr)
        code, stdout, stderr = run_cli(
            ['report', '--run', str(out), '--max-kld', '0.000001',
             '--max-confident-flip-rate', '0.0001', '--max-outcome-regressions', '0',
             '--preset-regressions', 'mini-qa=0'] + self.common())
        self.assertEqual(code, 1, stdout + stderr)
        self.assertIn('FAIL', stdout)
        rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        self.assertFalse(rep['verdict']['passed'])
        self.assertIsNone(rep['verdict']['smallestQuant'])
        kinds = {f['metric'] for f in rep['verdict']['failures']}
        self.assertIn('kld', kinds)
        self.assertTrue(rep['flagged']['confidentFlips'])

    def test_corrupted_refpack_fails_closed(self):
        out = self.dir / 'run'
        code, _, stderr = run_cli(self.run_args(out), env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, stderr)
        data = out / 'refpack' / 'data.npz'
        raw = bytearray(data.read_bytes())
        raw[-1] ^= 0xFF
        data.write_bytes(bytes(raw))
        code, stdout, stderr = run_cli(['report', '--run', str(out), '--config', str(self.config)]
                                       + self.common())
        self.assertEqual(code, 2, stdout + stderr)
        self.assertIn('sha256', stderr)
        self.assertFalse((out / 'report.json').exists())

    def test_missing_model_and_bad_usage_exit_2(self):
        out = self.dir / 'run'
        code, _, stderr = run_cli(
            ['run', '--reference', str(self.dir / 'nope.gguf'), '--quant',
             f'Q4_K_M={self.q4}', '--prompts', str(self.prompts), '--workloads',
             str(self.workload), '--out', str(out)] + self.common())
        self.assertEqual(code, 2)
        self.assertIn('not found', stderr)
        code, _, stderr = run_cli(['run', '--quant', 'Q4_K_M=/no/such/file.gguf',
                                   '--reference', str(self.ref)] + self.common())
        self.assertEqual(code, 2)
        self.assertIn('model not found', stderr)
        code, _, stderr = run_cli(['refpack', '--model', str(self.ref), '--out', str(out),
                                   '--k', '4'] + self.common() +
                                  ['--prompts', str(self.dir / 'missing.json')])
        self.assertEqual(code, 2)
        self.assertIn('prompts file not found', stderr)
        code, _, stderr = run_cli(['run', '--models', str(self.models), '--backend', 'vulkan'])
        self.assertEqual(code, 2)
        code, _, stderr = run_cli(['report', '--run', str(out)] + self.common())
        self.assertEqual(code, 2)
        self.assertIn('no thresholds configured', stderr)
        code, _, stderr = run_cli(['report', '--run', str(out), '--max-kld', '-1'] + self.common())
        self.assertEqual(code, 2)
        badcfg = self.dir / 'bad.toml'
        badcfg.write_text('max_kld = 0.1\nunknown_key = 2\n', encoding='utf-8')
        code, _, stderr = run_cli(['report', '--run', str(out), '--config', str(badcfg)]
                                  + self.common())
        self.assertEqual(code, 2)
        self.assertIn('unknown key', stderr)
        code, _, _ = run_cli(['verify-receipt', '--receipt', str(self.dir / 'nope.json')])
        self.assertEqual(code, 2)
        code, _, _ = run_cli(['frobnicate'])
        self.assertEqual(code, 2)

    def test_verify_receipt_detects_tampered_workload(self):
        out = self.dir / 'run'
        code, _, stderr = run_cli(self.run_args(out, ['--config', str(self.config)]),
                                  env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, stderr)
        receipt_path = out / 'receipt.json'
        tampered = self.workload.read_text(encoding='utf-8').replace('say hi', 'say hello')
        self.workload.write_text(tampered, encoding='utf-8')
        code, stdout, stderr = run_cli(['verify-receipt', '--receipt', str(receipt_path)])
        self.assertEqual(code, 1, stdout + stderr)
        self.assertIn('content sha256 mismatch', stdout)
        self.assertIn('workload mini-qa: sha256 mismatch', stdout)
        self.workload.write_text(json.dumps(
            {'id': 'c1', 'messages': [{'role': 'user', 'content': 'say hi'}], 'max_tokens': 4,
             'check': {'type': 'regex', 'pattern': '^[a-z]+$'}}) + '\n', encoding='utf-8')
        (out / 'refpack' / 'data.npz').write_bytes(b'tampered')
        code, stdout, _ = run_cli(['verify-receipt', '--receipt', str(receipt_path)])
        self.assertEqual(code, 1)
        self.assertIn('sha256 mismatch', stdout)


if __name__ == '__main__':
    unittest.main()

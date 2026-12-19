"""Tests for phase 5a: validating the tool itself (roadmap 6).

No model and no GPU: test/fake_qc_logits.py stands in for build/bin/qc_logits.
  - reference logits from the force pass: the reference scored against its own
    pack gives 0 flips and KLD 0
  - noise floor across CPU thread counts, CPU vs CUDA and gen vs force logits
  - report + receipt wiring of the measured floor (flips and KLD above it)
  - CLI: the `noise` subcommand, --noise-floor on run/report, fail-closed paths

    python -m unittest discover -s test -p "test_*.py"
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

from quantcheck import cli, config, metrics, noise, receipt, refpack, report, scorer  # noqa: E402
from test_cli import FAKE_BIN, MINI_TMPL, TmpDir, write_mini_gguf  # noqa: E402

THRESHOLD = metrics.DEFAULT_MARGIN_THRESHOLD


def _env(**values):
    """Temporarily set environment variables (None removes)."""
    class Ctx:
        def __enter__(self):
            self.old = dict(os.environ)
            for k, v in values.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = str(v)
            return self

        def __exit__(self, *exc):
            os.environ.clear()
            os.environ.update(self.old)
            return False
    return Ctx()


class Base(TmpDir):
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
        self.build = self.dir / 'build'
        self.build.mkdir()
        (self.build / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')
        self.gpu = {'name': 'Fake GPU', 'driver': '1.0'}

    def common(self, **over):
        kw = dict(binary=FAKE_BIN, threads=4, ngl=0, llama_repo=str(ROOT),
                  build_dir=str(self.build), gpu=self.gpu)
        kw.update(over)
        return kw


# ------------------------------------------------------------------ refpack

class TestRefpackForce(Base):
    def test_force_reference_scored_against_itself_is_zero(self):
        pack_dir = self.dir / 'pack'
        with _env(FAKE_QC_FAULT=None):
            manifest = refpack.build_refpack(self.ref, self.prompts, pack_dir, k=4, steps=3,
                                             reference_logits='force', **self.common())
        self.assertEqual(manifest['workload']['referenceLogits'], 'force')
        self.assertTrue((pack_dir / 'force.jsonl').is_file())
        self.assertTrue((pack_dir / 'gen.jsonl').is_file())
        res = scorer.score(pack_dir, self.ref, workdir=self.dir / 'score', **self.common())
        m = res['metrics']
        self.assertEqual(m['flips']['total'], 0)
        self.assertEqual(m['flips']['confident'], 0)
        self.assertEqual(m['kld']['mean'], 0.0)
        self.assertEqual(m['kld']['max'], 0.0)
        self.assertEqual(m['top1Agreement']['agree'], m['top1Agreement']['total'])
        self.assertEqual(m['flips']['refMargins'], [])

    def test_gen_reference_mode_keeps_gen_logits(self):
        pack_dir = self.dir / 'pack-gen'
        manifest = refpack.build_refpack(self.ref, self.prompts, pack_dir, k=4, steps=3,
                                         reference_logits='gen', **self.common())
        self.assertEqual(manifest['workload']['referenceLogits'], 'gen')
        self.assertFalse((pack_dir / 'force.jsonl').exists())
        res = scorer.score(pack_dir, self.ref, workdir=self.dir / 'score-gen', **self.common())
        self.assertEqual(res['metrics']['flips']['total'], 0)

    def test_bad_mode_and_force_mismatch_fail_closed(self):
        with self.assertRaises(refpack.RefpackError) as ctx:
            refpack.build_refpack(self.ref, self.prompts, self.dir / 'p', k=4, steps=3,
                                  reference_logits='bogus', **self.common())
        self.assertIn('reference_logits', str(ctx.exception))
        with _env(FAKE_QC_FAULT='wrong_ref_token'):
            with self.assertRaises(refpack.RefpackError) as ctx:
                refpack.build_refpack(self.ref, self.prompts, self.dir / 'p2', k=4, steps=3,
                                      reference_logits='force', **self.common())
        self.assertIn('tokens differ', str(ctx.exception))


# --------------------------------------------------------------- noise floor

class TestNoiseFloor(Base):
    def _measure(self, out, **kw):
        args = dict(binary=FAKE_BIN, k=4, steps=3, threads_list=(4, 8), include_cuda=False,
                    base_backend='cpu', base_threads=4, llama_repo=str(ROOT),
                    build_dir=str(self.build), gpu=self.gpu)
        args.update(kw)
        return noise.measure(self.ref, self.prompts, out, **args)

    def test_measure_without_rounding_jitter_is_zero(self):
        out = self.dir / 'noise.json'
        with _env(FAKE_QC_ENV_NOISE=None, FAKE_QC_GEN_NOISE=None, FAKE_QC_FAULT=None):
            doc = self._measure(out)
        noise.check_noise_floor(doc)
        self.assertTrue(out.is_file())
        self.assertEqual(doc['format'], 'quantcheck-noise/1')
        self.assertEqual(doc['base'], {'backend': 'cpu', 'threads': 4, 'ngl': 0})
        self.assertTrue(doc['selfCheck']['identical'])
        self.assertEqual(doc['selfCheck']['flips']['total'], 0)
        self.assertEqual(doc['selfCheck']['kld']['mean'], 0.0)
        labels = [c['label'] for c in doc['configs']]
        self.assertEqual(labels, ['gen-vs-force', 'cpu-t4', 'cpu-t8'])
        self.assertEqual(doc['configs'][0]['mode'], 'gen')
        self.assertEqual(doc['floor']['flipMaxMargin'], 0.0)
        self.assertEqual(doc['floor']['kldMeanMax'], 0.0)
        self.assertEqual(doc['floor']['threads'], [4, 8])
        self.assertEqual(doc['floor']['backends'], ['cpu'])
        self.assertEqual(doc['model']['sha256'], refpack.sha256_file(self.ref))
        self.assertEqual(doc['workload']['k'], 4)
        self.assertEqual(doc['engine']['backend'], 'CPU')

    def test_measure_with_jitter_finds_the_floor(self):
        out = self.dir / 'noise.json'
        with _env(FAKE_QC_ENV_NOISE='0.8', FAKE_QC_GEN_NOISE='0.8', FAKE_QC_FAULT=None):
            doc = self._measure(out)
        self.assertTrue(doc['selfCheck']['identical'])
        self.assertEqual(doc['selfCheck']['flips']['total'], 0)
        by_label = {c['label']: c for c in doc['configs']}
        self.assertGreater(by_label['cpu-t8']['flips']['total'], 0)
        self.assertGreater(by_label['gen-vs-force']['flips']['total'], 0)
        self.assertGreater(doc['floor']['flipMaxMargin'], 0.0)
        self.assertGreater(doc['floor']['kldMeanMax'], 0.0)
        self.assertEqual(doc['floor']['flipMaxMargin'],
                         max(c['flips']['maxRefMargin'] for c in doc['configs']))

    def test_cuda_configuration_is_measured(self):
        out = self.dir / 'noise.json'
        with _env(FAKE_QC_ENV_NOISE='0.5', FAKE_QC_GEN_NOISE=None, FAKE_QC_FAULT=None):
            doc = self._measure(out, include_cuda=True)
        labels = [c['label'] for c in doc['configs']]
        self.assertIn('cuda-t4', labels)
        self.assertEqual(doc['floor']['backends'], ['cpu', 'cuda'])
        cuda = next(c for c in doc['configs'] if c['label'] == 'cuda-t4')
        self.assertEqual(cuda['ngl'], 99)
        self.assertEqual(cuda['backend'], 'cuda')

    def test_measure_and_check_fail_closed(self):
        kw = dict(binary=FAKE_BIN, k=4, steps=3, llama_repo=str(ROOT),
                  build_dir=str(self.build), gpu=self.gpu)
        with self.assertRaises(noise.NoiseError) as ctx:
            noise.measure(self.ref, self.prompts, self.dir / 'n.json', base_backend='vulkan', **kw)
        self.assertIn('base backend', str(ctx.exception))
        with self.assertRaises(noise.NoiseError):
            noise.measure(self.dir / 'missing.gguf', self.prompts, self.dir / 'n.json', **kw)
        with self.assertRaises(noise.NoiseError):
            noise.measure(self.ref, self.dir / 'missing.json', self.dir / 'n.json', **kw)
        with _env(FAKE_QC_FAULT='exit1'):
            with self.assertRaises(noise.NoiseError):
                self._measure(self.dir / 'n.json')
        good = _noise_doc()
        noise.check_noise_floor(good)
        for mutate, needle in (
                (lambda d: d.update(format='nope'), 'expected format'),
                (lambda d: d.pop('floor'), 'missing floor'),
                (lambda d: d['floor'].update(flipMaxMargin=-1.0), 'finite number >= 0'),
                (lambda d: d['floor'].update(kldMeanMax='x'), 'finite number >= 0'),
                (lambda d: d.update(configs=[]), 'non-empty list'),
                (lambda d: d['configs'][0].pop('flips'), 'lacks flips')):
            bad = _noise_doc()
            mutate(bad)
            with self.assertRaises(noise.NoiseError, msg=needle) as ctx:
                noise.check_noise_floor(bad)
            self.assertIn(needle, str(ctx.exception))


# ---------------------------------------------------------- report + receipt

def _noise_doc(kld_mean_max=0.0002, flip_max=0.2, model_sha='b' * 64):
    return {
        'format': 'quantcheck-noise/1', 'createdUtc': '2026-01-01T00:00:00Z',
        'model': {'path': 'ref.gguf', 'sha256': model_sha, 'bytes': 1000, 'role': 'reference'},
        'workload': {'promptsFile': 'prompts.json', 'promptsSha256': 'c' * 64, 'promptCount': 1,
                     'steps': 64, 'chat': False, 'k': 8, 'positions': 100, 'promptLabels': ['p0']},
        'base': {'backend': 'CUDA', 'threads': 8, 'ngl': 99},
        'engine': {'llamaCommit': 'a' * 40, 'backend': 'CUDA', 'threads': 8},
        'selfCheck': {'label': 'cuda-t8', 'mode': 'force', 'backend': 'cuda', 'threads': 8, 'ngl': 99,
                      'positions': 100, 'kld': {'mean': 0.0, 'max': 0.0},
                      'top1Agreement': {'agree': 100, 'total': 100, 'rate': 1.0},
                      'flips': {'total': 0, 'nearTie': 0, 'confident': 0, 'maxRefMargin': 0.0},
                      'identical': True},
        'configs': [
            {'label': 'gen-vs-force', 'mode': 'gen', 'backend': 'cuda', 'threads': 8, 'ngl': 99,
             'positions': 100, 'kld': {'mean': kld_mean_max, 'max': 0.001},
             'top1Agreement': {'agree': 99, 'total': 100, 'rate': 0.99},
             'flips': {'total': 1, 'nearTie': 1, 'confident': 0, 'maxRefMargin': flip_max}},
            {'label': 'cpu-t8', 'mode': 'force', 'backend': 'cpu', 'threads': 8, 'ngl': 0,
             'positions': 100, 'kld': {'mean': kld_mean_max / 2, 'max': 0.0005},
             'top1Agreement': {'agree': 100, 'total': 100, 'rate': 1.0},
             'flips': {'total': 0, 'nearTie': 0, 'confident': 0, 'maxRefMargin': 0.0}},
        ],
        'floor': {'kldMeanMax': kld_mean_max, 'kldMaxMax': 0.001, 'flipMaxMargin': flip_max,
                  'confidentFlipRateMax': 0.0, 'marginThreshold': THRESHOLD,
                  'threads': [8], 'backends': ['cpu', 'cuda']},
    }


def _metrics(kld, margins, positions=100):
    conf = [m for m in margins if m >= THRESHOLD]
    near = [m for m in margins if m < THRESHOLD]
    return {
        'positions': positions, 'k': 8, 'marginThreshold': THRESHOLD,
        'top1Agreement': {'agree': positions - len(margins), 'total': positions,
                          'rate': (positions - len(margins)) / positions},
        'kld': {'mean': kld},
        'flips': {'total': len(margins), 'nearTie': len(near), 'confident': len(conf),
                  'confidentRateOfPositions': len(conf) / positions,
                  'refMargins': list(margins)},
        'flipExamples': [{'prompt': 0, 'pos': i + 1, 'refToken': 3, 'quantToken': 4,
                          'refTokenLabel': 3, 'refMargin': m,
                          'class': 'confident' if m >= THRESHOLD else 'near_tie',
                          'refText': 'a', 'quantText': 'b', 'context': 'c'}
                         for i, m in enumerate(margins)],
    }


def _fidelity(quants):
    return {
        'format': 'quantcheck-fidelity/1', 'model': 'Fake/Model', 'repo': 'Fake/Repo',
        'revision': 'rev1', 'llamaCommit': 'a' * 40, 'marginThreshold': THRESHOLD,
        'kldMethod': 'lower bound', 'expectedOrder': list(quants),
        'variants': [{
            'chat': False,
            'referencePack': {'dir': 'packs/ref',
                              'model': {'path': 'ref.gguf', 'sha256': 'b' * 64, 'bytes': 1000},
                              'workload': {'promptsFile': 'prompts.json', 'promptsSha256': 'c' * 64,
                                           'promptLabels': ['p0']},
                              'engine': {'llamaCommit': 'a' * 40, 'buildFlags': {}, 'backend': 'CUDA',
                                         'n_gpu_layers': 99, 'threads': 8, 'threadsBatch': 8,
                                         'device': 'GPU', 'gpu': 'Fake GPU', 'driver': '1.0'},
                              'data': {'sha256': 'd' * 64}},
            'quants': {name: {'quant': {'path': f'{name}.gguf', 'sha256': 'e' * 64, 'bytes': info[1]},
                              'engine': {}, 'metrics': info[0]}
                       for name, info in quants.items()},
        }],
    }


def _outcomes(quants):
    return {
        'format': 'quantcheck-outcomes/1', 'model': 'Fake/Model', 'engine': {},
        'weights': {name: {'path': f'{name}.gguf', 'sha256': 'e' * 64, 'bytes': info[1]}
                    for name, info in quants.items()},
        'presets': [{
            'file': 'workloads/qa.jsonl', 'sha256': 'f' * 64, 'caseCount': 10,
            'promptsSha256': '0' * 64,
            'quants': {name: {'summary': {'cases': 10, 'outcomes': {'unchanged_pass': 10,
                                                                   'unchanged_fail': 0, 'regression': 0,
                                                                   'improvement': 0},
                                          'divergence': {'identical': 5, 'medianFirstPosition': 2}},
                              'regressions': []}
                       for name in quants},
        }],
    }


class TestReportNoiseFloor(TmpDir):
    def setUp(self):
        super().setUp()
        self.quants = {'Q8_0': (_metrics(0.0006, [0.1, 0.8, 2.5]), 2000)}
        self.thresholds = config.parse_config(
            {'max_kld': 0.0005, 'max_confident_flip_rate': 0.015,
             'preset_regressions': {'qa': 2}}, 'test.toml')

    def test_floor_gates_flips_and_kld_above_it(self):
        without = report.build_report(_fidelity(self.quants), _outcomes(self.quants),
                                      self.thresholds)
        self.assertFalse(without['verdict']['passed'])
        self.assertEqual(sorted(f['metric'] for f in without['verdict']['failures']),
                         ['confident_flip_rate', 'kld'])
        self.assertEqual(without['noiseFloor']['status'], 'not measured')
        self.assertNotIn('flipsAboveFloor', without['fidelity']['perQuant'][0])

        floor = _noise_doc(flip_max=0.8)
        with_floor = report.build_report(
            _fidelity(self.quants), _outcomes(self.quants), self.thresholds,
            noise_floor=floor, noise_ref={'file': 'runs/noise.json', 'sha256': '9' * 64})
        v = with_floor['verdict']
        self.assertTrue(v['passed'], v)
        self.assertEqual(v['passingQuants'], ['Q8_0'])
        nf = with_floor['noiseFloor']
        self.assertEqual(nf['status'], 'measured')
        self.assertEqual(nf['flipMaxMargin'], 0.8)
        self.assertEqual(nf['kldMeanMax'], 0.0002)
        self.assertEqual(nf['source'], 'runs/noise.json')
        self.assertEqual(nf['sha256'], '9' * 64)
        self.assertEqual([c['label'] for c in nf['configs']], ['gen-vs-force', 'cpu-t8'])
        q = with_floor['fidelity']['perQuant'][0]
        self.assertNotIn('flipMargins', q)
        self.assertEqual(q['flipsAboveFloor'], 1)          # only margin 2.5 > 0.8
        self.assertAlmostEqual(q['confidentFlipRateAboveFloor'], 0.01)
        self.assertAlmostEqual(q['kldMeanAboveFloor'], 0.0004)
        self.assertEqual(q['confidentFlips'], 2)           # raw: 0.8 and 2.5
        self.assertAlmostEqual(with_floor['fidelity']['effectiveMarginThreshold'], 0.8)
        # flagged flips are only those above the floor (margin 2.5)
        flagged = with_floor['flagged']['confidentFlips']
        self.assertEqual([e['refMargin'] for e in flagged], [2.5])
        html = report.report_with_html(with_floor, None)
        self.assertIn('measured', html)
        self.assertIn('gen-vs-force', html)
        self.assertIn('above floor', html)
        self.assertNotIn('<script', html)

    def test_floor_above_threshold_raises_the_effective_margin(self):
        quants = {'Q8_0': (_metrics(0.0006, [0.5, 2.5]), 2000)}
        floor = _noise_doc(flip_max=0.8)
        rep = report.build_report(_fidelity(quants), _outcomes(quants), self.thresholds,
                                  noise_floor=floor)
        q = rep['fidelity']['perQuant'][0]
        self.assertEqual(q['flipsAboveFloor'], 1)          # 0.5 is inside the noise floor
        self.assertAlmostEqual(rep['fidelity']['effectiveMarginThreshold'], 0.8)
        self.assertTrue(rep['verdict']['passed'])

    def test_bad_noise_floor_fails_closed(self):
        bad = _noise_doc()
        bad['format'] = 'nope'
        with self.assertRaises(report.ReportError) as ctx:
            report.build_report(_fidelity(self.quants), _outcomes(self.quants), self.thresholds,
                                noise_floor=bad)
        self.assertIn('noise floor', str(ctx.exception))
        with self.assertRaises(report.ReportError):
            report.build_report(_fidelity(self.quants), _outcomes(self.quants), self.thresholds,
                                noise_floor={'format': 'quantcheck-noise/1'})


class TestTemplateGate(TmpDir):
    def test_config_key_and_report_gate(self):
        cfg = config.parse_config({'require_template_match': True}, 't.toml')
        self.assertTrue(cfg['requireTemplateMatch'])
        self.assertTrue(config.has_thresholds(cfg))
        self.assertTrue(config.merge_config(cfg)['requireTemplateMatch'])
        self.assertFalse(config.has_thresholds(config.default_config()))
        with self.assertRaises(config.ConfigError) as ctx:
            config.parse_config({'require_template_match': 'yes'}, 't.toml')
        self.assertIn('must be true or false', str(ctx.exception))
        quants = {'Q8_0': (_metrics(0.0001, []), 2000)}
        fid = _fidelity(quants)
        fid['variants'][0]['quants']['Q8_0']['chatTemplate'] = {
            'sha256': '1' * 64, 'referenceSha256': '2' * 64, 'matches': False}
        rep = report.build_report(fid, _outcomes(quants), cfg)
        self.assertFalse(rep['verdict']['passed'])
        self.assertEqual([f['metric'] for f in rep['verdict']['failures']], ['chat_template_mismatch'])
        self.assertEqual(rep['verdict']['failures'][0]['value'], '1' * 16)
        self.assertFalse(rep['fidelity']['perQuant'][0]['chatTemplate']['matches'])
        # without require_template_match the mismatch is reported but not gated
        fid2 = _fidelity(quants)
        fid2['variants'][0]['quants']['Q8_0']['chatTemplate'] = {
            'sha256': '1' * 64, 'referenceSha256': '2' * 64, 'matches': False}
        rep2 = report.build_report(fid2, _outcomes(quants),
                                   config.parse_config({'max_kld': 0.02}, 't.toml'))
        self.assertTrue(rep2['verdict']['passed'])
        # matching templates pass the gate
        fid3 = _fidelity(quants)
        fid3['variants'][0]['quants']['Q8_0']['chatTemplate'] = {
            'sha256': '2' * 64, 'referenceSha256': '2' * 64, 'matches': True}
        self.assertTrue(report.build_report(fid3, _outcomes(quants), cfg)['verdict']['passed'])


class TestReceiptNoiseFloor(TmpDir):
    def setUp(self):
        super().setUp()
        self.quants = {'Q8_0': (_metrics(0.0006, [2.5]), 2000)}
        self.fid = _fidelity(self.quants)
        self.out = _outcomes(self.quants)
        model = self.dir / 'm.gguf'
        model.write_bytes(b'weights')
        qfile = self.dir / 'Q8_0.gguf'
        qfile.write_bytes(b'quant')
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
        self.fid['variants'][0]['quants']['Q8_0']['quant'] = {
            'path': str(qfile), 'sha256': receipt.sha256_file(qfile), 'bytes': qfile.stat().st_size}
        self.fid['variants'][0]['referencePack']['dir'] = str(pack)
        self.fid['variants'][0]['referencePack']['model'] = {
            'path': str(model), 'sha256': receipt.sha256_file(model), 'bytes': model.stat().st_size}
        self.fid['variants'][0]['referencePack']['data'] = {
            'sha256': receipt.sha256_file(pack / 'data.npz')}
        self.fid['variants'][0]['referencePack']['workload']['promptsFile'] = str(wl)
        self.out['presets'][0]['file'] = str(wl)
        self.out['presets'][0]['sha256'] = receipt.workloads.load_workload(wl)['sha256']
        self.out['weights'] = {}
        self.binp = self.dir / 'tool.bin'
        self.binp.write_bytes(b'binary')
        self.model_sha = self.fid['variants'][0]['referencePack']['model']['sha256']
        self.noise_file = self.dir / 'noise.json'
        self.noise_doc = _noise_doc(model_sha=self.model_sha)
        self.noise_file.write_text(json.dumps(self.noise_doc), encoding='utf-8')

    def test_receipt_carries_and_verifies_the_floor(self):
        doc = receipt.build_receipt(self.fid, self.out, binary=[str(self.binp)], commands=[],
                                    root=self.dir, nvcc='no-such-nvcc',
                                    noise_floor=self.noise_doc,
                                    noise_floor_path=str(self.noise_file))
        nf = doc['noiseFloor']
        self.assertEqual(nf['status'], 'measured')
        self.assertEqual(nf['file'], self.noise_file.as_posix())
        self.assertEqual(nf['sha256'], receipt.sha256_file(self.noise_file))
        self.assertEqual(nf['modelSha256'], self.model_sha)
        self.assertEqual(nf['flipMaxMargin'], 0.2)
        self.assertEqual(nf['base'], {'backend': 'CUDA', 'threads': 8, 'ngl': 99})
        rpath = self.dir / 'receipt.json'
        rpath.write_text(json.dumps(doc), encoding='utf-8')
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertTrue(res['ok'], res['failures'])
        self.noise_file.write_text(json.dumps(_noise_doc(model_sha=self.model_sha, flip_max=0.9)),
                                   encoding='utf-8')
        res = receipt.verify_receipt(rpath, root=self.dir)
        self.assertFalse(res['ok'])
        self.assertEqual([f['what'] for f in res['failures']], ['noise floor'])
        self.assertEqual(res['failures'][0]['reason'], 'sha256 mismatch')

    def test_receipt_without_floor_and_fail_closed(self):
        doc = receipt.build_receipt(self.fid, self.out, binary=[str(self.binp)], commands=[],
                                    root=self.dir, nvcc='no-such-nvcc')
        self.assertEqual(doc['noiseFloor'], {'status': 'not measured'})
        with self.assertRaises(receipt.ReceiptError) as ctx:
            receipt.build_receipt(self.fid, self.out, binary=[str(self.binp)], commands=[],
                                  root=self.dir, nvcc='no-such-nvcc',
                                  noise_floor=_noise_doc(model_sha='f' * 64))
        self.assertIn('different model', str(ctx.exception))
        with self.assertRaises(receipt.ReceiptError):
            receipt.build_receipt(self.fid, self.out, binary=[str(self.binp)], commands=[],
                                  root=self.dir, nvcc='no-such-nvcc',
                                  noise_floor=self.noise_doc,
                                  noise_floor_path=str(self.dir / 'missing.json'))
        with self.assertRaises(receipt.ReceiptError):
            receipt.build_receipt(self.fid, self.out, binary=[str(self.binp)], commands=[],
                                  root=self.dir, nvcc='no-such-nvcc', noise_floor={'format': 'x'})


# ----------------------------------------------------------------------- CLI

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


class TestCliValidation(Base):
    def setUp(self):
        super().setUp()
        self.workload = self.dir / 'mini-qa.jsonl'
        cases = [
            {'id': 'c1', 'messages': [{'role': 'user', 'content': 'say hi'}], 'max_tokens': 4,
             'check': {'type': 'regex', 'pattern': '^[a-z]+$'}},
            {'id': 'c2', 'prompt': 'raw prompt', 'max_tokens': 3,
             'check': {'type': 'regex', 'pattern': '^[a-z]+$'}},
        ]
        self.workload.write_text('\n'.join(json.dumps(c) for c in cases) + '\n', encoding='utf-8')
        self.models = self.dir / 'models.json'
        self.models.write_text(json.dumps({
            'model': 'Fake/LFM3-1.7B', 'repo': 'Fake/LFM3-1.7B-GGUF', 'revision': 'rev1',
            'quants': {'BF16': {'path': self.ref.as_posix()}, 'Q4_K_M': {'path': self.q4.as_posix()},
                       'Q8_0': {'path': self.q8.as_posix()}}}), encoding='utf-8')
        self.config = self.dir / 'quantcheck.toml'
        self.config.write_text('max_kld = 0.02\nmax_confident_flip_rate = 0.01\n'
                               'max_outcome_regressions = 1\n', encoding='utf-8')

    def common(self):
        return ['--backend', 'cpu', '--threads', '4', '--llama-repo', str(ROOT),
                '--build-dir', str(self.build)] + ['--bin'] + FAKE_BIN[:1] + ['--bin', FAKE_BIN[1]]

    def noise_args(self, out, extra=()):
        return ['noise', '--model', str(self.ref), '--prompts', str(self.prompts), '--out', str(out),
                '--k', '4', '--steps', '3', '--threads-list', '4,8', '--base-backend', 'cpu',
                '--base-threads', '4', '--no-cuda'] + self.common() + list(extra)

    def run_args(self, out, extra=()):
        return ['run', '--models', str(self.models), '--quants', 'Q8_0,Q4_K_M',
                '--prompts', str(self.prompts), '--workloads', str(self.workload),
                '--out', str(out), '--k', '4', '--steps', '3', '--gen-k', '4'] + \
            self.common() + list(extra)

    def test_noise_subcommand(self):
        out = self.dir / 'noise.json'
        code, stdout, stderr = run_cli(self.noise_args(out),
                                       env={'FAKE_QC_ENV_NOISE': '0.3', 'FAKE_QC_GEN_NOISE': '0.3'})
        self.assertEqual(code, 0, stdout + stderr)
        self.assertIn('noise floor', stdout)
        self.assertIn('identical=True', stdout)
        doc = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual(doc['format'], 'quantcheck-noise/1')
        self.assertGreater(doc['floor']['flipMaxMargin'], 0.0)
        self.assertEqual(doc['model']['sha256'], refpack.sha256_file(self.ref))

    def test_run_report_and_receipt_with_noise_floor(self):
        noise_path = self.dir / 'noise.json'
        code, stdout, stderr = run_cli(self.noise_args(noise_path), env={'FAKE_QC_ENV_NOISE': '0'})
        self.assertEqual(code, 0, stdout + stderr)
        out = self.dir / 'run'
        code, stdout, stderr = run_cli(
            self.run_args(out, ['--config', str(self.config), '--noise-floor', str(noise_path)]),
            env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, stdout + stderr)
        rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(rep['noiseFloor']['status'], 'measured')
        self.assertEqual(rep['noiseFloor']['source'], noise_path.as_posix())
        self.assertEqual(rep['noiseFloor']['sha256'], refpack.sha256_file(noise_path))
        self.assertTrue(rep['verdict']['passed'])
        for q in rep['fidelity']['perQuant']:
            self.assertIn('flipsAboveFloor', q)
            self.assertIn('kldMeanAboveFloor', q)
        rc = json.loads((out / 'receipt.json').read_text(encoding='utf-8'))
        self.assertEqual(rc['noiseFloor']['status'], 'measured')
        self.assertEqual(rc['noiseFloor']['file'], noise_path.as_posix())
        run_meta = json.loads((out / 'run.json').read_text(encoding='utf-8'))
        self.assertEqual(run_meta['noiseFloor'], str(noise_path))
        self.assertTrue(any('--noise-floor' in c.get('command', '') for c in rc['commands']))
        code, stdout, stderr = run_cli(['verify-receipt', '--receipt', str(out / 'receipt.json')])
        self.assertEqual(code, 0, stdout + stderr)
        # report subcommand also takes the floor and reproduces the same verdict
        out2 = self.dir / 'run2'
        code, stdout, stderr = run_cli(
            ['report', '--run', str(out), '--config', str(self.config),
             '--noise-floor', str(noise_path), '--out', str(out2 / 'report.json'),
             '--html', str(out2 / 'report.html'), '--receipt', str(out2 / 'receipt.json')]
            + self.common())
        self.assertEqual(code, 0, stdout + stderr)
        rep2 = json.loads((out2 / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(rep2['noiseFloor']['status'], 'measured')
        html = (out2 / 'report.html').read_text(encoding='utf-8')
        self.assertIn('above floor', html)
        self.assertNotIn('<script', html)

    def test_wrong_chat_template_is_flagged(self):
        bad = self.dir / 'LFM3-1.7B-Q8_0-wrongtpl.gguf'
        write_mini_gguf(bad, template=MINI_TMPL + '{# deliberately wrong template #}')
        cfg = self.dir / 'tpl.toml'
        cfg.write_text('require_template_match = true\n', encoding='utf-8')
        out = self.dir / 'run-tpl'
        code, stdout, stderr = run_cli(
            ['run', '--reference', str(self.ref), '--quant', f'Q8_0={bad}',
             '--prompts', str(self.prompts), '--workloads', str(self.workload),
             '--out', str(out), '--k', '4', '--steps', '3', '--gen-k', '4',
             '--config', str(cfg)] + self.common(), env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 1, stdout + stderr)
        self.assertIn('chat_template_mismatch', stdout)
        rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual([f['metric'] for f in rep['verdict']['failures']], ['chat_template_mismatch'])
        fid = json.loads((out / 'fidelity.json').read_text(encoding='utf-8'))
        tmpl = fid['variants'][0]['quants']['Q8_0']['chatTemplate']
        self.assertFalse(tmpl['matches'])
        self.assertEqual(len(tmpl['sha256']), 64)
        # a matching template passes the same gate
        out2 = self.dir / 'run-tpl-ok'
        code, stdout, stderr = run_cli(
            ['run', '--reference', str(self.ref), '--quant', f'Q8_0={self.q8}',
             '--prompts', str(self.prompts), '--workloads', str(self.workload),
             '--out', str(out2), '--k', '4', '--steps', '3', '--gen-k', '4',
             '--config', str(cfg)] + self.common(), env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, stdout + stderr)

    def test_noise_floor_fail_closed(self):
        code, _, stderr = run_cli(self.noise_args(self.dir / 'n.json', ['--threads-list', '4,x']),
                                  env={'FAKE_QC_ENV_NOISE': '0'})
        self.assertEqual(code, 2)
        code, _, stderr = run_cli(['noise', '--model', str(self.dir / 'nope.gguf'), '--out',
                                   str(self.dir / 'n.json')] + self.common())
        self.assertEqual(code, 2)
        self.assertIn('model not found', stderr)
        out = self.dir / 'run'
        code, _, stderr = run_cli(self.run_args(out, ['--noise-floor',
                                                      str(self.dir / 'missing.json')]),
                                  env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 2)
        self.assertIn('cannot read noise floor', stderr)
        bad = self.dir / 'bad-noise.json'
        bad.write_text(json.dumps({'format': 'nope'}), encoding='utf-8')
        code, _, stderr = run_cli(self.run_args(out, ['--noise-floor', str(bad)]),
                                  env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 2)
        self.assertIn('noise floor', stderr)
        code, _, stderr = run_cli(['report', '--run', str(out), '--config', str(self.config),
                                   '--noise-floor', str(bad)] + self.common())
        self.assertEqual(code, 2)
        self.assertIn('noise floor', stderr)


if __name__ == '__main__':
    unittest.main()

"""Unit tests for quantcheck/export_web.py: browser export, golden fixtures, fail-closed paths.

No real models: the fake qc_logits (test/fake_qc_logits.py) builds the reference
pack, the four device columns and the raw free-generation outputs; the workload
cases use a regex check the fake output satisfies.
"""
import base64
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))
sys.path.insert(0, str(ROOT / 'tools'))

from quantcheck import checks, cli, export_web, metrics, outcomes, refpack, scorer  # noqa: E402
import gguf_download as dl  # noqa: E402

FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]
GPU = {'name': 'Fake GPU', 'driver': '1.0'}
K = 4
STEPS = 3
PROMPTS = ['alpha beta', 'gamma delta epsilon']
VOCAB = [f'<t{i}>' for i in range(64)]
CHECK = {'type': 'regex', 'pattern': '^[a-z]+$'}
QUANTS = ('Q4_K_M', 'QAD-Q4_0', 'Q3_K_M')


def decode_ids(b64):
    out, n, shift = [], 0, 0
    for byte in base64.b64decode(b64):
        n |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
        else:
            out.append(n)
            n, shift = 0, 0
    return out


def decode_f32(b64):
    raw = base64.b64decode(b64)
    return list(struct.unpack(f'<{len(raw) // 4}f', raw))


def decode_i16(b64):
    raw = base64.b64decode(b64)
    return list(struct.unpack(f'<{len(raw) // 2}h', raw))


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1), encoding='utf-8')


def write_mini_gguf(path, tokens):
    """Minimal valid GGUF carrying only a token table (detok.load_vocab reads it)."""
    def s(x):
        b = x.encode('utf-8')
        return struct.pack('<Q', len(b)) + b

    kvs = [('tokenizer.ggml.tokens', 9, struct.pack('<IQ', 8, len(tokens)) +
            b''.join(s(t) for t in tokens))]
    out = struct.pack('<IIQQ', 0x46554747, 3, 0, len(kvs))
    for key, vtype, val in kvs:
        out += s(key) + struct.pack('<I', vtype) + val
    Path(path).write_bytes(out)


class ExportWebTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.build = self.dir / 'build'
        self.build.mkdir()
        (self.build / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')
        self.bf16 = self.dir / 'LFM3-BF16.gguf'
        write_mini_gguf(self.bf16, VOCAB)
        self.quant_paths = {}
        for q in QUANTS:
            p = self.dir / f'LFM3-{q}.gguf'
            p.write_bytes(f'fake {q} weights'.encode())
            self.quant_paths[q] = p
        self.prompts = self.dir / 'prompts.json'
        self.prompts.write_text(json.dumps({'prompts': PROMPTS}), encoding='utf-8')
        self.pack = self.dir / 'refpack'
        common = dict(binary=FAKE_BIN, llama_repo=str(ROOT), build_dir=self.build, gpu=GPU)
        refpack.build_refpack(self.bf16, self.prompts, self.pack, k=K, steps=STEPS, threads=2,
                              ngl=0, **common)
        self.run = self.dir / 'run'
        self.forces = {}
        for quant, backend in export_web.COLUMNS:
            work = self.run / 'work' / f'score-{quant}-{backend}'
            scorer.score(self.pack, self.quant_paths[quant], workdir=work, threads=2,
                         ngl=99 if backend == 'cuda' else 0, **common)
            self.forces[(quant, backend)] = work / scorer.FORCE_RAW_FILE
        self.models = self.dir / 'models.json'
        write_json(self.models, {
            'model': 'Fake/LFM3', 'repo': 'Fake/LFM3-GGUF', 'revision': 'rev1', 'llamaCommit': 'abc',
            'quants': {q: {'quant': q, 'file': f'LFM3-{q}.gguf', 'path': str(p), 'bytes': p.stat().st_size,
                           'sha256': refpack.sha256_file(p), 'source': 'Fake/LFM3-GGUF',
                           'revision': 'rev1'} for q, p in self.quant_paths.items()}})
        self.config = self.dir / 'quantcheck.toml'
        self.config.write_text('margin_threshold = 0.7\nmax_kld = 0.02\n'
                               'max_confident_flip_rate = 0.005\nmax_outcome_regressions = 0\n'
                               '[preset_regressions]\njson-extract = 0\n', encoding='utf-8')
        self.workload = self.dir / 'workloads' / 'json-extract.jsonl'
        self.workload.parent.mkdir(parents=True)
        cases = [{'id': 'case-json', 'max_tokens': 3, 'check': CHECK},
                 {'id': 'case-tool', 'max_tokens': 3, 'check': CHECK}]
        self.workload.write_text('\n'.join(json.dumps(c) for c in cases) + '\n', encoding='utf-8')
        prepared = [{'id': c['id'], 'kind': 'raw', 'promptText': f'prompt for {c["id"]}',
                     'maxTokens': c['max_tokens'], 'check': c['check']} for c in cases]
        ref_gen = outcomes.generate(self.bf16, prepared, self.run / 'work' / 'gen-json-extract-BF16',
                                    binary=FAKE_BIN, k=K, threads=2, ngl=0)
        ref_rows = outcomes.evaluate_cases(prepared, ref_gen)
        quants = {}
        for quant in ('Q4_K_M', 'Q3_K_M'):
            q_gen = outcomes.generate(self.quant_paths[quant], prepared,
                                      self.run / 'work' / f'gen-json-extract-{quant}',
                                      binary=FAKE_BIN, k=K, threads=2, ngl=0)
            cmp = outcomes.compare(prepared, ref_gen, q_gen)
            quants[quant] = {'cases': [
                {'id': r['id'], 'class': r['class'], 'firstDivergence': r['firstDivergence']['position'],
                 'kind': r['firstDivergence']['kind'], 'refMargin': r['refMargin']}
                for r in cmp['cases']]}
        write_json(self.run / 'outcomes.json', {
            'format': 'quantcheck-outcomes/1', 'llamaCommit': 'abc', 'presets': [{
                'file': 'workloads/json-extract.jsonl', 'sha256': 'wlsha', 'caseCount': len(cases),
                'promptsSha256': ref_gen['promptsSha256'],
                'reference': {'cases': [{'id': r['id'], 'passed': r['passed'], 'reason': r['reason']}
                                        for r in ref_rows]},
                'quants': quants}]})
        self.case_ids = (('json-extract', 'case-json'), ('json-extract', 'case-tool'))

    def tearDown(self):
        self.tmp.cleanup()

    def _export(self, out='webcheck.json', **kw):
        args = dict(refpack_dir=self.pack, models_path=self.models, config_path=self.config,
                    run_dir=self.run, workloads=[str(self.workload)], forces=dict(self.forces),
                    out_path=self.dir / out, vocab=VOCAB, case_ids=self.case_ids, gpu=GPU)
        args.update(kw)
        return export_web.export_web(**args)

    def _golden(self, cases, out='golden.json'):
        return export_web.build_golden(refpack_dir=self.pack, forces=self.forces,
                                       config_path=self.config, cases=cases,
                                       out_path=self.dir / out)

    # ------------------------------------------------------------ export

    def test_export_structure_and_arrays(self):
        doc = self._export()
        self.assertEqual(doc['format'], export_web.WEBCHECK_FORMAT)
        self.assertEqual(doc['runtime']['route'], 'A')
        self.assertIn('3ad7ce876d3272d4b3496ad7dd06da5e7e334f2c', doc['runtime']['runtimeUrl'])
        self.assertEqual(doc['runtime']['browserQuants'], ['QAD-Q4_0', 'Q4_K_M'])
        manifest, data = refpack.load_refpack(self.pack)
        prov = doc['provenance']['refpack']
        self.assertEqual(prov['weightsSha256'], manifest['model']['sha256'])
        self.assertEqual(prov['dataSha256'], manifest['data']['sha256'])
        self.assertEqual(prov['promptsSha256'], manifest['workload']['promptsSha256'])
        self.assertEqual(prov['manifestSha256'],
                         refpack.sha256_file(self.pack / refpack.MANIFEST_FILE))
        self.assertEqual(prov['llamaCommit'], manifest['engine']['llamaCommit'])
        self.assertEqual(prov['gpu'], 'Fake GPU')
        self.assertEqual(doc['thresholds']['marginThreshold'], 0.7)
        self.assertEqual(doc['thresholds']['maxKld'], 0.02)
        self.assertEqual(doc['thresholds']['maxOutcomeRegressions']['presets'], {'json-extract': 0})
        self.assertTrue(doc['thresholds']['requireTemplateMatch'] is False)
        self.assertEqual(doc['scoring']['k'], K)
        self.assertEqual(doc['scoring']['positions'], len(PROMPTS) * STEPS)
        self.assertFalse(doc['scoring']['chatTemplateApplied'])
        self.assertTrue(doc['scoring']['bosIncluded'])

        self.assertEqual([p['label'] for p in doc['prompts']], ['p0', 'p1'])
        for pi, prompt in enumerate(doc['prompts']):
            rows = data['prompt_index'] == pi
            want_ids = [int(t) for t in data['prompt_tokens'][
                int(data['prompt_offsets'][pi]):int(data['prompt_offsets'][pi + 1])]]
            self.assertEqual(prompt['promptIds'], want_ids)
            self.assertEqual(prompt['refTokens'], [int(t) for t in data['token'][rows]])
            self.assertEqual(len(prompt['refTokenText']), STEPS)
            self.assertEqual(decode_ids(prompt['positions']['topkIds']),
                             [int(x) for x in data['topk_ids'][rows].reshape(-1)])
            got_lps = decode_f32(prompt['positions']['topkLogprobs'])
            want_lps = [float(x) for x in data['topk_logprobs'][rows].reshape(-1)]
            for a, b in zip(got_lps, want_lps):
                self.assertAlmostEqual(a, b, places=5)
            self.assertEqual(len(decode_f32(prompt['positions']['lse'])), STEPS)
            self.assertEqual(len(decode_f32(prompt['positions']['margin'])), STEPS)

        self.assertEqual(sorted(doc['devices']), ['Q4_K_M', 'QAD-Q4_0'])
        for quant in ('Q4_K_M', 'QAD-Q4_0'):
            self.assertEqual(sorted(doc['devices'][quant]), ['cpu', 'cuda'])
            for backend, col in doc['devices'][quant].items():
                self.assertEqual(col['engine']['backend'], 'CUDA' if backend == 'cuda' else 'CPU')
                self.assertEqual(col['engine']['nGpuLayers'], 99 if backend == 'cuda' else 0)
                self.assertEqual(col['engine']['llamaCommit'], manifest['engine']['llamaCommit'])
                self.assertEqual(col['quant']['sha256'], refpack.sha256_file(self.quant_paths[quant]))
                n = len(PROMPTS) * STEPS
                self.assertEqual(len(col['top1']), n)
                self.assertEqual(len(col['flip']), n)
                self.assertEqual(len(decode_ids(col['topkIds'])), n * K)
                self.assertEqual(len(decode_i16(col['topkLogprobs'])), n * K)
                self.assertEqual(len(decode_f32(col['kld'])), n)
                self.assertTrue(set(col['flip']) <= {'0', '1', '2'})
                ref_top1 = [int(x) for x in data['topk_ids'][:, 0]]
                for i in range(n):
                    if col['top1'][i] == ref_top1[i]:
                        self.assertEqual(col['flip'][i], '0')
                    else:
                        want = '1' if data['margin'][i] < 0.7 else '2'
                        self.assertEqual(col['flip'][i], want)
                s = col['summary']
                self.assertEqual(s['positions'], n)
                self.assertEqual(s['top1Agreement']['agree'],
                                 sum(1 for i in range(n) if col['top1'][i] == ref_top1[i]))
                self.assertEqual(s['flips']['total'], sum(1 for c in col['flip'] if c != '0'))
                self.assertEqual(s['flips']['nearTie'], col['flip'].count('1'))
                self.assertEqual(s['flips']['confident'], col['flip'].count('2'))

        ref_ids = set(int(t) for t in data['token'])
        ref_ids.update(int(x) for x in data['topk_ids'][:, 0])
        for col in doc['devices'].values():
            for c in col.values():
                ref_ids.update(c['top1'])
        self.assertTrue(set(int(k) for k in doc['tokenText']) >= ref_ids)

        self.assertEqual(len(doc['cases']), 2)
        for case in doc['cases']:
            self.assertEqual(case['check'], checks.validate_spec(CHECK))
            self.assertEqual(case['maxTokens'], 3)
            self.assertTrue(case['ref']['passed'])
            self.assertTrue(case['ref']['text'])
            self.assertEqual(sorted(case['quants']), ['Q3_K_M', 'Q4_K_M'])
            for quant, q in case['quants'].items():
                self.assertEqual(q['class'], 'unchanged_pass')
                self.assertTrue(q['passed'])
                self.assertEqual(q['answer'], outcomes.answer_text(q['text']))
            self.assertEqual(case['promptText'], ''.join(VOCAB[t] for t in case['promptIds']))

    def test_size_budget_fails_closed(self):
        original = export_web.MAX_WEBCHECK_BYTES
        export_web.MAX_WEBCHECK_BYTES = 200
        try:
            with self.assertRaises(export_web.ExportError) as ctx:
                self._export(out='too-big.json')
            self.assertIn('budget', str(ctx.exception))
            self.assertFalse((self.dir / 'too-big.json').exists())
        finally:
            export_web.MAX_WEBCHECK_BYTES = original

    def test_refpack_hash_mismatch_fails_closed(self):
        data_file = self.pack / refpack.DATA_FILE
        data_file.write_bytes(data_file.read_bytes() + b'x')
        with self.assertRaises(export_web.ExportError) as ctx:
            self._export()
        self.assertIn('sha256', str(ctx.exception))

    def test_manifest_hash_mismatch_fails_closed(self):
        mpath = self.pack / refpack.MANIFEST_FILE
        manifest = json.loads(mpath.read_text(encoding='utf-8'))
        manifest['data']['sha256'] = '0' * 64
        mpath.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaises(export_web.ExportError) as ctx:
            self._export()
        self.assertIn('does not match manifest', str(ctx.exception))

    def test_missing_column_fails_closed(self):
        forces = dict(self.forces)
        del forces[('QAD-Q4_0', 'cpu')]
        with self.assertRaises(export_web.ExportError) as ctx:
            self._export(forces=forces)
        self.assertIn('QAD-Q4_0:cpu', str(ctx.exception))

    def test_force_token_mismatch_fails_closed(self):
        path = self.forces[('Q4_K_M', 'cuda')]
        lines = path.read_text(encoding='utf-8').splitlines()
        for i, line in enumerate(lines):
            obj = json.loads(line)
            if obj['type'] == 'pos':
                obj['token'] = (obj['token'] + 1) % 64
                lines[i] = json.dumps(obj)
                break
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        with self.assertRaises(export_web.ExportError) as ctx:
            self._export()
        self.assertIn('tokens differ', str(ctx.exception))

    def test_recorded_class_mismatch_fails_closed(self):
        path = self.run / 'outcomes.json'
        doc = json.loads(path.read_text(encoding='utf-8'))
        doc['presets'][0]['quants']['Q4_K_M']['cases'][0]['class'] = 'regression'
        write_json(path, doc)
        with self.assertRaises(export_web.ExportError) as ctx:
            self._export()
        self.assertIn('class', str(ctx.exception))

    # ------------------------------------------------------------ encodings

    def test_encoders_roundtrip_and_limits(self):
        ids = [0, 1, 127, 128, 16383, 16384, 128000]
        self.assertEqual(decode_ids(export_web.encode_ids(ids)), ids)
        lps = [0.0, -0.001, -1.2345, -20.266]
        got = decode_i16(export_web.encode_logprobs_i16(lps))
        for a, b in zip(got, lps):
            self.assertAlmostEqual(a / export_web.LOGPROB_SCALE, b, places=3)
        self.assertEqual(decode_f32(export_web.encode_f32([0.5, -2.25])), [0.5, -2.25])
        with self.assertRaises(export_web.ExportError):
            export_web.encode_ids([-1])
        with self.assertRaises(export_web.ExportError):
            export_web.encode_logprobs_i16([-40.0])
        with self.assertRaises(export_web.ExportError):
            export_web.encode_logprobs_i16([float('nan')])
        with self.assertRaises(export_web.ExportError):
            export_web.encode_f32([float('inf')])

    # ------------------------------------------------------------ golden

    def test_golden_fixtures(self):
        doc = self._export()
        golden = self._golden(doc['cases'])
        self.assertEqual(golden['format'], export_web.GOLDEN_FORMAT)
        self.assertEqual(golden['kldMethod'], metrics.KLD_METHOD)
        self.assertIn('relative', golden['floatTolerance'])
        self.assertTrue(golden['flipClass']['cases'])
        for c in golden['flipClass']['cases']:
            self.assertEqual(c['expected'], metrics.flip_class(c['refMargin'], c['threshold']))
        self.assertTrue(any(c['name'].startswith('synthetic') for c in golden['positionKld']['cases']))
        self.assertTrue(any(c['name'].startswith('real') for c in golden['positionKld']['cases']))
        for c in golden['positionKld']['cases']:
            self.assertEqual(c['expected'],
                             metrics.position_kld(c['refIds'], c['refLogprobs'],
                                                  c['quantIds'], c['quantLogprobs']))
        agg = golden['aggregate']['cases']
        self.assertEqual(len(agg), 2)
        syn = agg[0]
        again = metrics.compute(syn['ref'], syn['quant'], margin_threshold=syn['marginThreshold'],
                                prompt_labels=syn['promptLabels'])
        self.assertEqual(json.loads(json.dumps(again)), syn['expected'])
        real = agg[1]
        self.assertEqual(real['expected']['positions'], min(8, STEPS))
        self.assertEqual(real['expected']['k'], K)
        names = [c['name'] for c in golden['checks']['cases']]
        self.assertIn('json valid', names)
        self.assertIn('tool call reordered arguments', names)
        self.assertGreaterEqual(len(names), 13)
        self.assertFalse(any(n.startswith('live ') for n in names))  # regex cases are not exported
        for c in golden['checks']['cases']:
            self.assertEqual(c['expected'], checks.evaluate(c['spec'], c['output']))
        kinds = {c['spec']['type'] for c in golden['checks']['cases']}
        self.assertEqual(kinds, {'json_schema', 'tool_call'})

    # ------------------------------------------------------------ CLI

    def test_cli_export_web(self):
        out = self.dir / 'cli' / 'webcheck.json'
        golden = self.dir / 'cli' / 'golden.json'
        rc = cli.main(['export-web', '--run', str(self.run), '--refpack', str(self.pack),
                       '--models', str(self.models), '--config', str(self.config),
                       '--workloads', str(self.workload),
                       '--cases', 'json-extract:case-json', 'json-extract:case-tool',
                       '--out', str(out), '--golden', str(golden)])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.read_text(encoding='utf-8'))['format'],
                         export_web.WEBCHECK_FORMAT)
        self.assertEqual(json.loads(golden.read_text(encoding='utf-8'))['format'],
                         export_web.GOLDEN_FORMAT)

    def test_cli_bad_force_and_missing_column(self):
        out = self.dir / 'cli' / 'x.json'
        rc = cli.main(['export-web', '--run', str(self.run), '--models', str(self.models),
                       '--config', str(self.config), '--workloads', str(self.workload),
                       '--force', 'Q4_K_M=path.jsonl', '--out', str(out), '--golden', str(out)])
        self.assertEqual(rc, 2)
        rc = cli.main(['export-web', '--run', str(self.run), '--models', str(self.models),
                       '--config', str(self.config), '--workloads', str(self.workload),
                       '--force', f'Q4_K_M:cuda={self.dir / "missing.jsonl"}', '--out', str(out),
                       '--golden', str(out)])
        self.assertEqual(rc, 2)
        self.assertFalse(out.exists())

    def test_manifest_has_qad_quant(self):
        self.assertIn('QAD-Q4_0', dl.ALL_QUANTS)
        self.assertEqual(dl.quant_file('QAD-Q4_0'), 'LFM3-1.7B-QAD-Q4_0.gguf')


if __name__ == '__main__':
    unittest.main()

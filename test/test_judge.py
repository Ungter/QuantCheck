"""Tests for reference-judged quant answers: quantcheck/judge.py, config, report gate.

    python -X utf8 -m unittest discover -s test -p "test_judge.py"
"""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import test_cli as tc  # noqa: E402
from quantcheck import config, events, judge, outputs, replay, report  # noqa: E402
from quantcheck.tui import state as tstate  # noqa: E402

FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]
VOCAB = ['<pad>', 'a', 'b', 'c', 'd']


def row(ref_lp, rank, ids, lps):
    return {'refLogprob': ref_lp, 'refRank': rank, 'topkIds': ids, 'topkLogprobs': lps}


class TestClassify(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(judge.classify(0.5, 2), 'ok')
        self.assertEqual(judge.classify(0.1, 2), 'ok')             # >= unusual_ratio
        self.assertEqual(judge.classify(0.0999, 2), 'unusual')
        self.assertEqual(judge.classify(0.01, 2), 'unusual')       # >= implausible_ratio
        self.assertEqual(judge.classify(0.0099, 2), 'implausible')
        self.assertEqual(judge.classify(0.0001, 1), 'ok')          # rank 1 is always ok
        self.assertEqual(judge.classify(0.05, 2, unusual_ratio=0.2, implausible_ratio=0.04),
                         'unusual')
        self.assertEqual(judge.classify(0.05, 2, unusual_ratio=0.2, implausible_ratio=0.06),
                         'implausible')
        for bad in ((float('nan'), 2), (-0.1, 2), (True, 2), (0.5, 0), (0.5, True)):
            with self.assertRaises(judge.JudgeError):
                judge.classify(*bad)
        with self.assertRaises(judge.JudgeError):
            judge.classify(0.5, 2, unusual_ratio=0.01, implausible_ratio=0.1)
        with self.assertRaises(judge.JudgeError):
            judge.classify(0.5, 2, unusual_ratio=0.0)

    def test_judge_one_counts_acceptance_and_nll(self):
        rows = [
            row(-0.2, 1, [1, 2, 3], [-0.2, -1.0, -3.0]),             # ok (top-1)
            row(math.log(0.05), 3, [3, 4, 2], [0.0, -1.0, math.log(0.05)]),   # unusual
            row(-6.0, 4, [1, 2, 4], [0.0, -1.0, -2.0]),              # implausible
        ]
        tokens = [1, 2, 3]
        qlps = [-0.5, -1.0, -3.0]
        j = judge.judge_one(rows, tokens, qlps, vocab=VOCAB)
        toks = j['tokens']
        self.assertEqual([t['class'] for t in toks], ['ok', 'unusual', 'implausible'])
        self.assertEqual([t['text'] for t in toks], ['a', 'b', 'c'])
        self.assertAlmostEqual(toks[0]['ratio'], 1.0)
        self.assertAlmostEqual(toks[1]['ratio'], 0.05, places=6)
        self.assertAlmostEqual(toks[2]['ratio'], math.exp(-6.0), places=9)
        self.assertNotIn('alternatives', toks[0])
        self.assertEqual([a['text'] for a in toks[1]['alternatives']], ['c', 'd', 'b'])
        self.assertEqual(toks[1]['alternatives'][0]['logprob'], 0.0)
        self.assertEqual([a['text'] for a in toks[2]['alternatives']], ['a', 'b', 'd'])
        s = j['summary']
        self.assertEqual((s['tokens'], s['ok'], s['unusual'], s['implausible']), (3, 1, 1, 1))
        self.assertAlmostEqual(s['implausibleRate'], 1 / 3)
        expect_acc = (1.0 + math.exp(math.log(0.05) + 1.0) + math.exp(-3.0)) / 3
        self.assertAlmostEqual(s['acceptance'], expect_acc, places=9)
        self.assertAlmostEqual(s['refNll'], (0.2 - math.log(0.05) + 6.0) / 3, places=9)

    def test_judge_one_fails_closed(self):
        good = [row(-0.2, 1, [1], [-0.2])]
        with self.assertRaises(judge.JudgeError):
            judge.judge_one(good, [1], [-0.2, -0.3], vocab=VOCAB)     # misaligned quant lps
        with self.assertRaises(judge.JudgeError):
            judge.judge_one([], [], [], vocab=VOCAB)                  # no tokens
        with self.assertRaises(judge.JudgeError):
            judge.judge_one([row(-0.2, 1, [1], [-5.0])], [1], [-0.2], vocab=VOCAB)
        with self.assertRaises(judge.JudgeError):
            judge.judge_one([row(float('nan'), 1, [1], [0.0])], [1], [-0.2], vocab=VOCAB)
        with self.assertRaises(judge.JudgeError):
            judge.judge_one([row(-0.2, 1, [1], [-0.2])], [1], [float('-inf')], vocab=VOCAB)
        self.assertEqual(judge.judge_one(good, [1], [-0.2])['tokens'][0]['text'], '')

    def test_aggregate(self):
        a = {'tokens': 4, 'ok': 2, 'unusual': 1, 'implausible': 1,
             'implausibleRate': 0.25, 'acceptance': 0.5, 'refNll': 2.0}
        b = {'tokens': 6, 'ok': 6, 'unusual': 0, 'implausible': 0,
             'implausibleRate': 0.0, 'acceptance': 1.0, 'refNll': 1.0}
        agg = judge.aggregate([{'tokens': [], 'summary': a}, b])
        self.assertEqual((agg['tokens'], agg['ok'], agg['unusual'], agg['implausible']),
                         (10, 8, 1, 1))
        self.assertAlmostEqual(agg['implausibleRate'], 0.1)
        self.assertAlmostEqual(agg['acceptance'], 0.8)
        self.assertAlmostEqual(agg['refNll'], 1.4)
        self.assertIsNone(judge.aggregate([]))
        with self.assertRaises(judge.JudgeError):
            judge.aggregate([dict(a, tokens=9)])
        with self.assertRaises(judge.JudgeError):
            judge.aggregate([{'tokens': 1}])

    def test_event_fields_caps(self):
        n = events.JUDGE_TEXT_CAP + 5
        toks = [{'text': 'x', 'refLogprob': -5.0, 'refRank': 2, 'ratio': 0.001, 'class': 'implausible',
                 'alternatives': [{'text': 'a', 'logprob': -0.1}]} for _ in range(n)]
        summary = {'tokens': n, 'ok': 0, 'unusual': 0, 'implausible': n,
                   'implausibleRate': 1.0, 'acceptance': 0.1, 'refNll': 5.0}
        fields = judge.event_fields({'tokens': toks, 'summary': summary}, backend='cpu',
                                    quant='Q4', kind='prompt', prompt=0, id='p0')
        self.assertEqual(len(fields['texts']), events.JUDGE_TEXT_CAP)
        self.assertEqual(len(fields['classes']), events.JUDGE_TEXT_CAP)
        self.assertEqual(len(fields['flags']), events.JUDGE_FLAG_CAP)
        self.assertTrue(fields['truncated'])
        self.assertEqual(fields['flags'][0]['index'], 0)
        self.assertEqual(fields['summary']['tokens'], n)
        em = events.Emitter()
        ev = em.emit('judgement', **fields)
        self.assertEqual(ev['type'], 'judgement')


class TestJudgeEventValidation(unittest.TestCase):
    def sample(self):
        return {'backend': 'cpu', 'quant': 'Q4', 'kind': 'case', 'prompt': None, 'preset': 'qa',
                'id': 'c1', 'texts': ['a', 'b'], 'classes': ['ok', 'unusual'],
                'flags': [{'index': 1, 'refLogprob': -3.0, 'ratio': 0.04,
                           'alternatives': [{'text': 'a', 'logprob': -0.1}]}],
                'summary': {'tokens': 2, 'ok': 1, 'unusual': 1, 'implausible': 0,
                            'implausibleRate': 0.0, 'acceptance': 0.9, 'refNll': 1.5},
                'truncated': False}

    def test_valid_and_bad(self):
        em = events.Emitter()
        self.assertEqual(em.emit('judgement', **self.sample())['kind'], 'case')
        bad = [
            dict(self.sample(), classes=['ok']),
            dict(self.sample(), classes=['ok', 'weird']),
            dict(self.sample(), kind='other'),
            dict(self.sample(), flags=[dict(self.sample()['flags'][0], index=5)]),
            dict(self.sample(), flags=[dict(self.sample()['flags'][0], ratio=-1)]),
            dict(self.sample(), summary=dict(self.sample()['summary'], tokens=3)),
            dict(self.sample(), summary=dict(self.sample()['summary'], acceptance=2.0)),
            dict(self.sample(), texts=['a'] * (events.JUDGE_TEXT_CAP + 1),
                 classes=['ok'] * (events.JUDGE_TEXT_CAP + 1)),
            dict(self.sample(), truncated='no'),
            dict(self.sample(), extra=1),
        ]
        for fields in bad:
            with self.assertRaises(events.EventError):
                em.emit('judgement', **fields)


class TestJudgeFailClosed(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-judge-')
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.items = [{'prompt': 0, 'id': 'p0', 'promptIds': [1, 2, 3], 'tokens': [4, 5],
                       'quantLogprobs': [-0.5, -0.7]}]

    def run_judge(self, items=None, fault=None, **kw):
        old = os.environ.get('FAKE_QC_FAULT')
        if fault is not None:
            os.environ['FAKE_QC_FAULT'] = fault
        try:
            return judge.judge(self.dir / 'BF16.gguf', items or self.items, self.dir / 'w',
                               binary=FAKE_BIN, k=4, threads=4, ngl=0, **kw)
        finally:
            if fault is not None:
                if old is None:
                    os.environ.pop('FAKE_QC_FAULT', None)
                else:
                    os.environ['FAKE_QC_FAULT'] = old

    def test_build_force_prompts_rejects_empty(self):
        with self.assertRaises(judge.JudgeError):
            judge.build_force_prompts([{'promptIds': [], 'tokens': [1]}])
        with self.assertRaises(judge.JudgeError):
            judge.build_force_prompts([{'promptIds': [1], 'tokens': []}])

    def test_misaligned_outputs_fail_closed(self):
        for fault, needle in (('wrong_ref_token', 'answer token'),
                              ('short_ref_pos', 'positions'),
                              ('wrong_prompt_ids', 'prompt ids'),
                              ('missing_ref_fields', 'ref_logprob')):
            with self.assertRaises(judge.JudgeError, msg=fault) as ctx:
                self.run_judge(fault=fault)
            self.assertIn(needle, str(ctx.exception), fault)

    def test_bad_items_fail_closed(self):
        with self.assertRaises(judge.JudgeError):
            self.run_judge(items=[dict(self.items[0], quantLogprobs=[-0.5])])
        with self.assertRaises(judge.JudgeError):
            self.run_judge(items=[dict(self.items[0], tokens=[])])
        with self.assertRaises(judge.JudgeError):
            self.run_judge(items=[dict(self.items[0], promptIds=[])])
        with self.assertRaises(judge.JudgeError):
            judge.judge(self.dir / 'BF16.gguf', [], self.dir / 'w', binary=FAKE_BIN,
                        kind='other')

    def test_ok_run_returns_judgement(self):
        got = self.run_judge()
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]['summary']['tokens'], 2)
        self.assertEqual(len(got[0]['tokens']), 2)


class TestJudgeConfig(unittest.TestCase):
    def test_defaults_and_parse(self):
        cfg = config.default_config()
        self.assertEqual((cfg['judgeUnusualRatio'], cfg['judgeImplausibleRatio']), (0.1, 0.01))
        self.assertIsNone(cfg['maxImplausibleRate'])
        self.assertFalse(config.has_thresholds(cfg))
        cfg = config.parse_config({'judge_unusual_ratio': 0.2, 'judge_implausible_ratio': 0.05,
                                   'max_implausible_rate': 0.03}, 't.toml')
        self.assertEqual((cfg['judgeUnusualRatio'], cfg['judgeImplausibleRatio'],
                          cfg['maxImplausibleRate']), (0.2, 0.05, 0.03))
        self.assertTrue(config.has_thresholds(cfg))       # max_implausible_rate is a gate
        merged = config.merge_config(cfg, max_implausible_rate=0.5)
        self.assertEqual(merged['maxImplausibleRate'], 0.5)
        self.assertEqual(merged['judgeUnusualRatio'], 0.2)
        self.assertEqual(cfg['maxImplausibleRate'], 0.03)

    def test_bad_values_fail_closed(self):
        bad = [
            {'judge_unusual_ratio': 0.0}, {'judge_unusual_ratio': 1.5},
            {'judge_implausible_ratio': 0.0}, {'judge_implausible_ratio': 2},
            {'judge_unusual_ratio': 0.05, 'judge_implausible_ratio': 0.1},
            {'judge_unusual_ratio': 'high'}, {'max_implausible_rate': -0.1},
            {'max_implausible_rate': 1.5}, {'max_implausible_rate': 'none'},
        ]
        for obj in bad:
            with self.assertRaises(config.ConfigError, msg=str(obj)):
                config.parse_config(obj, 'bad.toml')
        with self.assertRaises(config.ConfigError):
            config.merge_config(config.default_config(), max_implausible_rate=2.0)

    def test_repo_quantcheck_toml_documents_judge_keys(self):
        cfg = config.load_config(ROOT / 'quantcheck.toml')
        self.assertEqual((cfg['judgeUnusualRatio'], cfg['judgeImplausibleRatio']), (0.1, 0.01))
        self.assertIsNone(cfg['maxImplausibleRate'])


def judgement_summary(rate, tokens=100, n=0):
    imp = round(rate * tokens)
    return {'tokens': tokens, 'ok': tokens - imp - n, 'unusual': n, 'implausible': imp,
            'implausibleRate': imp / tokens, 'acceptance': 0.9, 'refNll': 1.5}


class TestReportGate(unittest.TestCase):
    def setUp(self):
        self.quants = {'Q8_0': ((0.001, 0, 1), 2000), 'Q4_K_M': ((0.001, 0, 1), 1000)}
        self.outcomes = tc._outcomes(self.quants, {})

    def fidelity(self, judgements):
        fid = tc._fidelity(self.quants)
        for name, j in judgements.items():
            fid['variants'][0]['quants'][name]['judgement'] = j
        return fid

    def test_implausible_rate_gate(self):
        fid = self.fidelity({'Q8_0': judgement_summary(0.01), 'Q4_K_M': judgement_summary(0.2, n=5)})
        thr = config.parse_config({'max_kld': 0.1, 'max_implausible_rate': 0.05}, 't.toml')
        rep = report.build_report(fid, self.outcomes, thr)
        self.assertEqual(rep['verdict']['passingQuants'], ['Q8_0'])
        fails = [f for f in rep['verdict']['failures'] if f['metric'] == 'implausible_rate']
        self.assertEqual(len(fails), 1)
        self.assertEqual((fails[0]['quant'], fails[0]['value'], fails[0]['threshold']),
                         ('Q4_K_M', 0.2, 0.05))
        per = {q['quant']: q for q in rep['fidelity']['perQuant']}
        self.assertEqual(per['Q4_K_M']['implausibleRate'], 0.2)
        self.assertEqual(per['Q8_0']['judgement']['tokens'], 100)
        html = report.report_with_html(rep)
        self.assertIn('implausible tokens', html)
        self.assertIn('20/100 (20.00%)', html)
        # without the threshold nothing is gated on implausible tokens
        rep2 = report.build_report(fid, self.outcomes, config.parse_config({'max_kld': 0.1}, 't'))
        self.assertNotIn('implausible_rate', [f['metric'] for f in rep2['verdict']['failures']])

    def test_missing_judgement_fails_closed_when_gated(self):
        fid = self.fidelity({'Q8_0': judgement_summary(0.0)})
        thr = config.parse_config({'max_implausible_rate': 0.05}, 't.toml')
        rep = report.build_report(fid, self.outcomes, thr)
        fails = [f for f in rep['verdict']['failures'] if f['metric'] == 'implausible_rate']
        self.assertEqual([(f['quant'], f['value']) for f in fails], [('Q4_K_M', None)])


class TestJudgeStateAndOutputs(unittest.TestCase):
    def start(self):
        return {'type': 'run_start', 'seq': 0, 't': 0.0, 'format': events.EVENTS_FORMAT,
                'models': {}, 'reference': 'BF16', 'quants': ['Q8_0'], 'backends': ['cpu'],
                'thresholds': {}, 'provenance': {}, 'out': None}

    def event(self, seq, **kw):
        fields = {'backend': 'cpu', 'quant': 'Q8_0', 'kind': 'prompt', 'prompt': 0, 'preset': None,
                  'id': 'p0', 'texts': ['a', 'b'], 'classes': ['ok', 'implausible'],
                  'flags': [{'index': 1, 'refLogprob': -5.0, 'ratio': 0.002, 'alternatives': []}],
                  'summary': {'tokens': 2, 'ok': 1, 'unusual': 0, 'implausible': 1,
                              'implausibleRate': 0.5, 'acceptance': 0.5, 'refNll': 2.5},
                  'truncated': False}
        fields.update(kw)
        return events.validate_event(dict(fields, type='judgement', seq=seq, t=float(seq)))

    def test_state_api(self):
        st = tstate.RunState()
        st.apply(self.start())
        self.assertFalse(st.has_judgements)
        self.assertIsNone(st.judgement_for(('Q8_0', 'cpu'), 'prompt', 0))
        self.assertIsNone(st.judgement_summary(('Q8_0', 'cpu')))
        st.apply(self.event(1))
        st.apply(self.event(2, kind='case', prompt=None, preset='qa', id='c1',
                            texts=['c'], classes=['unusual'],
                            flags=[{'index': 0, 'refLogprob': -2.0, 'ratio': 0.04,
                                    'alternatives': []}],
                            summary={'tokens': 1, 'ok': 0, 'unusual': 1, 'implausible': 0,
                                     'implausibleRate': 0.0, 'acceptance': 1.0, 'refNll': 2.0}))
        key = ('Q8_0', 'cpu')
        self.assertTrue(st.has_judgements)
        got = st.judgement_for(key, 'prompt', 0)
        self.assertEqual(set(got), {'texts', 'classes', 'flags', 'summary', 'truncated'})
        self.assertEqual(got['classes'], ['ok', 'implausible'])
        case = st.judgement_for(key, 'case', ['qa', 'c1'])
        self.assertEqual(case['summary']['unusual'], 1)
        self.assertIsNone(st.judgement_for(key, 'prompt', 1))
        agg = st.judgement_summary(key)
        self.assertEqual((agg['tokens'], agg['implausible'], agg['unusual']), (3, 1, 1))
        self.assertAlmostEqual(agg['implausibleRate'], 1 / 3)
        self.assertAlmostEqual(agg['acceptance'], (0.5 * 2 + 1.0 * 1) / 3)

    def test_outputs_judgement_helper(self):
        j = {'tokens': [], 'summary': {'tokens': 0}}
        doc = {'format': outputs.OUTPUTS_FORMAT,
               'prompts': [{'index': 0, 'quants': {'Q8_0': {'judgement': j}}}],
               'cases': [{'preset': 'qa', 'id': 'c1', 'quants': {'Q8_0': {'judgement': j}}}]}
        self.assertIs(outputs.judgement(doc, 'prompt', 0, 'Q8_0'), j)
        self.assertIs(outputs.judgement(doc, 'case', ('qa', 'c1'), 'Q8_0'), j)
        self.assertIsNone(outputs.judgement(doc, 'prompt', 1, 'Q8_0'))
        self.assertIsNone(outputs.judgement(doc, 'case', ('qa', 'c2'), 'Q8_0'))
        self.assertIsNone(outputs.judgement(doc, 'prompt', 0, 'Q4'))
        self.assertIsNone(outputs.judgement(doc, 'nope', 0, 'Q8_0'))
        self.assertIsNone(outputs.judgement(None, 'prompt', 0, 'Q8_0'))
        bad = {'prompts': [{'index': 0, 'quants': {'Q8_0': {'judgement': 'x'}}}]}
        self.assertIsNone(outputs.judgement(bad, 'prompt', 0, 'Q8_0'))

    def test_old_recording_without_judgements_replays(self):
        fixture = ROOT / 'test' / 'fixtures' / 'tui' / 'events.jsonl'
        evs = replay.load_events(fixture)
        old = [dict(e) for e in evs if e['type'] != 'judgement']
        for i, e in enumerate(old):
            e['seq'] = i
        replay.check_sequence(old)
        st = tstate.RunState()
        for e in old:
            st.apply(e)
        self.assertFalse(st.has_judgements)
        self.assertIsNone(st.judgement_summary(('Q8_0', 'cuda')))


class TestJudgeEndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-judge-e2e-')
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.ref = self.dir / 'LFM3-1.7B-BF16.gguf'
        self.q8 = self.dir / 'LFM3-1.7B-Q8_0.gguf'
        tc.write_mini_gguf(self.ref)
        tc.write_mini_gguf(self.q8, pad=4096)
        self.prompts = self.dir / 'prompts.json'
        self.prompts.write_text(json.dumps({'prompts': [
            {'id': 'p0', 'prompt': 'hello world'}, {'id': 'p1', 'prompt': 'second prompt'}]}),
            encoding='utf-8')
        self.workload = self.dir / 'mini-qa.jsonl'
        cases = [
            {'id': 'c1', 'messages': [{'role': 'user', 'content': 'say hi'}], 'max_tokens': 3,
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
            'quants': {'BF16': {'path': self.ref.as_posix()},
                       'Q8_0': {'path': self.q8.as_posix()}}}), encoding='utf-8')
        self.config = self.dir / 'quantcheck.toml'
        self.config.write_text('max_kld = 0.5\nmax_implausible_rate = 0.9\n'
                               'judge_unusual_ratio = 0.1\njudge_implausible_ratio = 0.01\n',
                               encoding='utf-8')

    def run_cli(self, out, noise='0'):
        argv = ['run', '--models', str(self.models), '--quants', 'Q8_0',
                '--prompts', str(self.prompts), '--workloads', str(self.workload),
                '--out', str(out), '--k', '4', '--steps', '3', '--gen-k', '4',
                '--config', str(self.config), '--backend', 'cpu', '--threads', '4',
                '--llama-repo', str(ROOT), '--build-dir', str(self.build),
                '--bin', FAKE_BIN[0], '--bin', FAKE_BIN[1]]
        return tc.run_cli(argv, env={'FAKE_QC_NOISE': noise})

    def test_run_writes_judgements_events_and_report(self):
        out = self.dir / 'run'
        code, stdout, stderr = self.run_cli(out)
        self.assertEqual(code, 0, stdout + stderr)
        evs = replay.load_events(out / events.EVENTS_FILE)
        judgments = [e for e in evs if e['type'] == 'judgement']
        self.assertEqual(sorted((j['kind'], j['prompt'], j['preset'], j['id']) for j in judgments),
                         [('case', None, 'mini-qa', 'c1'), ('case', None, 'mini-qa', 'c2'),
                          ('prompt', 0, None, 'p0'), ('prompt', 1, None, 'p1')])
        for j in judgments:
            self.assertEqual(j['quant'], 'Q8_0')
            self.assertEqual(j['summary']['ok'], j['summary']['tokens'])   # quant == reference
            self.assertEqual(j['flags'], [])
            self.assertAlmostEqual(j['summary']['acceptance'], 1.0, places=6)
            self.assertGreater(j['summary']['refNll'], 0.0)
        stages = [(e['stage'], e['status']) for e in evs
                  if e['type'] == 'stage' and e['stage'] == 'judge']
        self.assertEqual([s for s in stages if s[1] != 'progress'],
                         [('judge', 'start'), ('judge', 'done')] * 2)
        self.assertTrue(any(s[1] == 'progress' for s in stages))
        fid = json.loads((out / 'fidelity.json').read_text(encoding='utf-8'))
        agg = fid['variants'][0]['quants']['Q8_0']['judgement']
        self.assertEqual(agg['tokens'], sum(j['summary']['tokens'] for j in judgments[:2]))
        self.assertEqual(agg['implausible'], 0)
        self.assertAlmostEqual(agg['acceptance'], 1.0, places=6)
        out_doc = json.loads((out / 'outcomes.json').read_text(encoding='utf-8'))
        occ = out_doc['presets'][0]['quants']['Q8_0']['judgement']
        self.assertEqual(occ['tokens'], sum(j['summary']['tokens'] for j in judgments[2:]))
        doc = outputs.load_outputs(out)
        jp = outputs.judgement(doc, 'prompt', 0, 'Q8_0')
        self.assertEqual(set(jp), {'tokens', 'summary'})
        self.assertEqual(jp['summary'], judgments[0]['summary'])
        self.assertEqual(jp['tokens'][0]['class'], 'ok')
        self.assertEqual(outputs.judgement(doc, 'case', ('mini-qa', 'c1'), 'Q8_0')['summary'],
                         judgments[2]['summary'])
        rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        self.assertTrue(rep['verdict']['passed'])
        self.assertEqual(rep['thresholds']['maxImplausibleRate'], 0.9)
        per = rep['fidelity']['perQuant'][0]
        self.assertEqual(per['implausibleRate'], 0.0)
        html = (out / 'report.html').read_text(encoding='utf-8')
        self.assertIn('implausible tokens', html)
        self.assertIn(f"0/{agg['tokens']} (0.00%)", html)
        # the state API folds the recorded events
        st = tstate.RunState()
        for e in evs:
            st.apply(e)
        self.assertTrue(st.has_judgements)
        self.assertEqual(st.judgement_for(('Q8_0', 'cpu'), 'prompt', 0)['classes'],
                         ['ok'] * len(st.judgement_for(('Q8_0', 'cpu'), 'prompt', 0)['texts']))
        self.assertIsNotNone(st.judgement_for(('Q8_0', 'cpu'), 'case', ('mini-qa', 'c2')))
        self.assertEqual(st.judgement_summary(('Q8_0', 'cpu'))['tokens'], agg['tokens'] + occ['tokens'])

    def test_noisy_quant_flags_non_ok_tokens(self):
        out = self.dir / 'noisy'
        code, stdout, stderr = self.run_cli(out, noise='2.5')
        self.assertIn(code, (0, 1), stdout + stderr)
        evs = replay.load_events(out / events.EVENTS_FILE)
        judgments = [e for e in evs if e['type'] == 'judgement']
        classes = [c for j in judgments for c in j['classes']]
        self.assertIn('implausible', classes)
        self.assertTrue(any(c == 'unusual' for c in classes))
        for j in judgments:
            self.assertTrue(all(j['classes'][f['index']] != 'ok' for f in j['flags']))
            non_ok = [i for i, c in enumerate(j['classes']) if c != 'ok']
            self.assertEqual([f['index'] for f in j['flags']], non_ok[:events.JUDGE_FLAG_CAP])
            self.assertEqual(j['summary']['implausible'], j['classes'].count('implausible'))
            self.assertLessEqual(j['summary']['acceptance'], 1.0)
        self.assertTrue(any(j['summary']['acceptance'] < 1.0 for j in judgments))
        doc = outputs.load_outputs(out)
        seen = 0
        for entry, kind, ident in [(p, 'prompt', p['index']) for p in doc['prompts']] + \
                [(c, 'case', (c['preset'], c['id'])) for c in doc['cases']]:
            jp = outputs.judgement(doc, kind, ident, 'Q8_0')
            self.assertEqual(len(jp['tokens']), jp['summary']['tokens'])
            for t in jp['tokens']:
                if t['class'] != 'ok':
                    seen += 1
                    self.assertTrue(1 <= len(t['alternatives']) <= 3)
                    self.assertLess(t['ratio'], 0.1)
                    self.assertTrue(all(a['logprob'] <= 1e-6 for a in t['alternatives']))
                else:
                    self.assertNotIn('alternatives', t)
                    self.assertGreaterEqual(t['ratio'], 0.1)
        self.assertGreater(seen, 0)
        self.assertTrue(os.path.isfile(out / 'report.json'))


if __name__ == '__main__':
    unittest.main()

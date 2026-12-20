"""Tests for full output storage: outputs.json, generation events, state.generations_for.

    python -X utf8 -m unittest discover -s test -p "test_*.py"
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

import test_cli as tc  # noqa: E402  (mini GGUF writer and in-process CLI runner)
from quantcheck import events, outputs, replay  # noqa: E402
from quantcheck.tui import state as tstate  # noqa: E402

FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]
LONG = 220


def generation_event(seq, prompt, **kw):
    ev = {'type': 'generation', 'seq': seq, 't': float(seq), 'backend': 'cpu', 'quant': 'Q8_0',
          'prompt': prompt, 'label': f'p{prompt}', 'promptText': 'Q?', 'refText': 'r' * 10,
          'quantText': 'q' * 10, 'firstDivergence': None, 'truncated': False}
    ev.update(kw)
    return ev


class TestGenerationState(unittest.TestCase):
    def test_generations_for_and_has_generations(self):
        st = tstate.RunState()
        self.assertFalse(st.has_generations)
        start = {'type': 'run_start', 'seq': 0, 't': 0.0, 'format': events.EVENTS_FORMAT,
                 'models': {'BF16': {'path': 'm.gguf'}}, 'reference': 'BF16', 'quants': ['Q8_0'],
                 'backends': ['cpu'], 'thresholds': {}, 'provenance': {}, 'out': None}
        st.apply(start)
        self.assertFalse(st.has_generations)
        self.assertEqual(st.generations_for(('Q8_0', 'cpu')), [])
        # out of order on purpose: generations_for sorts by prompt
        st.apply(generation_event(1, 1, firstDivergence=3, truncated=True))
        st.apply(generation_event(2, 0, quantText='q' * 40))
        self.assertTrue(st.has_generations)
        got = st.generations_for(('Q8_0', 'cpu'))
        self.assertEqual([g['prompt'] for g in got], [0, 1])
        self.assertEqual(set(got[0]), {'prompt', 'label', 'promptText', 'refText', 'quantText',
                                       'firstDivergence', 'truncated'})
        self.assertEqual(got[0]['quantText'], 'q' * 40)
        self.assertEqual((got[1]['firstDivergence'], got[1]['truncated']), (3, True))
        self.assertEqual(st.generations_for(('Q4_K_M', 'cpu')), [])

    def test_generation_stage_marks_the_row(self):
        st = tstate.RunState()
        st.apply({'type': 'run_start', 'seq': 0, 't': 0.0, 'format': events.EVENTS_FORMAT,
                  'models': {}, 'reference': 'BF16', 'quants': ['Q8_0'], 'backends': ['cpu'],
                  'thresholds': {}, 'provenance': {}, 'out': None})
        st.apply({'type': 'stage', 'seq': 1, 't': 0.0, 'stage': 'generation', 'status': 'start',
                  'backend': 'cpu', 'quant': 'Q8_0', 'preset': None, 'done': 0, 'total': 2,
                  'elapsed': None})
        self.assertEqual(st.rows[('Q8_0', 'cpu')].stage, 'generation')


class TestOutputsHelpers(unittest.TestCase):
    def doc(self):
        return {'format': outputs.OUTPUTS_FORMAT, 'prompts': [
            {'index': 0, 'id': 'p0', 'prompt': 'Q?', 'reference': {'text': 'ref', 'tokens': [1]},
             'quants': {'Q8_0': {'text': 'q8', 'tokens': [2], 'firstDivergence': 0}}}],
            'cases': [
            {'preset': 'qa', 'id': 'c1', 'reference': {'text': 'r', 'tokens': [1]},
             'quants': {'Q8_0': {'text': 'q', 'tokens': [2], 'firstDivergence': 0}}}]}

    def test_lookups(self):
        doc = self.doc()
        self.assertEqual(outputs.full_prompt_texts(doc, 0, 'Q8_0'), ('ref', 'q8'))
        self.assertIsNone(outputs.full_prompt_texts(doc, 1, 'Q8_0'))
        self.assertIsNone(outputs.full_prompt_texts(doc, 0, 'Q4_K_M'))
        self.assertEqual(outputs.full_case_texts(doc, 'qa', 'c1', 'Q8_0'), ('r', 'q'))
        self.assertIsNone(outputs.full_case_texts(doc, 'qa', 'c2', 'Q8_0'))
        self.assertIsNone(outputs.full_case_texts(None, 'qa', 'c1', 'Q8_0'))

    def test_load_outputs_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertIsNone(outputs.load_outputs(d))            # missing: silent
            (d / outputs.OUTPUTS_FILE).write_text('{not json', encoding='utf-8')
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                self.assertIsNone(outputs.load_outputs(d))
            self.assertIn('unreadable outputs file', buf.getvalue())
            (d / outputs.OUTPUTS_FILE).write_text(json.dumps({'format': 'other/1'}), encoding='utf-8')
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                self.assertIsNone(outputs.load_outputs(d))
            self.assertIn("unsupported outputs format 'other/1'", buf.getvalue())
            (d / outputs.OUTPUTS_FILE).write_text(json.dumps(self.doc()), encoding='utf-8')
            self.assertEqual(outputs.load_outputs(d), self.doc())


class TestOutputsFromRun(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-outputs-')
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.ref = self.dir / 'LFM3-1.7B-BF16.gguf'
        self.q8 = self.dir / 'LFM3-1.7B-Q8_0.gguf'
        tc.write_mini_gguf(self.ref)
        tc.write_mini_gguf(self.q8, pad=4096)
        self.prompts = self.dir / 'prompts.json'
        self.prompts.write_text(json.dumps({'prompts': [{'id': 'p0', 'prompt': 'hello world'}]}),
                                encoding='utf-8')
        self.workload = self.dir / 'mini-qa.jsonl'
        cases = [{'id': 'c1', 'prompt': 'raw prompt', 'max_tokens': LONG,
                  'check': {'type': 'regex', 'pattern': '^[a-z]+$'}}]
        self.workload.write_text('\n'.join(json.dumps(c) for c in cases) + '\n', encoding='utf-8')
        self.build = self.dir / 'build'
        self.build.mkdir()
        (self.build / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')
        self.models = self.dir / 'models.json'
        self.models.write_text(json.dumps({
            'model': 'Fake/LFM3-1.7B', 'repo': 'Fake/LFM3-1.7B-GGUF', 'revision': 'rev1',
            'quants': {'BF16': {'path': self.ref.as_posix()}, 'Q8_0': {'path': self.q8.as_posix()}}}),
            encoding='utf-8')

    def test_run_writes_full_outputs_beyond_the_event_clip(self):
        out = self.dir / 'run'
        argv = ['run', '--models', str(self.models), '--quants', 'Q8_0',
                '--prompts', str(self.prompts), '--workloads', str(self.workload),
                '--out', str(out), '--k', '4', '--steps', str(LONG), '--gen-k', '4',
                '--backend', 'cpu', '--threads', '4', '--llama-repo', str(ROOT),
                '--build-dir', str(self.build), '--bin', FAKE_BIN[0], '--bin', FAKE_BIN[1]]
        code, stdout, stderr = tc.run_cli(argv, env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, stdout + stderr)
        evs = replay.load_events(out / events.EVENTS_FILE)
        gens = [e for e in evs if e['type'] == 'generation']
        self.assertEqual(len(gens), 1)
        g = gens[0]
        self.assertEqual((g['prompt'], g['label'], g['firstDivergence'], g['truncated']),
                         (0, 'p0', None, False))
        self.assertEqual(len(g['refText']), LONG)
        self.assertEqual(len(g['quantText']), LONG)
        self.assertGreater(len(g['refText']), events.TEXT_CLIP)
        doc = outputs.load_outputs(out)
        self.assertIsNotNone(doc)
        self.assertEqual(doc['format'], 'quantcheck-outputs/1')
        self.assertEqual(json.loads((out / 'run.json').read_text(encoding='utf-8'))['outputs'],
                         'outputs.json')
        ref_text, quant_text = outputs.full_prompt_texts(doc, 0, 'Q8_0')
        self.assertEqual((ref_text, quant_text), (g['refText'], g['quantText']))
        self.assertEqual(doc['prompts'][0]['prompt'], 'hello world')
        self.assertEqual(len(doc['prompts'][0]['reference']['tokens']), LONG)
        self.assertEqual(len(doc['prompts'][0]['quants']['Q8_0']['tokens']), LONG)
        # case events stay clipped for compatibility; outputs.json keeps the full text
        case = next(e for e in evs if e['type'] == 'case')
        self.assertLessEqual(len(case['refText']), events.TEXT_CLIP + 3)
        cre, cqu = outputs.full_case_texts(doc, 'mini-qa', 'c1', 'Q8_0')
        self.assertEqual(case['refText'], events.clip(cre))
        self.assertEqual(case['quantText'], events.clip(cqu))
        self.assertEqual(cre, doc['cases'][0]['reference']['text'])
        self.assertEqual(len(doc['cases'][0]['reference']['tokens']), len(cre))
        self.assertEqual(len(doc['cases'][0]['quants']['Q8_0']['tokens']), len(cqu))


if __name__ == '__main__':
    unittest.main()

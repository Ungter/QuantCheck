"""Tests for phase 8: streaming engine runs, the event model, events.jsonl and replay.

No model and no GPU: test/fake_qc_logits.py stands in for build/bin/qc_logits
(FAKE_QC_STREAM_DELAY makes it write line by line, fault crash_mid kills it
half way).

    python -m unittest discover -s test -p "test_*.py"
"""
import contextlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import fake_qc_logits as fake  # noqa: E402
from quantcheck import engine  # noqa: E402

FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]
K = 4
STEPS = 4
PROMPTS = ['The capital of France is', '1, 1, 2, 3, 5, 8,']


@contextlib.contextmanager
def fake_env(**values):
    """Set FAKE_QC_* knobs for the duration of a block."""
    old = {k: os.environ.get(k) for k in values}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class TmpDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-events-')
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def write_json(self, name, doc):
        p = self.dir / name
        p.write_text(json.dumps(doc), encoding='utf-8')
        return p


# --------------------------------------------------------------- engine streaming

class TestEngineStreaming(TmpDir):
    def gen_prompts(self, steps=None):
        entries = [{'id': f'p{i}', 'prompt': p} for i, p in enumerate(PROMPTS)]
        if steps:
            for e in entries:
                e['steps'] = steps
        return self.write_json('gen.json', {'prompts': entries})

    def force_prompts(self):
        return self.write_json('force.json', {'prompts': [
            {'id': 'a', 'prompt_ids': fake.tokenize(PROMPTS[0]), 'reference': [5, 6, 7]},
            {'id': 'b', 'prompt_ids': fake.tokenize(PROMPTS[1]), 'reference': [1, 2]}]})

    def run_gen(self, out='gen.jsonl', **kw):
        return engine.run(FAKE_BIN, 'gen', 'cache/BF16.gguf', kw.pop('prompts', None) or self.gen_prompts(),
                          self.dir / out, k=K, steps=STEPS, threads=8, ngl=0, **kw)

    def test_stream_matches_batch_and_orders_records(self):
        for mode in ('gen', 'force'):
            prompts = self.gen_prompts() if mode == 'gen' else self.force_prompts()
            batch = engine.run(FAKE_BIN, mode, 'cache/Q4_K_M.gguf', prompts, self.dir / f'{mode}-a.jsonl',
                               k=K, steps=STEPS if mode == 'gen' else None, threads=8, ngl=0)
            records = []
            streamed = engine.run(FAKE_BIN, mode, 'cache/Q4_K_M.gguf', prompts, self.dir / f'{mode}-b.jsonl',
                                  k=K, steps=STEPS if mode == 'gen' else None, threads=8, ngl=0,
                                  on_record=records.append)
            self.assertEqual(batch, streamed, mode)
            self.assertEqual([r['line'] for r in records], list(range(1, len(records) + 1)))
            self.assertEqual(records[0]['type'], 'header')
            self.assertEqual(records[-1]['type'], 'end')
            pos = [r for r in records if r['type'] == 'pos']
            self.assertEqual(len(pos), len(streamed['positions']))
            self.assertEqual([p['topkIds'] for p in pos], [p['topkIds'] for p in streamed['positions']])
            kinds = [r['type'] for r in records[1:-1]]
            expect = []
            for p in streamed['prompts']:
                expect += ['prompt'] + ['pos'] * p['nPositions'] + (['gen_text'] if mode == 'gen' else [])
            self.assertEqual(kinds, expect, mode)
            if mode == 'gen':
                texts = [r['text'] for r in records if r['type'] == 'gen_text']
                self.assertEqual(texts, [streamed['texts'][i] for i in range(len(PROMPTS))])

    def test_records_arrive_while_qc_logits_runs(self):
        stamps = []
        with fake_env(FAKE_QC_STREAM_DELAY='0.05'):
            self.run_gen(on_record=lambda r: stamps.append((r['type'], time.monotonic())))
        first_pos = next(t for kind, t in stamps if kind == 'pos')
        end = stamps[-1][1]
        # 14 lines at 50 ms each: the first position arrives long before the end line
        self.assertGreater(end - first_pos, 0.3)

    def test_cancel_from_callback_terminates_the_process(self):
        cancel = threading.Event()
        seen = []

        def on_record(rec):
            seen.append(rec['type'])
            if rec['type'] == 'pos':
                cancel.set()

        out = self.dir / 'gen.jsonl'
        t0 = time.monotonic()
        with fake_env(FAKE_QC_STREAM_DELAY='0.2'):
            with self.assertRaises(engine.EngineCancelled) as ctx:
                self.run_gen(on_record=on_record, cancel=cancel)
        self.assertIn('cancelled', str(ctx.exception))
        self.assertLess(time.monotonic() - t0, 2.5)          # full run takes > 2.8 s
        self.assertEqual(seen.count('pos'), 1)
        size = out.stat().st_size
        time.sleep(0.5)
        self.assertEqual(out.stat().st_size, size, 'process still writing after cancel')
        self.assertNotIn('"type":"end"', out.read_text(encoding='utf-8'))

    def test_cancel_from_another_thread(self):
        cancel = threading.Event()
        timer = threading.Timer(0.4, cancel.set)
        timer.start()
        self.addCleanup(timer.cancel)
        t0 = time.monotonic()
        with fake_env(FAKE_QC_STREAM_DELAY='0.2'):
            with self.assertRaises(engine.EngineCancelled):
                self.run_gen(cancel=cancel)
        self.assertLess(time.monotonic() - t0, 2.5)
        # already-set event: cancelled before qc_logits starts
        with self.assertRaises(engine.EngineCancelled):
            self.run_gen(out='never.jsonl', cancel=cancel)
        self.assertFalse((self.dir / 'never.jsonl').exists())

    def test_crash_mid_stream_raises_engine_error(self):
        records = []
        with fake_env(FAKE_QC_STREAM_DELAY='0.01', FAKE_QC_FAULT='crash_mid'):
            with self.assertRaises(engine.EngineError) as ctx:
                self.run_gen(on_record=records.append)
        self.assertIn('exited 3', str(ctx.exception))
        self.assertIn('crashed mid-stream', str(ctx.exception))
        self.assertNotIsInstance(ctx.exception, engine.EngineCancelled)
        self.assertTrue(records)
        self.assertNotIn('end', [r['type'] for r in records])

    def test_bad_line_mid_stream_fails_closed(self):
        records = []
        with fake_env(FAKE_QC_STREAM_DELAY='0.05', FAKE_QC_FAULT='nan_lse'):
            with self.assertRaises(engine.EngineError) as ctx:
                self.run_gen(on_record=records.append)
        self.assertIn('not a finite number', str(ctx.exception))
        self.assertEqual([r['type'] for r in records], ['header', 'prompt'])

    def test_streaming_keeps_every_fail_closed_check(self):
        for fault in ('truncate', 'short_pos', 'bad_tool', 'threads_header', 'exit1',
                      'no_stderr_header', 'wrong_pos_order', 'dup_topk', 'positive_lp'):
            with fake_env(FAKE_QC_FAULT=fault):
                with self.assertRaises(engine.EngineError, msg=fault):
                    self.run_gen(on_record=lambda r: None)

    def test_callback_exception_propagates(self):
        def boom(rec):
            if rec['type'] == 'prompt':
                raise RuntimeError('boom')

        with fake_env(FAKE_QC_STREAM_DELAY='0.05'):
            with self.assertRaises(RuntimeError):
                self.run_gen(on_record=boom)

    def test_timeout_fails_closed(self):
        with fake_env(FAKE_QC_STREAM_DELAY='0.2'):
            with self.assertRaises(engine.EngineError) as ctx:
                self.run_gen(on_record=lambda r: None, timeout=0.5)
        self.assertIn('timed out', str(ctx.exception))

    def test_stale_output_is_not_streamed(self):
        out = self.dir / 'gen.jsonl'
        out.write_text('{"type":"stale"}\n', encoding='utf-8')
        records = []
        self.run_gen(on_record=records.append)
        self.assertEqual(records[0]['type'], 'header')
        self.assertNotIn('stale', [r['type'] for r in records])

    def test_fake_stream_knob_is_validated(self):
        with fake_env(FAKE_QC_STREAM_DELAY='soon'):
            with self.assertRaises(engine.EngineError) as ctx:
                self.run_gen()
        self.assertIn('FAKE_QC_STREAM_DELAY', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()

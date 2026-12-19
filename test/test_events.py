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
from quantcheck import engine, events, metrics, outcomes  # noqa: E402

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


# ----------------------------------------------------------------- event model

def sample_events():
    """One minimal event of every type (fields only, no type/seq/t)."""
    top = {'ids': [3, 1], 'logprobs': [-0.1, -2.5], 'text': ['a', None]}
    return [
        ('run_start', dict(format=events.EVENTS_FORMAT, models={'BF16': {'path': 'm.gguf'}},
                           reference='BF16', quants=['Q8_0'], backends=['cuda', 'cpu'],
                           thresholds={'maxKld': 0.02}, provenance={'gpu': 'x'}, out='runs/x')),
        ('stage', dict(stage='score', status='start', backend='cuda', quant='Q8_0', total=6)),
        ('position', dict(backend='cuda', quant='Q8_0', prompt=0, label='p0', index=0, token=3,
                          refToken=3, refText='a', quantToken=1, quantText=None, refMargin=2.4,
                          flip='confident', kld=0.5, refTop=top, quantTop=top)),
        ('prompt_done', dict(backend='cuda', quant='Q8_0', prompt=0, label='p0', positions=3, agree=2,
                             meanKld=0.1, nearTie=0, confident=1)),
        ('quant_summary', dict(backend='cuda', quant='Q8_0', positions=6, agree=5, agreement=5 / 6,
                               meanKld=0.05, nearTie=0, confident=1, confidentRate=1 / 6)),
        ('case', dict(backend='cuda', quant='Q8_0', preset='qa', id='c1', refPass=True, quantPass=False,
                      **{'class': 'regression'}, firstDivergence=0, divergenceKind='token',
                      refMargin=1.5, refText='7', quantText='70')),
        ('verdict', dict(gated=True, passed=False, quants={'Q8_0': {'passed': False, 'failures': [{}]}},
                         smallestQuant=None, exitCode=1)),
    ]


class TestEventModel(unittest.TestCase):
    def test_emitter_numbers_validates_and_delivers_in_order(self):
        ticks = iter([10.0, 10.5, 11.25, 12.0, 12.0, 13.0, 14.0, 15.0, 16.0])
        em = events.Emitter(clock=lambda: next(ticks))
        got = []
        em.add_listener(got.append)
        q = em.subscribe()
        for kind, fields in sample_events():
            em.emit(kind, **fields)
        em.close()
        self.assertEqual([e['seq'] for e in got], list(range(len(got))))
        self.assertEqual([e['t'] for e in got], [0.5, 1.25, 2.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual([e['type'] for e in got], [k for k, _ in sample_events()])
        # optional fields left out are filled with None; queue ends with None
        stage = got[1]
        self.assertIsNone(stage['preset'])
        self.assertIsNone(stage['elapsed'])
        self.assertIsNone(got[-1]['backends'])
        drained = []
        while True:
            item = q.get_nowait()
            if item is None:
                break
            drained.append(item)
        self.assertEqual(drained, got)
        with self.assertRaises(events.EventError):
            em.emit('error', message='late', cancelled=False)
        self.assertIsNone(em.subscribe().get_nowait())

    def test_validation_fails_closed(self):
        em = events.Emitter()
        bad = [
            ('nonsense', {}),
            ('stage', dict(stage='score', status='start', backend='vulkan')),
            ('stage', dict(stage='warmup', status='start', backend='cpu')),
            ('stage', dict(stage='score', status='start', backend='cpu', extra=1)),
            ('position', dict(sample_events()[2][1], kld=float('nan'))),
            ('position', dict(sample_events()[2][1], flip='maybe')),
            ('position', dict(sample_events()[2][1], refTop={'ids': [1], 'logprobs': [0.5], 'text': [None]})),
            ('position', dict(sample_events()[2][1], index=True)),
            ('prompt_done', dict(sample_events()[3][1], agree=9)),
            ('quant_summary', dict(sample_events()[4][1], agreement=1.5)),
            ('case', dict(sample_events()[5][1], **{'class': 'better'})),
            ('verdict', dict(sample_events()[6][1], quants={'Q8_0': {'passed': 'no', 'failures': []}})),
            ('run_start', dict(sample_events()[0][1], format='quantcheck-events/0')),
            ('run_start', dict(sample_events()[0][1], backends=[])),
            ('error', dict(message='x')),
        ]
        for kind, fields in bad:
            with self.assertRaises(events.EventError, msg=f'{kind} {fields}'):
                em.emit(kind, **fields)
        self.assertEqual(em.emit('error', message='ok', cancelled=False)['seq'], 0)
        for broken in ({'type': 'error', 'seq': -1, 't': 0, 'message': 'x', 'cancelled': False},
                       {'type': 'error', 'seq': 0, 't': float('inf'), 'message': 'x', 'cancelled': False},
                       {'type': 'error', 'seq': 0, 't': 0, 'message': 'x'},
                       ['error']):
            with self.assertRaises(events.EventError):
                events.validate_event(broken)

    def test_emit_is_thread_safe(self):
        em = events.Emitter()
        got = []
        em.add_listener(got.append)

        def worker(n):
            for i in range(200):
                em.emit('stage', stage='score', status='progress', backend='cpu', quant=f'q{n}', done=i)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual([e['seq'] for e in got], list(range(800)))
        ts = [e['t'] for e in got]
        self.assertEqual(ts, sorted(ts))
        for n in range(4):
            self.assertEqual([e['done'] for e in got if e['quant'] == f'q{n}'], list(range(200)))

    def test_writer_appends_one_json_line_per_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sub' / events.EVENTS_FILE
            em = events.Emitter(path=path)
            self.assertEqual(em.path, path)
            for kind, fields in sample_events():
                em.emit(kind, **fields)
            # flushed while the run is still open
            self.assertEqual(len(path.read_text(encoding='utf-8').splitlines()), len(sample_events()))
            em.close()
            lines = path.read_text(encoding='utf-8').splitlines()
            self.assertEqual([json.loads(ln)['type'] for ln in lines], [k for k, _ in sample_events()])
            for ln in lines:
                events.validate_event(json.loads(ln))

    def test_helpers(self):
        self.assertEqual(events.backend_name(99), 'cuda')
        self.assertEqual(events.backend_name(0), 'cpu')
        self.assertEqual(events.clip('x' * 300)[-3:], '...')
        self.assertEqual(len(events.clip('x' * 300)), events.TEXT_CLIP + 3)
        self.assertIsNone(events.finite_or_none(float('inf')))
        self.assertEqual(events.OUTCOME_CLASSES, outcomes.OUTCOME_CLASSES)
        self.assertEqual(events.FLIP_CLASSES, (metrics.NEAR_TIE, metrics.CONFIDENT))


if __name__ == '__main__':
    unittest.main()

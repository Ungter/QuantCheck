"""Tests for phase 8: streaming engine runs, the event model, events.jsonl and replay.

No model and no GPU: test/fake_qc_logits.py stands in for build/bin/qc_logits
(FAKE_QC_STREAM_DELAY makes it write line by line, fault crash_mid kills it
half way).

    python -m unittest discover -s test -p "test_*.py"
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import fake_qc_logits as fake  # noqa: E402
import test_cli as tc  # noqa: E402  (mini GGUF writer and in-process CLI runner)
from quantcheck import cli, engine, events, metrics, outcomes, refpack, replay, scorer  # noqa: E402

FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]
K = 4
STEPS = 4
PROMPTS = ['The capital of France is', '1, 1, 2, 3, 5, 8,']
GPU = {'name': 'Fake GPU', 'driver': '1.0'}
FIXED_TIME = time.struct_time((2026, 1, 2, 3, 4, 5, 4, 2, 0))


@contextlib.contextmanager
def frozen_time():
    """Fixed createdUtc stamps and zip member times, so result files compare byte for byte."""
    with mock.patch('time.gmtime', return_value=FIXED_TIME), \
            mock.patch('time.localtime', return_value=FIXED_TIME):
        yield


def collect():
    em = events.Emitter()
    got = []
    em.add_listener(got.append)
    return em, got


def tree_bytes(root, skip=(events.EVENTS_FILE,)):
    """{relative path: bytes} of every file under root except `skip` names."""
    root = Path(root)
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob('*')) if p.is_file() and p.name not in skip}


def scrub_performance(blob):
    """fidelity.json bytes with the timing-dependent performance blocks removed."""
    doc = json.loads(blob.decode('utf-8'))
    for var in doc.get('variants', []):
        (var.get('referencePack') or {}).pop('performance', None)
        for q in (var.get('quants') or {}).values():
            if isinstance(q, dict):
                q.pop('performance', None)
    return json.dumps(doc, sort_keys=True)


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
            timing = streamed.get('timing')
            self.assertIsNotNone(timing, mode)
            self.assertEqual(timing['decodeTokens'], len(streamed['positions']))
            self.assertEqual(batch, {k: v for k, v in streamed.items() if k != 'timing'}, mode)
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
        ('generation', dict(backend='cuda', quant='Q8_0', prompt=0, label='p0', promptText='Q?',
                            refText='7', quantText='70', firstDivergence=1, truncated=False)),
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
        self.assertEqual([e['t'] for e in got], [0.5, 1.25, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0])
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
            ('generation', dict(sample_events()[5][1], firstDivergence=-1)),
            ('generation', dict(sample_events()[5][1], truncated='no')),
            ('generation', dict(sample_events()[5][1], extra=1)),
            ('generation', dict(sample_events()[5][1], prompt=True)),
            ('case', dict(sample_events()[6][1], **{'class': 'better'})),
            ('verdict', dict(sample_events()[7][1], quants={'Q8_0': {'passed': 'no', 'failures': []}})),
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
        self.assertEqual(events.clip('x' * 9000, events.OUTPUT_CLIP)[-3:], '...')
        self.assertEqual(len(events.clip('x' * 9000, events.OUTPUT_CLIP)), events.OUTPUT_CLIP + 3)
        self.assertIn('generation', events.STAGES)
        self.assertIsNone(events.finite_or_none(float('inf')))
        self.assertEqual(events.OUTCOME_CLASSES, outcomes.OUTCOME_CLASSES)
        self.assertEqual(events.FLIP_CLASSES, (metrics.NEAR_TIE, metrics.CONFIDENT))
        self.assertEqual(events.json_safe({'a': [1.0, float('inf')], 2: (float('nan'),)}),
                         {'a': [1.0, None], '2': [None]})


# ------------------------------------------------------------ library wiring

class TestLibraryEvents(TmpDir):
    def setUp(self):
        super().setUp()
        self.ref = self.dir / 'LFM3-BF16.gguf'
        self.q4 = self.dir / 'LFM3-Q4_K_M.gguf'
        for p in (self.ref, self.q4):
            p.write_bytes(b'fake model')
        self.build = self.dir / 'build'
        self.build.mkdir()
        (self.build / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')
        self.prompts = self.write_json('prompts.json', {'prompts': [
            {'id': f'p{i}', 'prompt': p} for i, p in enumerate(PROMPTS + ['def f(x):'])]})
        self.common = dict(binary=FAKE_BIN, threads=8, ngl=0, llama_repo=ROOT, build_dir=self.build,
                           gpu=GPU)
        os.environ['FAKE_QC_NOISE'] = '1.5'
        self.addCleanup(os.environ.pop, 'FAKE_QC_NOISE', None)

    def pack(self, name='pack', **kw):
        return refpack.build_refpack(self.ref, self.prompts, self.dir / name, k=K, steps=STEPS,
                                     **self.common, **kw)

    def test_refpack_events_leave_the_pack_byte_identical(self):
        em, got = collect()
        with frozen_time():
            self.pack('a')
            self.pack('b', emitter=em, label='BF16')
        self.assertEqual(tree_bytes(self.dir / 'a'), tree_bytes(self.dir / 'b'))
        self.assertEqual([(e['stage'], e['status']) for e in got],
                         [('refpack', 'start')] + [('refpack', 'progress')] * 6 + [('refpack', 'done')])
        self.assertEqual([e['done'] for e in got], [0, 1, 2, 3, 4, 5, 6, 6])
        self.assertTrue(all(e['total'] == 6 and e['backend'] == 'cpu' and e['quant'] == 'BF16'
                            for e in got))
        self.assertIsNotNone(got[-1]['elapsed'])

    def test_score_streams_positions_matching_the_metrics(self):
        self.pack()
        vocab = [f't{i}' for i in range(fake.DEFAULT_VOCAB)]
        plain = scorer.score(self.dir / 'pack', self.q4, workdir=self.dir / 's1', **self.common)
        em, got = collect()
        live = scorer.score(self.dir / 'pack', self.q4, workdir=self.dir / 's2', emitter=em,
                            label='Q4_K_M', vocab=vocab, **self.common)
        self.assertEqual((self.dir / 's1' / 'force.jsonl').read_bytes(),
                         (self.dir / 's2' / 'force.jsonl').read_bytes())
        plain.pop('raw')
        live.pop('raw')
        self.assertEqual(plain, live)
        m = live['metrics']
        kinds = [e['type'] for e in got]
        self.assertEqual(kinds[0], 'stage')
        self.assertEqual(kinds[-2:], ['quant_summary', 'stage'])
        self.assertEqual((got[0]['status'], got[-1]['status']), ('start', 'done'))
        pos = [e for e in got if e['type'] == 'position']
        self.assertEqual(len(pos), m['positions'])
        self.assertAlmostEqual(sum(e['kld'] for e in pos) / len(pos), m['kld']['mean'], places=12)
        self.assertEqual(sum(e['flip'] is None for e in pos), m['top1Agreement']['agree'])
        self.assertEqual(sum(e['flip'] == 'near_tie' for e in pos), m['flips']['nearTie'])
        self.assertEqual(sum(e['flip'] == 'confident' for e in pos), m['flips']['confident'])
        self.assertGreater(m['flips']['total'], 0, 'noise should produce flips')
        p0 = pos[0]
        self.assertEqual((p0['quant'], p0['backend'], p0['label'], p0['index']), ('Q4_K_M', 'cpu', 'p0', 0))
        self.assertEqual(p0['refText'], f"t{p0['refToken']}")
        self.assertEqual(p0['quantTop']['ids'][0], p0['quantToken'])
        self.assertEqual(p0['refTop']['text'], [f't{i}' for i in p0['refTop']['ids']])
        self.assertEqual(len(p0['refTop']['ids']), K)    # k=4 < TOP_N
        done = [e for e in got if e['type'] == 'prompt_done']
        self.assertEqual([d['label'] for d in done], ['p0', 'p1', 'p2'])
        for d, pp in zip(done, m['perPrompt']):
            before = got[got.index(d) - 1]
            self.assertEqual((before['type'], before['prompt'], before['index']), ('position', d['prompt'], STEPS - 1))
            self.assertEqual(d['positions'], pp['positions'])
            self.assertEqual(d['agree'], pp['top1Agreement']['agree'])
            self.assertEqual(d['confident'], pp['flips']['confident'])
            self.assertAlmostEqual(d['meanKld'], pp['meanKld'], places=12)
        qs = got[-2]
        self.assertEqual((qs['agree'], qs['nearTie'], qs['confident'], qs['positions']),
                         (m['top1Agreement']['agree'], m['flips']['nearTie'], m['flips']['confident'],
                          m['positions']))
        self.assertEqual(qs['meanKld'], m['kld']['mean'])

    def test_score_misaligned_stream_still_fails_like_without_events(self):
        self.pack()
        os.environ['FAKE_QC_FAULT'] = 'wrong_ref_token'
        self.addCleanup(os.environ.pop, 'FAKE_QC_FAULT', None)
        with self.assertRaises(scorer.ScorerError) as plain:
            scorer.score(self.dir / 'pack', self.q4, workdir=self.dir / 's1', **self.common)
        em, got = collect()
        with self.assertRaises(scorer.ScorerError) as live:
            scorer.score(self.dir / 'pack', self.q4, workdir=self.dir / 's2', emitter=em, **self.common)
        self.assertEqual(str(plain.exception), str(live.exception))
        self.assertNotIn('position', [e['type'] for e in got])

    def test_cancel_through_the_emitter(self):
        self.pack()
        em, got = collect()
        em.add_listener(lambda e: e['type'] == 'position' and em.cancel.set())
        os.environ['FAKE_QC_STREAM_DELAY'] = '0.05'
        self.addCleanup(os.environ.pop, 'FAKE_QC_STREAM_DELAY', None)
        with self.assertRaises(scorer.ScorerError) as ctx:
            scorer.score(self.dir / 'pack', self.q4, workdir=self.dir / 's', emitter=em, **self.common)
        self.assertIn('cancelled', str(ctx.exception))
        self.assertEqual([e['type'] for e in got].count('position'), 1)

    def test_outcomes_generate_and_compare_events(self):
        check = {'type': 'regex', 'pattern': '^[a-z]+$'}
        prepared = [{'id': 'c1', 'kind': 'raw', 'promptText': 'raw prompt', 'maxTokens': 4, 'check': check},
                    {'id': 'c2', 'kind': 'chat', 'promptText': '<|im_start|>user\nhi<|im_end|>\n',
                     'maxTokens': 3, 'check': check},
                    {'id': 'c3', 'kind': 'raw', 'promptText': 'other', 'maxTokens': 2, 'check': check}]
        gen = dict(binary=FAKE_BIN, k=4, threads=8, ngl=0)
        ref_plain = outcomes.generate(self.ref, prepared, self.dir / 'g1', **gen)
        em, got = collect()
        ref_live = outcomes.generate(self.ref, prepared, self.dir / 'g2', emitter=em, label='BF16',
                                     preset='mini', **gen)
        for name in ('gen.raw.jsonl', 'gen.chat.jsonl', 'prompts.raw.json', 'prompts.chat.json'):
            self.assertEqual((self.dir / 'g1' / name).read_bytes(), (self.dir / 'g2' / name).read_bytes())
        self.assertEqual(ref_plain['cases'], ref_live['cases'])
        self.assertEqual([(e['status'], e['done']) for e in got],
                         [('start', 0), ('progress', 1), ('progress', 2), ('progress', 3), ('done', 3)])
        self.assertTrue(all(e['stage'] == 'outcomes' and e['preset'] == 'mini' and e['quant'] == 'BF16'
                            for e in got))
        q_gen = outcomes.generate(self.q4, prepared, self.dir / 'g3', **gen)
        plain = outcomes.compare(prepared, ref_plain, q_gen)
        em, got = collect()
        live = outcomes.compare(prepared, ref_plain, q_gen, emitter=em, backend='cpu', label='Q4_K_M',
                                preset='mini')
        self.assertEqual(plain, live)
        self.assertEqual([e['id'] for e in got], ['c1', 'c2', 'c3'])
        for e, row in zip(got, live['cases']):
            self.assertEqual((e['class'], e['refPass'], e['quantPass'], e['firstDivergence']),
                             (row['class'], row['refPass'], row['quantPass'],
                              row['firstDivergence']['position']))
            self.assertEqual(e['quantText'], row['quantText'])
        with self.assertRaises(events.EventError):     # backend is required with an emitter
            outcomes.compare(prepared, ref_plain, q_gen, emitter=events.Emitter(), label='Q4_K_M',
                             preset='mini')


# ------------------------------------------------------------------- replay

class TestReplay(TmpDir):
    def record(self, kinds=None):
        ticks = iter(float(i) * 0.5 for i in range(100))
        path = self.dir / events.EVENTS_FILE
        em = events.Emitter(path=path, clock=lambda: next(ticks))
        got = []
        em.add_listener(got.append)
        for kind, fields in sample_events():
            if kinds is None or kind in kinds:
                em.emit(kind, **fields)
        em.close()
        return path, got

    def test_round_trip_and_timing(self):
        path, emitted = self.record()
        self.assertEqual(replay.load_events(path), emitted)
        self.assertEqual(list(replay.replay(path, speed=None)), emitted)
        sleeps = []
        out = list(replay.replay(path, speed=2.0, sleep=sleeps.append))
        self.assertEqual(out, emitted)
        self.assertEqual(sleeps, [0.25] * (len(emitted) - 1))
        sleeps.clear()
        list(replay.replay(path, sleep=sleeps.append, max_delay=0.1))
        self.assertEqual(sleeps, [0.1] * (len(emitted) - 1))
        sleeps.clear()
        self.assertEqual(list(replay.replay(emitted, sleep=sleeps.append)), emitted)
        self.assertEqual(sleeps, [0.5] * (len(emitted) - 1))

    def test_replay_feeds_the_same_listener_api(self):
        path, emitted = self.record()
        q = events.Emitter().subscribe()
        for ev in replay.replay(path, speed=None):
            q.put(ev)
        self.assertEqual([q.get_nowait() for _ in emitted], emitted)

    def test_malformed_files_fail_closed(self):
        path, emitted = self.record()
        lines = path.read_text(encoding='utf-8').splitlines()

        def write(text):
            p = self.dir / 'bad.jsonl'
            p.write_text(text, encoding='utf-8')
            return p

        def edit(i, **changes):
            obj = json.loads(lines[i])
            for key, val in changes.items():
                if val is KeyError:
                    obj.pop(key)
                else:
                    obj[key] = val
            out = list(lines)
            out[i] = json.dumps(obj)
            return '\n'.join(out) + '\n'

        cases = {
            'empty': '',
            'no trailing newline': '\n'.join(lines),
            'bad json': '\n'.join(lines[:2] + ['{"type":'] + lines[3:]) + '\n',
            'blank line': '\n'.join(lines[:2] + [''] + lines[2:]) + '\n',
            'NaN': '\n'.join(lines[:2] + [lines[2].replace('"kld":0.5', '"kld":NaN')] + lines[3:]) + '\n',
            'unknown type': edit(1, type='heartbeat'),
            'missing field': edit(1, stage=KeyError),
            'unknown field': edit(1, colour='red'),
            'bad value': edit(2, flip='maybe'),
            'seq gap': edit(3, seq=7),
            'time backwards': edit(3, t=0.1),
            'not run_start first': '\n'.join(lines[1:]) + '\n',
            'second run_start': '\n'.join(lines[:1] + [lines[0]] + lines[1:]) + '\n',
            'event after verdict': '\n'.join(lines + [json.dumps(dict(json.loads(lines[-1]), seq=len(lines)))]) + '\n',
            'wrong format': edit(0, format='quantcheck-events/0'),
        }
        self.assertIn('"kld":0.5', lines[2])
        for name, text in cases.items():
            with self.assertRaises(events.EventError, msg=name):
                replay.load_events(write(text))
        with self.assertRaises(events.EventError):
            replay.load_events(self.dir / 'missing.jsonl')
        with self.assertRaises(events.EventError):
            list(replay.replay(path, speed=0))
        with self.assertRaises(events.EventError):
            list(replay.replay(path, max_delay=-1))
        with self.assertRaises(events.EventError):
            list(replay.replay(emitted[1:]))
        with self.assertRaises(events.EventError):
            list(replay.replay([]))

    def test_incomplete_run_still_replays(self):
        # a run killed without a verdict or error event: every event is still valid
        path, emitted = self.record(kinds=('run_start', 'stage', 'position'))
        self.assertEqual([e['type'] for e in replay.load_events(path)], ['run_start', 'stage', 'position'])

    def test_old_recording_without_generations_still_replays(self):
        path, emitted = self.record(kinds=('run_start', 'stage', 'position', 'prompt_done',
                                           'quant_summary', 'case', 'verdict'))
        self.assertNotIn('generation', [e['type'] for e in emitted])
        loaded = replay.load_events(path)
        self.assertEqual(loaded, emitted)
        self.assertEqual(list(replay.replay(path, speed=None)), emitted)


# ---------------------------------------------------------------------- CLI

class TestCliEvents(TmpDir):
    def setUp(self):
        super().setUp()
        self.ref = self.dir / 'LFM3-1.7B-BF16.gguf'
        self.q4 = self.dir / 'LFM3-1.7B-Q4_K_M.gguf'
        self.q8 = self.dir / 'LFM3-1.7B-Q8_0.gguf'
        tc.write_mini_gguf(self.ref)
        tc.write_mini_gguf(self.q4)
        tc.write_mini_gguf(self.q8, pad=4096)
        self.prompts = self.write_json('prompts.json', {'prompts': [
            {'id': 'p0', 'prompt': 'hello world'}, {'id': 'p1', 'prompt': 'second prompt'}]})
        self.workload = self.dir / 'mini-qa.jsonl'
        check = {'type': 'regex', 'pattern': '^[a-z]+$'}
        cases = [{'id': 'c1', 'messages': [{'role': 'user', 'content': 'say hi'}], 'max_tokens': 4,
                  'check': check},
                 {'id': 'c2', 'prompt': 'raw prompt', 'max_tokens': 3, 'check': check}]
        self.workload.write_text('\n'.join(json.dumps(c) for c in cases) + '\n', encoding='utf-8')
        self.build = self.dir / 'build'
        self.build.mkdir()
        (self.build / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')
        self.models = self.write_json('models.json', {
            'model': 'Fake/LFM3-1.7B', 'repo': 'Fake/LFM3-1.7B-GGUF', 'revision': 'rev1',
            'quants': {'BF16': {'path': self.ref.as_posix()}, 'Q4_K_M': {'path': self.q4.as_posix()},
                       'Q8_0': {'path': self.q8.as_posix()}}})
        self.config = self.dir / 'quantcheck.toml'
        self.config.write_text('max_kld = 0.02\nmax_confident_flip_rate = 0.01\n'
                               'max_outcome_regressions = 1\n', encoding='utf-8')

    def common(self, backend=True):
        return ((['--backend', 'cpu'] if backend else []) +
                ['--threads', '4', '--llama-repo', str(ROOT), '--build-dir', str(self.build),
                 '--bin', FAKE_BIN[0], '--bin', FAKE_BIN[1]])

    def run_args(self, out, extra=(), backend=True):
        return ['run', '--models', str(self.models), '--quants', 'Q8_0,Q4_K_M',
                '--prompts', str(self.prompts), '--workloads', str(self.workload),
                '--out', str(out), '--k', '4', '--steps', '3', '--gen-k', '4'] + \
            self.common(backend) + list(extra)

    def run_cli(self, argv, env=None):
        return tc.run_cli(argv, env=dict({'FAKE_QC_NOISE': '0'}, **(env or {})))

    def test_run_writes_events_jsonl(self):
        out = self.dir / 'run'
        code, stdout, stderr = self.run_cli(self.run_args(out, ['--config', str(self.config)]))
        self.assertEqual(code, 0, stdout + stderr)
        evs = replay.load_events(out / events.EVENTS_FILE)
        start, verdict = evs[0], evs[-1]
        self.assertEqual(start['backends'], ['cpu'])
        self.assertEqual(start['quants'], ['Q8_0', 'Q4_K_M'])
        self.assertEqual(set(start['models']), {'BF16', 'Q8_0', 'Q4_K_M'})
        self.assertEqual(start['thresholds']['maxKld'], 0.02)
        self.assertIn('llamaCommit', start['provenance'])
        self.assertEqual(start['out'], out.as_posix())
        rep = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(verdict['type'], 'verdict')
        self.assertEqual((verdict['gated'], verdict['passed'], verdict['smallestQuant'], verdict['exitCode']),
                         (True, rep['verdict']['passed'], rep['verdict']['smallestQuant'], code))
        self.assertEqual(set(verdict['quants']), {'Q8_0', 'Q4_K_M'})
        kinds = [e['type'] for e in evs]
        self.assertNotIn('error', kinds)
        fid = json.loads((out / 'fidelity.json').read_text(encoding='utf-8'))
        positions = fid['variants'][0]['referencePack']['workload']['positions']
        self.assertEqual(kinds.count('position'), positions * 2)
        self.assertEqual(kinds.count('quant_summary'), 2)
        self.assertEqual(kinds.count('case'), 2 * 2)
        stages = [(e['stage'], e['quant']) for e in evs if e['type'] == 'stage' and e['status'] == 'start']
        self.assertEqual(stages, [('refpack', 'BF16'), ('score', 'Q8_0'), ('generation', 'Q8_0'),
                                  ('judge', 'Q8_0'), ('score', 'Q4_K_M'), ('generation', 'Q4_K_M'),
                                  ('judge', 'Q4_K_M'),
                                  ('outcomes', 'BF16'), ('outcomes', 'Q8_0'), ('outcomes', 'Q4_K_M'),
                                  ('judge', 'Q8_0'), ('judge', 'Q4_K_M')])
        judgements = [e for e in evs if e['type'] == 'judgement']
        self.assertEqual([(j['quant'], j['kind'], j['prompt'], j['id']) for j in judgements[:4]],
                         [('Q8_0', 'prompt', 0, 'p0'), ('Q8_0', 'prompt', 1, 'p1'),
                          ('Q4_K_M', 'prompt', 0, 'p0'), ('Q4_K_M', 'prompt', 1, 'p1')])
        self.assertEqual(len(judgements), 4 + 2 * 2)
        for j in judgements:
            self.assertEqual(len(j['texts']), len(j['classes']))
            self.assertEqual(j['summary']['tokens'], len(j['texts']))
            self.assertEqual(j['summary']['tokens'],
                             j['summary']['ok'] + j['summary']['unusual'] + j['summary']['implausible'])
            self.assertTrue(all(j['classes'][f['index']] != 'ok' for f in j['flags']))
        out_doc = json.loads((out / 'outputs.json').read_text(encoding='utf-8'))
        self.assertIn('judgement', out_doc['prompts'][0]['quants']['Q8_0'])
        self.assertIn('judgement', out_doc['cases'][0]['quants']['Q8_0'])
        gens = [e for e in evs if e['type'] == 'generation']
        self.assertEqual([(g['quant'], g['prompt'], g['label']) for g in gens],
                         [('Q8_0', 0, 'p0'), ('Q8_0', 1, 'p1'), ('Q4_K_M', 0, 'p0'), ('Q4_K_M', 1, 'p1')])
        self.assertTrue(all(not g['truncated'] for g in gens))
        out_doc = json.loads((out / 'outputs.json').read_text(encoding='utf-8'))
        self.assertEqual(out_doc['format'], 'quantcheck-outputs/1')
        self.assertEqual([p['id'] for p in out_doc['prompts']], ['p0', 'p1'])
        self.assertEqual(out_doc['prompts'][0]['quants']['Q8_0']['text'], gens[0]['quantText'])
        # ungated run: verdict without thresholds, exit 0
        out2 = self.dir / 'run2'
        code, stdout, stderr = self.run_cli(self.run_args(out2))
        self.assertEqual(code, 0, stdout + stderr)
        v = replay.load_events(out2 / events.EVENTS_FILE)[-1]
        self.assertEqual((v['gated'], v['passed'], v['exitCode']), (False, None, 0))

    def test_events_do_not_change_any_result_file(self):
        out = self.dir / 'run'
        # --no-cache: fidelity.json's referencePack.cached records run history (miss then
        # hit), not an event-dependent result; both runs must build the pack themselves.
        argv = self.run_args(out, ['--config', str(self.config), '--no-cache'])
        snapshots = []
        for no_events in (True, False):
            if out.exists():
                shutil.rmtree(out)
            args = cli.build_parser().parse_args(argv)
            args.no_events = no_events
            with fake_env(FAKE_QC_NOISE='1.0'), frozen_time(), \
                    contextlib.redirect_stdout(io.StringIO()) as buf:
                code = cli.cmd_run(args, argv)
            snapshots.append((code, buf.getvalue(), tree_bytes(out)))
            self.assertEqual((out / events.EVENTS_FILE).exists(), not no_events)
        (code_a, stdout_a, files_a), (code_b, stdout_b, files_b) = snapshots
        self.assertEqual(code_a, code_b)
        self.assertEqual(sorted(files_a), sorted(files_b))
        for name in files_a:
            if name == 'fidelity.json':
                self.assertEqual(scrub_performance(files_a[name]),
                                 scrub_performance(files_b[name]), name)
            else:
                self.assertEqual(files_a[name], files_b[name], name)
        self.assertIn('report.json', files_a)
        strip = [ln for ln in stdout_a.splitlines() if '(' not in ln]   # drop timing suffixes
        self.assertEqual(strip, [ln for ln in stdout_b.splitlines() if '(' not in ln])

    def test_caller_emitter_sees_the_run_and_can_cancel_it(self):
        out = self.dir / 'run'
        argv = self.run_args(out, ['--config', str(self.config)])
        em = events.Emitter()
        q = em.subscribe()
        with fake_env(FAKE_QC_NOISE='0'), contextlib.redirect_stdout(io.StringIO()):
            code = cli.cmd_run(cli.build_parser().parse_args(argv), argv, emitter=em)
        self.assertFalse(em.closed)          # the caller owns it
        live = []
        while not q.empty():
            live.append(q.get_nowait())
        self.assertEqual(live, replay.load_events(out / events.EVENTS_FILE))
        self.assertEqual(live[-1]['exitCode'], code)
        em.close()
        # cancel from a listener at the first position: the run stops with an error event
        out2 = self.dir / 'run2'
        argv = self.run_args(out2)
        em = events.Emitter()
        em.add_listener(lambda e: e['type'] == 'position' and em.cancel.set())
        with fake_env(FAKE_QC_NOISE='0', FAKE_QC_STREAM_DELAY='0.02'), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(scorer.ScorerError) as ctx:
                cli.cmd_run(cli.build_parser().parse_args(argv), argv, emitter=em)
        self.assertIn('cancelled', str(ctx.exception))
        evs = replay.load_events(out2 / events.EVENTS_FILE)
        self.assertEqual([e['type'] for e in evs].count('position'), 1)
        self.assertEqual((evs[-1]['type'], evs[-1]['cancelled']), ('error', True))
        self.assertFalse((out2 / 'fidelity.json').exists())

    def test_failed_run_ends_with_an_error_event(self):
        out = self.dir / 'run'
        code, _, stderr = self.run_cli(self.run_args(out), env={'FAKE_QC_FAULT': 'exit1'})
        self.assertEqual(code, 2)
        evs = replay.load_events(out / events.EVENTS_FILE)
        self.assertEqual((evs[0]['type'], evs[1]['status'], evs[-1]['type']), ('run_start', 'start', 'error'))
        # lines streamed before qc_logits exited 1 may already have produced progress events
        self.assertTrue(all(e['type'] == 'stage' and e['stage'] == 'refpack' for e in evs[1:-1]))
        self.assertIn('exited 1', evs[-1]['message'])
        self.assertFalse(evs[-1]['cancelled'])

    def test_multi_backend_run_compares_devices(self):
        out = self.dir / 'run'
        with mock.patch('quantcheck.engine.gpu_info', return_value=GPU):
            code, stdout, stderr = self.run_cli(
                self.run_args(out, ['--config', str(self.config), '--backends', 'cuda,cpu'], backend=False),
                env={'FAKE_QC_ENV_NOISE': '2.0'})
        self.assertEqual(code, 0, stdout + stderr)
        for name in ('fidelity.json', 'outcomes.json', 'run.json', 'report.json', 'receipt.json'):
            self.assertTrue((out / name).is_file(), name)
            self.assertTrue((out / 'backends' / 'cpu' / name).is_file(), name)
        top = json.loads((out / 'fidelity.json').read_text(encoding='utf-8'))
        sub = json.loads((out / 'backends' / 'cpu' / 'fidelity.json').read_text(encoding='utf-8'))
        self.assertEqual(top['variants'][0]['referencePack']['engine']['backend'], 'CUDA')
        self.assertEqual(sub['variants'][0]['referencePack']['engine']['backend'], 'CPU')
        run_meta = json.loads((out / 'backends' / 'cpu' / 'run.json').read_text(encoding='utf-8'))
        self.assertEqual((run_meta['backend'], run_meta['backends']), ('cpu', ['cuda', 'cpu']))
        dev = json.loads((out / 'devices.json').read_text(encoding='utf-8'))
        self.assertEqual(dev['format'], 'quantcheck-devices/1')
        self.assertEqual((dev['backends'], dev['primary']), (['cuda', 'cpu'], 'cuda'))
        self.assertEqual(dev['runs']['cpu']['dir'], 'backends/cpu')
        self.assertEqual(dev['runs']['cuda']['report'], 'report.json')
        self.assertEqual(dev['runs']['cpu']['engine']['backend'], 'CPU')
        # reference greedy streams compared prompt by prompt
        _, cuda_pack = refpack.load_refpack(out / 'refpack')
        _, cpu_pack = refpack.load_refpack(out / 'backends' / 'cpu' / 'refpack')
        ref = dev['reference']['cpu']
        common = 0
        for pi, label in enumerate(['p0', 'p1']):
            a = [int(t) for t in cuda_pack['token'][cuda_pack['prompt_index'] == pi]]
            b = [int(t) for t in cpu_pack['token'][cpu_pack['prompt_index'] == pi]]
            div = outcomes.first_divergence(a, b)
            self.assertEqual(ref['firstDivergence'][label], div['position'])
            common += len(a) if div['position'] is None else div['position']
        self.assertEqual((ref['commonPrefixPositions'], ref['positions']), (common, 6))
        for name in ('Q8_0', 'Q4_K_M'):
            row = dev['quants'][name]['backends']
            self.assertEqual(row['cpu']['meanKld'],
                             sub['variants'][0]['quants'][name]['metrics']['kld']['mean'])
            self.assertEqual(row['cuda']['meanKld'],
                             top['variants'][0]['quants'][name]['metrics']['kld']['mean'])
            agree = dev['quants'][name]['outcomeAgreement']['cpu']['mini-qa']
            self.assertEqual(agree['cases'], 2)
        v = dev['verdict']
        self.assertEqual(set(v['backends']), {'cuda', 'cpu'})
        self.assertEqual(v['exitCode'], code)
        passing = {n for n in ('Q8_0', 'Q4_K_M')
                   if all(dev['quants'][n]['backends'][b]['passed'] for b in ('cuda', 'cpu'))}
        self.assertEqual({n for n, q in v['quants'].items() if q['passed']}, passing)
        evs = replay.load_events(out / events.EVENTS_FILE)
        self.assertEqual(evs[0]['backends'], ['cuda', 'cpu'])
        self.assertEqual({e['backend'] for e in evs if e['type'] == 'position'}, {'cuda', 'cpu'})
        last = dict(evs[-1])
        for key in ('type', 'seq', 't'):
            last.pop(key)
        self.assertEqual(last, v)
        self.assertIn('wrote', stdout)
        self.assertIn('devices.json', stdout)
        # the secondary backend is a complete run: its receipt verifies and report reruns
        code, stdout, stderr = self.run_cli(['verify-receipt', '--receipt',
                                             str(out / 'backends' / 'cpu' / 'receipt.json')])
        self.assertEqual(code, 0, stdout + stderr)
        code, stdout, stderr = self.run_cli(['report', '--run', str(out / 'backends' / 'cpu'),
                                             '--config', str(self.config)] + self.common())
        self.assertEqual(code, 0, stdout + stderr)
        # its numbers equal a plain single-backend CPU run
        single = self.dir / 'single'
        code, _, stderr = self.run_cli(self.run_args(single), env={'FAKE_QC_ENV_NOISE': '2.0'})
        self.assertEqual(code, 0, stderr)
        alone = json.loads((single / 'fidelity.json').read_text(encoding='utf-8'))
        for name in ('Q8_0', 'Q4_K_M'):
            self.assertEqual(alone['variants'][0]['quants'][name]['metrics'],
                             sub['variants'][0]['quants'][name]['metrics'])

    def test_backends_flag_fails_closed(self):
        out = self.dir / 'run'
        for extra, msg in ((['--backends', 'cuda,cuda'], 'duplicate'),
                           (['--backends', 'vulkan'], 'unknown backend'),
                           (['--backends', ' , '], 'empty')):
            code, _, stderr = self.run_cli(self.run_args(out, extra, backend=False))
            self.assertEqual(code, 2, extra)
            self.assertIn(msg, stderr)
        code, _, stderr = self.run_cli(self.run_args(out, ['--backends', 'cpu']))   # plus --backend cpu
        self.assertEqual(code, 2)
        self.assertIn('not both', stderr)
        self.assertFalse((out / events.EVENTS_FILE).exists())


if __name__ == '__main__':
    unittest.main()

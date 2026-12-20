"""Tests for decode speed and peak memory: engine timing, perf.MemorySampler,
fidelity.json performance blocks, the 'performance' event and the TUI state API.

No model and no GPU: test/fake_qc_logits.py stands in for qc_logits.
"""
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import test_cli as tc  # noqa: E402
from quantcheck import engine, events, perf, replay  # noqa: E402
from quantcheck.tui import state as tstate  # noqa: E402

FAKE_BIN = tc.FAKE_BIN
K = 4
PERF_KEYS = {'tokensPerSecond', 'decodeTokens', 'decodeSeconds', 'peakMemoryBytes',
             'memoryKind', 'sizeBytes'}


class TmpDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-perf-')
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def gen_prompts(self, count=2):
        p = self.dir / 'gen.json'
        p.write_text(json.dumps({'prompts': [{'id': f'p{i}', 'prompt': f'prompt {i}'}
                                             for i in range(count)]}), encoding='utf-8')
        return p


class TestEngineTiming(TmpDir):
    def run_gen(self, steps=4, count=2, **kw):
        return engine.run(FAKE_BIN, 'gen', 'cache/BF16.gguf', self.gen_prompts(count),
                          self.dir / 'gen.jsonl', k=K, steps=steps, threads=8, ngl=0, **kw)

    def test_streamed_run_has_decode_timing(self):
        with mock.patch.dict(os.environ, {'FAKE_QC_STREAM_DELAY': '0.01'}):
            parsed = self.run_gen(on_record=lambda r: None)
        timing = parsed['timing']
        self.assertEqual(set(timing), {'decodeTokens', 'decodeSeconds', 'tokensPerSecond',
                                       'wallSeconds'})
        self.assertEqual(timing['decodeTokens'], len(parsed['positions']))
        self.assertEqual(timing['decodeTokens'], 8)
        self.assertGreater(timing['decodeSeconds'], 0)
        self.assertAlmostEqual(timing['tokensPerSecond'],
                               timing['decodeTokens'] / timing['decodeSeconds'], places=6)
        self.assertGreaterEqual(timing['wallSeconds'], timing['decodeSeconds'])

    def test_single_position_is_none_safe(self):
        parsed = self.run_gen(steps=1, count=1, on_record=lambda r: None)
        timing = parsed['timing']
        self.assertEqual(timing['decodeTokens'], 1)
        self.assertIsNone(timing['decodeSeconds'])
        self.assertIsNone(timing['tokensPerSecond'])
        self.assertGreaterEqual(timing['wallSeconds'], 0)

    def test_non_streamed_run_has_no_timing(self):
        parsed = self.run_gen()
        self.assertNotIn('timing', parsed)

    def test_timing_spans_header_to_end_and_sampler_accepts_backend_names(self):
        stream = types.SimpleNamespace(pos_count=8, first_pos=12.0, last_pos=12.5, header_at=10.0, end_at=12.0)
        timing = engine.decode_timing(stream, 3.0)
        self.assertEqual((timing['decodeSeconds'], timing['tokensPerSecond']), (2.0, 4.0))
        self.assertEqual(perf.MemorySampler('cuda').kind, 'vram')
        self.assertIn(perf.MemorySampler('cpu').kind, ('rss', None))

    def test_decode_timing_zero_span(self):
        stream = types.SimpleNamespace(pos_count=3, first_pos=10.0, last_pos=10.0)
        timing = engine.decode_timing(stream, 2.0)
        self.assertEqual(timing['decodeTokens'], 3)
        self.assertEqual(timing['decodeSeconds'], 0.0)
        self.assertIsNone(timing['tokensPerSecond'])
        self.assertEqual(timing['wallSeconds'], 2.0)
        empty = types.SimpleNamespace(pos_count=0, first_pos=None, last_pos=None)
        self.assertEqual(engine.decode_timing(empty, -1.0)['wallSeconds'], 0.0)


class VramRunner:
    def __init__(self, values):
        self.values, self.calls = list(values), 0
        self.lock = threading.Lock()

    def __call__(self, cmd):
        self.assert_cmd = cmd
        with self.lock:
            v = self.values[min(self.calls, len(self.values) - 1)]
            self.calls += 1
        return None if v is None else f'{v}\n'


class TestMemorySampler(unittest.TestCase):
    def test_vram_peak_minus_baseline(self):
        runner = VramRunner([100, 120, 180, 150])
        with perf.MemorySampler('vram', interval=0.005, runner=runner) as s:
            time.sleep(0.08)
        self.assertEqual(s.peak, 80 * perf.MIB)
        self.assertEqual(s.measured_kind, 'vram')
        self.assertGreaterEqual(runner.calls, 4)

    def test_vram_failure_is_none(self):
        with perf.MemorySampler('vram', interval=0.005, runner=VramRunner([None])) as s:
            time.sleep(0.02)
        self.assertIsNone(s.peak)
        self.assertIsNone(s.measured_kind)

    def test_read_vram_sums_gpus(self):
        res = types.SimpleNamespace(returncode=0, stdout='100\n250\n')
        with mock.patch.object(perf.subprocess, 'run', return_value=res) as run:
            self.assertEqual(perf.read_vram_mib(), 350.0)
        cmd = run.call_args[0][0]
        self.assertEqual(cmd[0], 'nvidia-smi')
        self.assertIn('--query-gpu=memory.used', cmd)
        with mock.patch.object(perf.subprocess, 'run', side_effect=OSError('missing')):
            self.assertIsNone(perf.read_vram_mib())
        bad = types.SimpleNamespace(returncode=1, stdout='')
        with mock.patch.object(perf.subprocess, 'run', return_value=bad):
            self.assertIsNone(perf.read_vram_mib())

    @staticmethod
    def fake_psutil(children=(100, 200)):
        mod = types.ModuleType('psutil')

        class NoSuchProcess(Exception):
            pass

        class AccessDenied(Exception):
            pass

        class ZombieProcess(Exception):
            pass

        class Proc:
            def __init__(self, rss, kids=()):
                self.rss, self.kids = rss, list(kids)

            def memory_info(self):
                return types.SimpleNamespace(rss=self.rss)

            def children(self, recursive=False):
                return list(self.kids)

        mod.NoSuchProcess, mod.AccessDenied, mod.ZombieProcess = NoSuchProcess, AccessDenied, ZombieProcess
        mod.Process = lambda pid=None: (Proc(1000, [Proc(r) for r in children]) if pid is None
                                        else Proc(5000, [Proc(r) for r in children]))
        return mod

    def test_rss_sums_child_processes(self):
        mod = self.fake_psutil()
        with mock.patch.dict(sys.modules, {'psutil': mod}):
            self.assertEqual(perf.read_rss_bytes(), 300)
            self.assertEqual(perf.read_rss_bytes(pid=42), 5300)

    def test_rss_peak_sampled(self):
        mod = self.fake_psutil()
        with mock.patch.dict(sys.modules, {'psutil': mod}):
            with perf.MemorySampler('rss', interval=0.005) as s:
                time.sleep(0.03)
        self.assertEqual(s.peak, 300)
        self.assertEqual(s.measured_kind, 'rss')

    def test_rss_without_psutil_is_none(self):
        with mock.patch.dict(sys.modules, {'psutil': None}):
            self.assertIsNone(perf.read_rss_bytes())
        with mock.patch.object(perf, '_has_psutil', lambda: False):
            s = perf.MemorySampler('rss')
            s.start()
            self.assertIsNone(s.stop())
            self.assertIsNone(s.kind)

    def test_none_kind_is_noop(self):
        with perf.MemorySampler(None) as s:
            pass
        self.assertIsNone(s.peak)
        self.assertIsNone(s.measured_kind)

    def test_performance_block_keys_and_math(self):
        block = perf.performance_block(tokens=10, wall_seconds=2.0, peak_bytes=4096,
                                       memory_kind='rss', size_bytes=1024)
        self.assertEqual(set(block), PERF_KEYS)
        self.assertEqual(block['decodeTokens'], 10)
        self.assertEqual(block['decodeSeconds'], 2.0)
        self.assertEqual(block['tokensPerSecond'], 5.0)
        self.assertEqual(block['peakMemoryBytes'], 4096)
        self.assertEqual(block['memoryKind'], 'rss')
        self.assertEqual(block['sizeBytes'], 1024)
        timing = {'decodeTokens': 8, 'decodeSeconds': 0.5, 'tokensPerSecond': 16.0,
                  'wallSeconds': 1.0}
        block = perf.performance_block(tokens=99, wall_seconds=3.0, timing=timing,
                                       peak_bytes=None, memory_kind='vram', size_bytes=7)
        self.assertEqual(block['decodeTokens'], 8)
        self.assertEqual(block['decodeSeconds'], 0.5)
        self.assertEqual(block['tokensPerSecond'], 16.0)
        self.assertIsNone(block['peakMemoryBytes'])
        self.assertIsNone(block['memoryKind'])
        single = perf.performance_block(tokens=1, wall_seconds=0.0, size_bytes=7)
        self.assertIsNone(single['tokensPerSecond'])
        self.assertEqual(single['decodeSeconds'], 0.0)


class TestPerformanceEventAndState(unittest.TestCase):
    def events(self, with_perf=True):
        em = events.Emitter()
        out = []
        em.add_listener(out.append)
        em.emit('run_start', format=events.EVENTS_FORMAT, models={}, reference='BF16',
                quants=['Q8_0'], backends=['cpu'], thresholds={}, provenance={})
        if with_perf:
            em.emit('performance', backend='cpu', quant='BF16', role='reference',
                    tokensPerSecond=20.0, peakMemoryBytes=None, memoryKind=None, sizeBytes=1024)
            em.emit('performance', backend='cpu', quant='Q8_0', role='quant',
                    tokensPerSecond=10.0, peakMemoryBytes=4096, memoryKind='rss', sizeBytes=2048)
        return out

    def test_event_validates(self):
        evs = self.events()
        perf_evs = [e for e in evs if e['type'] == 'performance']
        self.assertEqual(len(perf_evs), 2)
        for ev in perf_evs:
            self.assertEqual(events.validate_event(ev), ev)
        em = events.Emitter()
        base = dict(backend='cpu', quant='Q8_0', role='quant', tokensPerSecond=None,
                    peakMemoryBytes=None, memoryKind=None, sizeBytes=1)
        em.emit('performance', **base)
        for bad in ({'role': 'other'}, {'memoryKind': 'disk'}, {'sizeBytes': -1},
                    {'tokensPerSecond': -1.0}, {'extra': 1}):
            with self.assertRaises(events.EventError, msg=bad):
                em.emit('performance', **{**base, **bad})
        with self.assertRaises(events.EventError):
            em.emit('performance', **{k: v for k, v in base.items() if k != 'sizeBytes'})

    def test_state_api(self):
        evs = self.events()
        st = tstate.RunState()
        for ev in evs:
            st.apply(ev)
        q = st.performance_for(('Q8_0', 'cpu'))
        self.assertIsNotNone(q)
        self.assertEqual(q['role'], 'quant')
        self.assertEqual(q['tokensPerSecond'], 10.0)
        self.assertEqual(q['peakMemoryBytes'], 4096)
        ref = st.reference_performance('cpu')
        self.assertEqual(ref['role'], 'reference')
        self.assertEqual(ref['quant'], 'BF16')
        self.assertIsNone(st.performance_for(('Q8_0', 'cuda')))
        self.assertIsNone(st.reference_performance('cuda'))
        self.assertIsNone(st.performance_for(('BF16', 'cpu')))

    def test_old_recording_without_performance_replays(self):
        evs = self.events(with_perf=False)
        evs.append({'type': 'performance', 'seq': 1, 't': 0.1, 'backend': 'cpu', 'quant': 'Q8_0',
                    'role': 'quant', 'tokensPerSecond': None, 'peakMemoryBytes': None,
                    'memoryKind': None, 'sizeBytes': 1})
        st = tstate.RunState()
        for ev in evs[:1]:
            st.apply(ev)
        self.assertIsNone(st.performance_for(('Q8_0', 'cpu')))
        self.assertIsNone(st.reference_performance('cpu'))
        st.apply(evs[-1])
        self.assertIsNotNone(st.performance_for(('Q8_0', 'cpu')))


class TestFidelityPerformance(TmpDir):
    def test_run_writes_performance_blocks_and_events(self):
        ref = self.dir / 'LFM3-1.7B-BF16.gguf'
        q8 = self.dir / 'LFM3-1.7B-Q8_0.gguf'
        tc.write_mini_gguf(ref)
        tc.write_mini_gguf(q8, pad=4096)
        prompts = self.dir / 'prompts.json'
        prompts.write_text(json.dumps({'prompts': [{'id': 'p0', 'prompt': 'hello world'}]}),
                           encoding='utf-8')
        workload = self.dir / 'mini-qa.jsonl'
        workload.write_text(json.dumps({
            'id': 'c1', 'prompt': 'raw prompt', 'max_tokens': 2,
            'check': {'type': 'regex', 'pattern': '^[a-z]+$'}}) + '\n', encoding='utf-8')
        build = self.dir / 'build'
        build.mkdir()
        (build / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=OFF\n', encoding='utf-8')
        models = self.dir / 'models.json'
        models.write_text(json.dumps({
            'model': 'Fake/LFM3-1.7B', 'repo': 'Fake/LFM3-1.7B-GGUF', 'revision': 'rev1',
            'quants': {'BF16': {'path': ref.as_posix()}, 'Q8_0': {'path': q8.as_posix()}}}),
            encoding='utf-8')
        out = self.dir / 'run'
        argv = ['run', '--models', str(models), '--quants', 'Q8_0', '--prompts', str(prompts),
                '--workloads', str(workload), '--out', str(out), '--k', '4', '--steps', '3',
                '--gen-k', '4', '--backend', 'cpu', '--threads', '4', '--llama-repo', str(ROOT),
                '--build-dir', str(build), '--no-cache', '--bin', FAKE_BIN[0], '--bin', FAKE_BIN[1]]
        code, stdout, stderr = tc.run_cli(
            argv, env={'FAKE_QC_NOISE': '0', 'FAKE_QC_STREAM_DELAY': '0.05'})
        self.assertEqual(code, 0, stdout + stderr)
        fid = json.loads((out / 'fidelity.json').read_text(encoding='utf-8'))
        variant = fid['variants'][0]
        ref_perf = variant['referencePack']['performance']
        q_perf = variant['quants']['Q8_0']['performance']
        for block in (ref_perf, q_perf):
            self.assertEqual(set(block), PERF_KEYS)
            self.assertIsInstance(block['decodeTokens'], int)
            self.assertIn(block['memoryKind'], (None, 'rss'))
            self.assertEqual(block['peakMemoryBytes'] is None, block['memoryKind'] is None)
            if block['peakMemoryBytes'] is not None:
                self.assertIsInstance(block['peakMemoryBytes'], int)
                self.assertGreaterEqual(block['peakMemoryBytes'], 0)
        self.assertEqual(ref_perf['decodeTokens'], 3)
        self.assertEqual(ref_perf['sizeBytes'], ref.stat().st_size)
        self.assertEqual(q_perf['decodeTokens'], 3)
        self.assertEqual(q_perf['sizeBytes'], q8.stat().st_size)
        self.assertGreater(q_perf['tokensPerSecond'], 0)
        self.assertGreater(q_perf['decodeSeconds'], 0)
        evs = replay.load_events(out / events.EVENTS_FILE)
        perf_evs = [e for e in evs if e['type'] == 'performance']
        self.assertEqual(sorted(e['role'] for e in perf_evs), ['quant', 'reference'])
        st = tstate.RunState()
        for ev in evs:
            st.apply(ev)
        self.assertEqual(st.performance_for(('Q8_0', 'cpu'))['role'], 'quant')
        self.assertEqual(st.reference_performance('cpu')['role'], 'reference')


if __name__ == '__main__':
    unittest.main()

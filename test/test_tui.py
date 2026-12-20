"""Tests for phase 8 tui: run state, event sources, export, the Textual app and
the `tui` subcommand (exit codes, missing Textual, no TTY).

No model and no GPU: the app replays the committed fixture
test/fixtures/tui/events.jsonl (made by test/make_tui_fixture.py with the fake
binary) through Textual's App.run_test() pilot; live runs use
test/fake_qc_logits.py. App tests are skipped when Textual is not installed.

    python -m unittest discover -s test -p "test_*.py"
"""
import asyncio
import contextlib
import io
import json
import os
import subprocess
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

import test_cli as tc  # noqa: E402  (mini GGUF writer and in-process CLI runner)
import quantcheck.tui as tui  # noqa: E402
from quantcheck import cli, events, replay  # noqa: E402
from quantcheck.tui import export as texport  # noqa: E402
from quantcheck.tui import sources as tsources  # noqa: E402
from quantcheck.tui import state as tstate  # noqa: E402

FIXTURE = ROOT / 'test' / 'fixtures' / 'tui' / 'events.jsonl'
FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]
HAVE_TEXTUAL = tui.textual_available()
GPU = {'name': 'Fake GPU', 'driver': '1.0'}


def fixture_events():
    return replay.load_events(FIXTURE)


def variant(evs, *, verdict=None, error_at=None, drop_terminal=False):
    """Copy of a recorded run with another verdict, an error after `error_at`
    events, or without its terminal event."""
    evs = [dict(e) for e in evs]
    if verdict is not None:
        evs[-1] = dict(evs[-1], **verdict)
    if error_at is not None:
        evs = evs[:error_at] + [{'type': 'error', 'seq': error_at, 't': evs[error_at - 1]['t'],
                                 'message': 'qc_logits exited with code 3', 'cancelled': False}]
    if drop_terminal:
        evs = evs[:-1]
    return replay.check_sequence(evs)


def failing(evs):
    quants = {q: {'passed': False, 'failures': r['failures'] or [
        {'quant': q, 'metric': 'kld', 'value': 1.0, 'threshold': 0.03, 'backend': 'cuda'}]}
        for q, r in evs[-1]['quants'].items()}
    backends = {b: dict(x, passed=False, smallestQuant=None, exitCode=1)
                for b, x in evs[-1]['backends'].items()}
    return variant(evs, verdict={'passed': False, 'smallestQuant': None, 'exitCode': 1,
                                 'quants': quants, 'backends': backends})


def single_backend(evs):
    """The cuda half of the fixture as a single-backend run."""
    out = []
    for e in evs:
        if e.get('backend') == 'cpu':
            continue
        if e['type'] == 'run_start':
            e = dict(e, backends=['cuda'])
        if e['type'] == 'verdict':
            quants = {q: {'passed': not [f for f in r['failures'] if f.get('backend') == 'cuda'],
                          'failures': [dict((k, v) for k, v in f.items() if k != 'backend')
                                       for f in r['failures'] if f.get('backend') == 'cuda']}
                      for q, r in e['quants'].items()}
            e = dict(e, quants=quants, backends=None)
        out.append(dict(e, seq=len(out)))
    return replay.check_sequence(out)


def write_events(path, evs):
    path.write_text(''.join(json.dumps(e, separators=(',', ':')) + '\n' for e in evs), encoding='utf-8')
    return path


def folded(evs):
    st = tstate.RunState()
    for e in evs:
        st.apply(e)
    return st


def plain(renderable, width=200):
    from rich.console import Console
    con = Console(width=width, record=True, file=io.StringIO(), color_system=None)
    con.print(renderable)
    return con.export_text()


class Cwd:
    """Run from the repo root: the fixture records repo-relative workload paths."""

    def setUp(self):
        self._cwd = os.getcwd()
        os.chdir(ROOT)
        self.addCleanup(os.chdir, self._cwd)


# -------------------------------------------------------------------- state
class TestRunState(Cwd, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.evs = fixture_events()
        self.st = folded(self.evs)

    def test_rows_equal_the_quant_summaries(self):
        summaries = [e for e in self.evs if e['type'] == 'quant_summary']
        self.assertEqual(len(summaries), 6)
        self.assertEqual(self.st.order, [(q, b) for q in ('Q8_0', 'Q5_K_M', 'Q3_K_M') for b in ('cuda', 'cpu')])
        for s in summaries:
            row = self.st.rows[(s['quant'], s['backend'])]
            # live counters (from the position events) equal the summary ...
            self.assertEqual((row.positions, row.agree, row.near, row.confident),
                             (s['positions'], s['agree'], s['nearTie'], s['confident']))
            self.assertAlmostEqual(row.live_mean_kld, s['meanKld'], places=12)
            # ... and the shown values are the summary
            self.assertEqual((row.agreement, row.mean_kld, row.near_tie, row.confident_flips, row.confident_rate),
                             (s['agreement'], s['meanKld'], s['nearTie'], s['confident'], s['confidentRate']))
            done, total = row.progress
            self.assertEqual(done, total)
        self.assertTrue(any(r.near for r in self.st.rows.values()))
        self.assertTrue(any(r.confident for r in self.st.rows.values()))

    def test_regressions_and_gate_per_row(self):
        verdict = self.evs[-1]
        self.assertEqual(self.st.presets, ['qa-exact', 'format-regex'])
        for (q, b), row in self.st.rows.items():
            cases = [e for e in self.evs if e['type'] == 'case' and (e['quant'], e['backend']) == (q, b)]
            for p in self.st.presets:
                self.assertEqual(row.regressions[p], sum(1 for c in cases if c['preset'] == p
                                                         and c['class'] == 'regression'))
            failures = [f for f in verdict['quants'][q]['failures'] if f['backend'] == b]
            self.assertEqual(row.passed, not failures)
            self.assertEqual(row.failures, failures)
        self.assertEqual((self.st.rows[('Q5_K_M', 'cuda')].passed, self.st.rows[('Q5_K_M', 'cpu')].passed),
                         (False, True))
        self.assertEqual(self.st.exit_code, 0)
        self.assertEqual(self.st.model_name(), 'LFM3-1.7B')

    def test_flip_filters_and_case_order(self):
        key = ('Q3_K_M', 'cuda')
        every = self.st.flips_for(key, 'all')
        conf = self.st.flips_for(key, 'confident')
        near = self.st.flips_for(key, 'near_tie')
        self.assertEqual(len(every), len(conf) + len(near))
        self.assertEqual((len(conf), len(near)), (self.st.rows[key].confident, self.st.rows[key].near))
        self.assertTrue(conf and near)
        self.assertEqual(every[:len(conf)], conf)                     # confident first
        self.assertTrue(all(f['flip'] == 'confident' for f in conf))
        self.assertEqual([f['refMargin'] for f in conf], sorted((f['refMargin'] for f in conf), reverse=True))
        with self.assertRaises(ValueError):
            self.st.flips_for(key, 'nope')
        cases = self.st.cases_for(key)
        regressions = self.st.cases_for(key, 'regressions')
        self.assertEqual(cases[:len(regressions)], regressions)
        self.assertTrue(regressions and all(c['class'] == 'regression' for c in regressions))
        mixed = 0
        for k in self.st.order:                                       # diverged before identical
            order = [(tstate.CLASS_ORDER[c['class']], c['firstDivergence'] is None) for c in self.st.cases_for(k)]
            self.assertEqual(order, sorted(order), k)
            mixed += len({(cls, ident) for cls, ident in order if cls == 3}) == 2
        self.assertTrue(mixed)

    def test_verdict_bar_names_each_backends_pick(self):
        from quantcheck.tui import render as R
        v = self.evs[-1]
        text = plain(R.verdict_bar(self.st, True))
        self.assertIn('passing on every backend Q8_0', text)
        for b, x in v['backends'].items():
            self.assertIn(f"{b} PASS ({x['smallestQuant']})", text)
        one = plain(R.verdict_bar(folded(single_backend(self.evs)), True))
        self.assertNotIn('every backend', one)

    def test_context_and_token_text(self):
        f = self.st.flips_for(('Q3_K_M', 'cuda'))[0]
        before = [p for p in self.st.positions_of(('Q3_K_M', 'cuda'), f['prompt']) if p['index'] < f['index']]
        self.assertEqual(self.st.context_of(f), ''.join(tstate.token_text(p) for p in before))
        p = dict(f, token=f['refTop']['ids'][1])
        self.assertEqual(tstate.token_text(p), f['refTop']['text'][1])
        self.assertIsNone(tstate.token_text(dict(f, token=999999)))

    def test_device_comparison(self):
        dev = self.st.devices()
        self.assertEqual((dev['primary'], dev['others']), ('cuda', ['cpu']))
        pos = [e for e in self.evs if e['type'] == 'position']
        for d in dev['quants']:
            a = {(e['prompt'], e['index']): e for e in pos if (e['quant'], e['backend']) == (d['quant'], 'cuda')}
            b = {(e['prompt'], e['index']): e for e in pos if (e['quant'], e['backend']) == (d['quant'], 'cpu')}
            comparable = same = 0
            for prompt in sorted({k[0] for k in a}):
                for i in sorted(k[1] for k in a if k[0] == prompt):
                    comparable += 1
                    same += a[(prompt, i)]['quantToken'] == b[(prompt, i)]['quantToken']
                    if a[(prompt, i)]['token'] != b[(prompt, i)]['token']:
                        break
            self.assertEqual((d['comparable'], d['sameTop1'], len(d['disagreements'])),
                             (comparable, same, comparable - same))
            self.assertIsNone(d['aboveFloor'])
        ref = dev['reference']['cpu']
        self.assertEqual((ref['positions'], ref['prompts']), (12, 2))
        self.assertLess(ref['common'], ref['positions'])              # fixture: one prompt diverges
        floor = {'flipMaxMargin': 0.18, 'kldMeanMax': 1e-4}
        dev = self.st.devices(floor)
        for d in dev['quants']:
            margins = [x['margin'] for x in d['disagreements']]
            self.assertEqual(d['aboveFloor'], sum(1 for m in margins if m > 0.18))
            self.assertEqual(d['kldWithinFloor'], d['deltaKld'] <= 1e-4)
        self.assertIsNone(folded(single_backend(self.evs)).devices())

    def test_trim_tops_keeps_what_the_tui_shows(self):
        trimmed = replay.trim_tops(self.evs)
        self.assertEqual(replay.parse_events(replay.dump_events(trimmed)), trimmed)
        self.assertLess(len(replay.dump_events(trimmed)), len(replay.dump_events(self.evs)))
        st = folded(trimmed)
        for key, row in self.st.rows.items():
            other = st.rows[key]
            self.assertEqual((other.summary, other.positions, other.agree, other.near, other.confident,
                              other.regressions, other.passed, other.failures),
                             (row.summary, row.positions, row.agree, row.near, row.confident,
                              row.regressions, row.passed, row.failures))
            self.assertEqual(st.flips_for(key), self.st.flips_for(key))       # flips keep their top-5
            self.assertEqual(st.cases_for(key), self.st.cases_for(key))
            for prompt in self.st.prompts_of(key):
                self.assertEqual([tstate.token_text(p) for p in st.positions_of(key, prompt)],
                                 [tstate.token_text(p) for p in self.st.positions_of(key, prompt)])
        floor = {'flipMaxMargin': 0.18, 'kldMeanMax': 1e-4}
        self.assertEqual(st.devices(floor), self.st.devices(floor))           # quant top-2 kept
        self.assertEqual(st.verdict, self.st.verdict)
        agree = [e for e in trimmed if e['type'] == 'position' and e['flip'] is None
                 and e['token'] == e['refToken'] == e['quantToken']]
        self.assertTrue(agree)
        self.assertTrue(all(len(e['refTop']['ids']) == 1 and len(e['quantTop']['logprobs']) == 2
                            for e in agree))
        with self.assertRaises(events.EventError):
            replay.trim_tops(self.evs, quant_keep=1)

    def test_gate_text_lists_only_the_run_presets(self):
        from quantcheck.tui import render as R
        thr = dict(self.st.thresholds, maxOutcomeRegressions={
            'default': 0, 'presets': {'qa-exact': 8, 'format-regex': 0, 'tool-calls': 3}})
        self.st.start = dict(self.st.start, thresholds=thr)
        text = R.thresholds_text(self.st).plain
        self.assertIn('regressions ≤ 0 (qa-exact ≤ 8)', text)
        self.assertNotIn('tool-calls', text)                          # not a preset of this run
        self.assertNotIn('format-regex ≤', text)                      # same as the default

    def test_exit_codes_and_order(self):
        self.assertEqual(folded(failing(self.evs)).exit_code, 1)
        st = folded(variant(self.evs, error_at=40))
        self.assertEqual((st.exit_code, st.error['message']), (2, 'qc_logits exited with code 3'))
        self.assertEqual(folded(variant(self.evs, drop_terminal=True)).exit_code, 2)
        with self.assertRaises(events.EventError):
            tstate.RunState().apply(self.evs[1])


class TestCaseDetail(unittest.TestCase):
    """Outcome case drill-down text (the alarm-08 regression of the demo replay)."""
    CASE = {'class': 'regression', 'quant': 'Q3_K_M', 'backend': 'cuda', 'preset': 'tool-calls',
            'id': 'alarm-08', 'refPass': True, 'quantPass': False, 'firstDivergence': 9,
            'divergenceKind': 'token', 'refMargin': 2.930357,
            'refText': '<tool_call>\n<function=set_alarm>\n<parameter=time>\n18:20\n</parameter>',
            'quantText': '<tool_call>\n<function=set_alarm>\n<parameter=label>\npick up kids"\n</parameter>'}

    def test_divergence_shows_the_differing_text(self):
        from quantcheck.tui import render as R
        line = R.divergence_line(self.CASE).plain
        self.assertEqual(line, 'diverges  at generated token 9, first different text "time>…" vs "label>…", '
                               'reference margin 2.930 nats')
        ends = dict(self.CASE, divergenceKind='length', refMargin=None, quantText=self.CASE['refText'][:20])
        self.assertEqual(R.divergence_line(ends).plain, 'diverges  at generated token 9: the quant output ends there')
        same = dict(self.CASE, firstDivergence=None, divergenceKind='identical', refMargin=None)
        self.assertEqual(R.divergence_line(same).plain, 'diverges  never: identical generations')
        self.assertEqual(R.diff_snippet('ab\ncd', 2), '"⏎…"')
        self.assertEqual(R.diff_snippet('abc', 3), '⟨end⟩')
        self.assertEqual(R.diff_snippet('x' * 20, 0), '"' + 'x' * 12 + '…"')
        self.assertEqual(R.diff_snippet('abc', 1), '"bc"')
        self.assertEqual((R.case_row(self.CASE)[5], R.case_row(ends)[5], R.case_row(same)[5]),
                         ('tok 9', 'tok 9 (ends)', '—'))

    def test_recomputed_reason_source_on_its_own_line(self):
        from quantcheck.tui import render as R
        reason = 'arguments {"label": "pick up kids\\"", "time": "18:20"} != {"label": "pick up kids", "time": "18:20"}'
        text = plain(R.case_detail(self.CASE, {'type': 'tool_call'}, {'ref': 'tool call matched', 'quant': reason},
                                   None, ('quant',)), width=146)
        lines = [line.rstrip() for line in text.splitlines()]
        i = next(n for n, line in enumerate(lines) if line.startswith('quant '))
        self.assertTrue(lines[i].endswith(reason), lines[i])                 # one line at 150 columns
        self.assertEqual(lines[i + 1].strip(), '(recomputed from the event text)')
        self.assertEqual(text.count('recomputed'), 1)                        # ref reason: from outcomes.json
        self.assertNotIn('recomputed', plain(R.case_detail(self.CASE, None, {'quant': reason})))


# ------------------------------------------------------------------ sources
class TestSources(unittest.TestCase):
    def drain(self, q, timeout=10):
        got, end = [], time.monotonic() + timeout
        while time.monotonic() < end:
            ev = q.get(timeout=timeout)
            if ev is None:
                return got
            got.append(ev)
        self.fail('source did not finish')

    def test_replay_source_plays_restarts_and_stops(self):
        evs = fixture_events()
        src = tsources.ReplaySource(evs, speed=None)
        self.assertEqual(self.drain(src.start()), evs)
        self.assertEqual(self.drain(src.start()), evs)               # r: again from the start
        self.assertEqual(src.exit_code, 0)
        slow = tsources.ReplaySource(evs, speed=1e-6, max_delay=30)    # pauses of 30 s
        q = slow.start()
        self.assertEqual(q.get(timeout=5), evs[0])
        t0 = time.monotonic()
        slow.stop(wait=True)                                            # wakes the pause
        self.assertLess(time.monotonic() - t0, 5)
        rest = self.drain(q, timeout=5)
        self.assertLess(len(rest), len(evs) - 1)
        self.assertEqual(tsources.ReplaySource(failing(evs)).exit_code, 1)
        self.assertEqual(tsources.ReplaySource(variant(evs, error_at=10)).exit_code, 2)
        with self.assertRaises(events.EventError):
            tsources.ReplaySource(evs[1:])

    def test_live_source_runs_execute_in_a_thread(self):
        evs = fixture_events()

        def execute(ctx, emitter):
            for e in evs[:3]:
                emitter.emit(e['type'], **{k: v for k, v in e.items() if k not in ('type', 'seq', 't')})
            return 1

        src = tsources.LiveSource({}, execute)
        got = self.drain(src.start())
        self.assertEqual([e['type'] for e in got], [e['type'] for e in evs[:3]])
        src.stop(wait=True)
        self.assertEqual((src.exit_code, src.failure), (1, None))
        with self.assertRaises(RuntimeError):
            src.start()

        def broken(ctx, emitter):
            raise cli.CliError('reference model not found')

        src = tsources.LiveSource({}, broken)
        self.assertEqual(self.drain(src.start()), [])
        src.stop(wait=True)
        self.assertEqual((src.exit_code, src.failure), (2, 'reference model not found'))


# -------------------------------------------------------------- fake runs
class FakeRun(Cwd):
    """Mini GGUFs, prompts, a workload and thresholds for live runs with the fake binary."""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-tui-')
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.ref = self.dir / 'LFM3-1.7B-BF16.gguf'
        tc.write_mini_gguf(self.ref)
        tc.write_mini_gguf(self.dir / 'LFM3-1.7B-Q4_K_M.gguf')
        tc.write_mini_gguf(self.dir / 'LFM3-1.7B-Q8_0.gguf', pad=4096)
        self.prompts = self.dir / 'prompts.json'
        self.prompts.write_text(json.dumps({'prompts': [{'id': 'p0', 'prompt': 'hello world'},
                                                        {'id': 'p1', 'prompt': 'second prompt'}]}),
                                encoding='utf-8')
        self.workload = self.dir / 'mini-qa.jsonl'
        check = {'type': 'regex', 'pattern': '^[a-z]+$'}
        self.workload.write_text(''.join(json.dumps(c) + '\n' for c in [
            {'id': 'c1', 'messages': [{'role': 'user', 'content': 'say hi'}], 'max_tokens': 4, 'check': check},
            {'id': 'c2', 'prompt': 'raw prompt', 'max_tokens': 3, 'check': check}]), encoding='utf-8')
        (self.dir / 'build').mkdir()
        (self.dir / 'build' / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')
        self.models = self.dir / 'models.json'
        self.models.write_text(json.dumps({'model': 'Fake/LFM3-1.7B', 'quants': {
            'BF16': {'path': self.ref.as_posix()},
            'Q4_K_M': {'path': (self.dir / 'LFM3-1.7B-Q4_K_M.gguf').as_posix()},
            'Q8_0': {'path': (self.dir / 'LFM3-1.7B-Q8_0.gguf').as_posix()}}}), encoding='utf-8')
        self.config = self.dir / 'quantcheck.toml'
        self.config.write_text('max_kld = 0.02\nmax_confident_flip_rate = 0.01\nmax_outcome_regressions = 1\n',
                               encoding='utf-8')
        self.out = self.dir / 'run'
        self._env = dict(os.environ)
        os.environ['FAKE_QC_NOISE'] = '0'
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        os.environ.clear()
        os.environ.update(self._env)

    def run_args(self, cmd='run', extra=()):
        return [cmd, '--models', str(self.models), '--quants', 'Q8_0,Q4_K_M', '--prompts', str(self.prompts),
                '--workloads', str(self.workload), '--out', str(self.out), '--k', '4', '--steps', '3',
                '--gen-k', '4', '--backend', 'cpu', '--threads', '4', '--llama-repo', str(ROOT),
                '--build-dir', str(self.dir / 'build'), '--bin', FAKE_BIN[0], '--bin', FAKE_BIN[1],
                '--config', str(self.config)] + list(extra)


class TestExport(FakeRun, unittest.TestCase):
    def test_thresholds_fail_closed(self):
        thr = fixture_events()[0]['thresholds']
        self.assertEqual(texport.checked_thresholds(thr)['maxKld'], thr['maxKld'])
        none = dict(thr, maxKld=None, maxConfidentFlipRate=None,
                    maxOutcomeRegressions={'default': None, 'presets': {}}, requireTemplateMatch=False)
        for bad, msg in ((none, 'no thresholds'), (dict(thr, maxKld='x'), 'invalid'),
                         (dict(thr, maxKld=-1.0), 'invalid'), ({'maxKld': 0.1}, 'invalid'),
                         (None, 'no thresholds')):
            with self.assertRaises(texport.ExportError) as ctx:
                texport.checked_thresholds(bad)
            self.assertIn(msg, str(ctx.exception))

    def test_export_writes_report_html_and_receipt(self):
        code, out, err = tc.run_cli(self.run_args(), env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, out + err)
        start = replay.load_events(self.out / events.EVENTS_FILE)[0]
        dest = self.dir / 'export'
        with contextlib.redirect_stdout(io.StringIO()):
            res = texport.export_run(self.out, ['cpu'], dest, start['thresholds'], binary=FAKE_BIN)
        self.assertEqual([r['backend'] for r in res], ['cpu'])
        for name in ('report.json', 'report.html', 'receipt.json'):
            self.assertTrue((dest / name).is_file(), name)
        mine = json.loads((dest / 'report.json').read_text(encoding='utf-8'))
        theirs = json.loads((self.out / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(mine['verdict'], theirs['verdict'])
        rc = json.loads((dest / 'receipt.json').read_text(encoding='utf-8'))
        labels = [c['label'] for c in rc['commands']]
        self.assertEqual((labels[0], labels[-2], labels[-1]), ('run', 'report', 'verify-receipt'))
        code, out, err = tc.run_cli(['verify-receipt', '--receipt', str(dest / 'receipt.json')])
        self.assertEqual(code, 0, out + err)
        with self.assertRaises(texport.ExportError) as ctx:
            texport.export_run(self.dir / 'nothing', ['cpu'], dest, start['thresholds'], binary=FAKE_BIN)
        self.assertIn('fidelity.json not found', str(ctx.exception))
        with self.assertRaises(texport.ExportError):
            texport.export_run(self.out, ['cpu'], dest, start['thresholds'], binary=None)


# ---------------------------------------------------------------------- app
def replay_opts(evs_path, **extra):
    evs = replay.load_events(evs_path) if isinstance(evs_path, Path) else evs_path
    opts = {'mode': 'replay', 'origin': evs_path if isinstance(evs_path, Path) else None,
            'runDir': evs_path.parent if isinstance(evs_path, Path) else Path('.'), 'speed': None,
            'rerunSpeed': None, 'thresholds': evs[0]['thresholds'],
            'binary': evs[0]['provenance']['binary'], 'noiseFloor': None, 'noiseFloorPath': None,
            'noiseNote': None, 'exportDir': Path(tempfile.gettempdir()) / 'qc-tui-unused',
            'exitOnDone': False, 'exitHold': 0}
    opts.update(extra)
    return evs, opts


def quiet(app):
    """Headless Textual echoes captured prints to sys.__stdout__; keep test output clean."""
    app._original_stdout = app._original_stderr = io.StringIO()
    return app


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class TestApp(Cwd, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 5    # debug loop: no slow-callback noise

    def app_for(self, evs=None, speed=None, **opts):
        from quantcheck.tui.app import QuantCheckApp
        evs, o = replay_opts(evs if evs is not None else FIXTURE, **opts)
        return quiet(QuantCheckApp(tsources.ReplaySource(evs, speed=speed, origin=o['origin']), o))

    async def finish(self, pilot, app, timeout=20):
        end = time.monotonic() + timeout
        while not app.finished:
            if time.monotonic() > end:
                self.fail('replay did not finish')
            await pilot.pause(0.05)
        await pilot.pause()

    def grid(self, app):
        from textual.widgets import DataTable
        return app.query_one('#grid', DataTable)

    async def select(self, pilot, app, key):
        self.grid(app).move_cursor(row=app.state.order.index(key))
        await pilot.pause()
        self.assertEqual(app.selected, key)

    async def check_grid(self, size, wide):
        from quantcheck.tui import render as R
        app = self.app_for()
        async with app.run_test(size=size) as pilot:
            await self.finish(pilot, app)
            table = self.grid(app)
            self.assertEqual(table.row_count, 6)
            evs = app.state.events
            for s in (e for e in evs if e['type'] == 'quant_summary'):
                rk = f"{s['quant']}|{s['backend']}"
                self.assertEqual(table.get_cell(rk, 'top1').plain, f"{s['agreement'] * 100:5.1f}%")
                self.assertEqual(table.get_cell(rk, 'kld').plain.split()[-1], R.fmt_kld(s['meanKld']))
                self.assertEqual(table.get_cell(rk, 'near').plain, str(s['nearTie']))
                self.assertEqual(table.get_cell(rk, 'conf').plain, str(s['confident']))
                row = app.state.rows[(s['quant'], s['backend'])]
                self.assertEqual(table.get_cell(rk, 'gate').plain.strip(), 'PASS' if row.passed else 'FAIL')
                regs = [str(row.regressions[p]) for p in app.state.presets]
                if wide:
                    self.assertEqual([table.get_cell(rk, f'p:{p}').plain for p in app.state.presets], regs)
                else:
                    self.assertEqual(table.get_cell(rk, 'regr').plain, '·'.join(regs))
            verdict = plain(app.query_one('#verdict').content)
            self.assertIn('PASS', verdict)
            self.assertIn('smallest passing quant Q8_0', verdict)
            self.assertIn('exit 0', verdict)
            header = plain(app.query_one('#header').content)
            for text in ('LFM3-1.7B', 'Fake GPU (fixture)', 'llama.cpp', 'KLD ≤ 0.03'):
                self.assertIn(text, header)
            await pilot.press('q')
        self.assertEqual(app.final_exit_code(), 0)

    async def test_grid_equals_event_summaries_narrow(self):
        await self.check_grid((100, 30), wide=False)

    async def test_grid_equals_event_summaries_wide(self):
        await self.check_grid((160, 40), wide=True)

    async def test_token_strip_and_panels(self):
        app = self.app_for()
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            await self.select(pilot, app, ('Q3_K_M', 'cuda'))
            key, prompt = app.strip_view()
            positions = app.state.positions_of(key, prompt)
            from quantcheck.tui import render as R
            text = plain(app.query_one('#strip').content)
            strip = R.token_strip(positions)
            self.assertEqual(strip.plain, ''.join(R.visible(tstate.token_text(p)) for p in positions))
            self.assertIn(strip.plain.strip(), text.replace('\n', ''))
            self.assertEqual([str(s.style) for s in strip.spans],
                             [R.FLIP_STYLE[p['flip']] for p in positions])   # agree / near-tie / confident
            self.assertIn('fails:', text)
            # The overview is opt-in; it no longer crowds the single-prompt view.
            self.assertNotIn('conf near  continuation', text)
            await pilot.press('p')
            lines = plain(app.query_one('#strip').content).splitlines()
            head = next(i for i, ln in enumerate(lines) if 'conf near  continuation' in ln)
            prompts = app.state.prompts_of(key)
            for p, line in zip(prompts, lines[head + 1:head + 1 + len(prompts)]):
                pos = app.state.positions_of(key, p)
                self.assertEqual(line.startswith('▶'), p == prompt)
                self.assertEqual(line.replace('▶', '').split()[:3],
                                 [app.state.labels[p], str(sum(x['flip'] == 'confident' for x in pos)),
                                  str(sum(x['flip'] == 'near_tie' for x in pos))])
                self.assertIn(R.token_strip(pos).plain.strip()[:20], line)
            await pilot.press('p')
            self.assertEqual(app.focused.id, 'strip')
            await pilot.press('tab', 'tab')
            self.assertEqual(app.focused.id, 'strip')
            await pilot.press('right')
            self.assertNotEqual(app.strip_view()[1], prompt)
            await pilot.press('left')
            self.assertEqual(app.strip_view()[1], prompt)
            await pilot.press('tab')
            self.assertEqual(app.focused.id, 'grid')
            await pilot.press('q')

    async def test_flips_filter_and_flip_detail(self):
        from quantcheck.tui.screens import FlipDetailScreen, FlipsScreen
        app = self.app_for()
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            key = ('Q3_K_M', 'cuda')
            await self.select(pilot, app, key)
            await pilot.press('f')
            self.assertIsInstance(app.screen, FlipsScreen)
            counts = []
            for _ in range(4):
                counts.append((app.screen.kind, app.screen.query_one('#flips').row_count))
                await pilot.press('f')
            st = app.state
            self.assertEqual(counts, [('all', len(st.flips_for(key))),
                                      ('confident', st.rows[key].confident),
                                      ('near_tie', st.rows[key].near), ('all', len(st.flips_for(key)))])
            await pilot.press('enter')
            self.assertIsInstance(app.screen, FlipDetailScreen)
            flip = st.flips_for(key)[0]
            text = plain(app.screen.query_one('#detail').content)
            self.assertIn('CONFIDENT FLIP', text)
            self.assertIn(f"{flip['refMargin']:.3f} nats", text)
            for tid, lp in zip(flip['quantTop']['ids'], flip['quantTop']['logprobs']):
                self.assertIn(f'#{tid}', text)
                self.assertIn(f'{lp:.3f}', text)
            self.assertIn('context', text)
            await pilot.press('escape')
            self.assertIsInstance(app.screen, FlipsScreen)
            await pilot.press('escape')
            self.assertEqual(len(app.screen_stack), 1)
            # enter on a grid row opens the flips of that row too
            await pilot.press('enter')
            self.assertIsInstance(app.screen, FlipsScreen)
            await pilot.press('q')

    async def test_outcomes_and_case_detail(self):
        from quantcheck.tui import render as R
        from quantcheck.tui.screens import DetailScreen, OutcomesScreen
        app = self.app_for()
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            key = ('Q5_K_M', 'cuda')
            await self.select(pilot, app, key)
            await pilot.press('o')
            self.assertIsInstance(app.screen, OutcomesScreen)
            self.assertEqual(app.screen.query_one('#cases').row_count, len(app.state.cases_for(key)))
            await pilot.press('o')
            regs = app.state.cases_for(key, 'regressions')
            self.assertEqual(app.screen.query_one('#cases').row_count, len(regs))
            await pilot.press('enter')
            self.assertIsInstance(app.screen, DetailScreen)
            text = plain(app.screen.query_one('#detail').content)
            case = regs[0]
            self.assertIn('REGRESSION', text)
            self.assertIn(f"{case['preset']} / {case['id']}", text)
            self.assertIn('"type": "exact"', text)                     # check spec from the workload
            lines = [line.strip() for line in text.splitlines()]
            self.assertIn('(recomputed from the event text)', lines)           # source on its own line
            self.assertIn(plain(R.divergence_line(case)).strip(), lines)
            self.assertNotIn(f"({case['divergenceKind']})", text)
            self.assertEqual(app.screen.mode, 'judged')                # reference-judged answer first
            self.assertIn('accepted by the reference', text)
            await pilot.press('v')                                     # side-by-side
            await pilot.press('v')                                     # inline diff
            self.assertEqual(app.screen.mode, 'inline')
            text = plain(app.screen.query_one('#detail').content)
            self.assertIn('first different character', text)
            self.assertIn(case['quantText'], text)
            await pilot.press('q')

    async def test_devices_view(self):
        from quantcheck.tui.screens import DevicesScreen
        floor = {'format': 'quantcheck-noise/1', 'floor': {'flipMaxMargin': 0.18, 'kldMeanMax': 1e-4}}
        app = self.app_for(noiseFloor=floor)
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            await pilot.press('d')
            self.assertIsInstance(app.screen, DevicesScreen)
            self.assertEqual(app.screen.query_one('#devq').row_count, 3)
            dev = app.state.devices(floor['floor'])
            self.assertEqual(app.screen.query_one('#devpos').row_count, len(dev['quants'][0]['disagreements']))
            summary = plain(app.screen.query_one('#summary').content)
            self.assertIn('flip margin ≤ 0.18', summary)
            await pilot.press('q')
        app = self.app_for(single_backend(fixture_events()))
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            await pilot.press('d')
            self.assertEqual(len(app.screen_stack), 1)                  # nothing to compare
            await pilot.press('q')

    async def test_exit_codes(self):
        evs = fixture_events()
        for run, code in ((evs, 0), (failing(evs), 1), (variant(evs, error_at=60), 2)):
            app = self.app_for(run)
            async with app.run_test(size=(100, 30)) as pilot:
                await self.finish(pilot, app)
                await pilot.press('q')
            self.assertEqual(app.final_exit_code(), code)
        # quit while the replay is still going: the recorded run's exit code
        app = self.app_for(failing(evs), speed=1e-6)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.2)
            self.assertFalse(app.finished)
            await pilot.press('q')
        self.assertEqual(app.final_exit_code(), 1)
        # --exit-on-done quits by itself
        app = self.app_for(variant(evs, error_at=30), exitOnDone=True)
        async with app.run_test(size=(100, 30)) as pilot:
            for _ in range(200):
                if app._exiting:
                    break
                await pilot.pause(0.05)
        self.assertEqual(app.final_exit_code(), 2)

    async def test_replay_again(self):
        app = self.app_for()
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            first = len(app.state.events)
            await pilot.press('f')
            await pilot.press('r')
            self.assertEqual(len(app.screen_stack), 1)
            await self.finish(pilot, app)
            self.assertEqual(len(app.state.events), first)
            self.assertEqual(app.state.exit_code, 0)
            await pilot.press('q')

    async def test_export_from_a_replay_without_run_files_fails_cleanly(self):
        app = self.app_for()
        async with app.run_test(size=(100, 30)) as pilot:
            await self.finish(pilot, app)
            await pilot.press('e')
            for _ in range(100):
                if not app.exporting:
                    break
                await pilot.pause(0.05)
            self.assertIsNone(app.export_result)
            self.assertIn('fidelity.json not found', app.export_error)
            await pilot.press('q')


@unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
class TestLiveApp(FakeRun, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asyncio.get_running_loop().slow_callback_duration = 5

    def live_app(self, extra=()):
        argv = self.run_args('tui', extra)
        args = cli.build_parser().parse_args(argv)
        with mock.patch('quantcheck.engine.gpu_info', return_value=GPU):
            source, app = tui.build_app(args, argv, exit_hold=0)
        return source, quiet(app)

    async def test_live_run_export_and_exit_code(self):
        source, app = self.live_app(['--export-dir', str(self.dir / 'export')])
        async with app.run_test(size=(100, 30)) as pilot:
            end = time.monotonic() + 60
            while not app.finished and time.monotonic() < end:
                await pilot.pause(0.05)
            self.assertTrue(app.finished)
            self.assertEqual(app.state.exit_code, source.exit_code)
            table = app.query_one('#grid')
            for s in (e for e in app.state.events if e['type'] == 'quant_summary'):
                self.assertEqual(table.get_cell(f"{s['quant']}|cpu", 'top1').plain,
                                 f"{s['agreement'] * 100:5.1f}%")
            await pilot.press('e')
            for _ in range(200):
                if not app.exporting:
                    break
                await pilot.pause(0.05)
            self.assertIsNone(app.export_error)
            for name in ('report.json', 'report.html', 'receipt.json'):
                self.assertTrue((self.dir / 'export' / name).is_file(), name)
            await pilot.press('r')                                      # replays the live run
            end = time.monotonic() + 20
            while not app.finished and time.monotonic() < end:
                await pilot.pause(0.05)
            self.assertEqual(app.source.kind, 'replay')
            await pilot.press('q')
        source.stop(wait=True)
        self.assertEqual(app.final_exit_code(), 0)
        recorded = replay.load_events(self.out / events.EVENTS_FILE)
        self.assertEqual(recorded[0]['provenance']['argv'][0], 'run')       # the equivalent run command
        self.assertNotIn('--export-dir', recorded[0]['provenance']['argv'])

    async def test_quit_mid_run_cancels_with_exit_2(self):
        os.environ['FAKE_QC_STREAM_DELAY'] = '0.05'
        source, app = self.live_app()
        async with app.run_test(size=(100, 30)) as pilot:
            end = time.monotonic() + 30
            while not app.state.rows.get(('Q8_0', 'cpu')) or not app.state.rows[('Q8_0', 'cpu')].positions:
                if time.monotonic() > end:
                    self.fail('no position arrived')
                await pilot.pause(0.05)
            await pilot.press('q')
        source.stop(wait=True)
        self.assertTrue(source.done)
        self.assertEqual(app.final_exit_code(), 2)
        last = replay.load_events(self.out / events.EVENTS_FILE)[-1]
        self.assertEqual((last['type'], last['cancelled']), ('error', True))


# ---------------------------------------------------------------------- CLI
class TestTuiCli(Cwd, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-tui-cli-')
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_run_argv_drops_tui_flags(self):
        argv = ['tui', '--models', 'm.json', '--replay', 'x', '--speed=3', '--exit-on-done',
                '--export-dir', 'e', '--speed', '2', '--out', 'o']
        self.assertEqual(tui.run_argv(argv), ['run', '--models', 'm.json', '--out', 'o'])

    def test_missing_textual(self):
        with mock.patch.dict(sys.modules, {'textual': None}):
            self.assertFalse(tui.textual_available())
            code, out, err = tc.run_cli(['tui', '--replay', str(FIXTURE)])
            self.assertEqual(code, 2)
            self.assertIn('pip install textual', err)
            code, out, err = tc.run_cli(['verify-receipt', '--receipt', str(self.dir / 'none.json')])
            self.assertEqual(code, 2)
            self.assertIn('cannot read', err.lower() + out.lower())
        script = ("import sys; sys.modules['textual'] = None\n"
                  "from quantcheck import cli\n"
                  "assert 'textual' not in [m for m in sys.modules if sys.modules[m] is not None]\n"
                  "sys.exit(cli.main(['tui', '--replay', 'missing']))\n")
        res = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True,
                             timeout=60)
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn('pip install textual', res.stderr)
        res = subprocess.run([sys.executable, '-c', 'import sys; from quantcheck import cli; '
                              'print("textual" in sys.modules)'], cwd=ROOT, capture_output=True, text=True,
                             timeout=60)
        self.assertEqual(res.stdout.strip(), 'False')               # other commands never import it

    @unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
    def test_no_tty(self):
        code, out, err = tc.run_cli(['tui', '--replay', str(FIXTURE)])   # stdout is a StringIO
        self.assertEqual(code, 2)
        self.assertIn('interactive terminal', err)
        self.assertIn('python -m quantcheck run', err)

    @unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
    def test_replay_arguments_fail_closed(self):
        bad = write_events(self.dir / 'bad.jsonl', fixture_events())
        bad.write_text(bad.read_text(encoding='utf-8')[:-40], encoding='utf-8')
        cases = ((['--replay', str(self.dir / 'nothing')], 'no recorded run'),
                 (['--replay', str(bad)], 'cannot replay'),
                 (['--replay', str(FIXTURE), '--quants', 'Q8_0'], 'takes only'),
                 (['--replay', str(FIXTURE), '--speed', '-1'], '--speed'),
                 (['--replay', str(FIXTURE), '--noise-floor', str(self.dir / 'nf.json')], 'noise floor'))
        with mock.patch.object(tui, '_has_tty', return_value=True), \
                mock.patch.object(tui, '_run_app', side_effect=AssertionError('must not start')):
            for extra, msg in cases:
                code, out, err = tc.run_cli(['tui'] + extra)
                self.assertEqual(code, 2, extra)
                self.assertIn(msg, err, extra)
            code, out, err = tc.run_cli(['tui', '--models', str(self.dir / 'none.json')])
            self.assertEqual(code, 2)
            self.assertIn('models manifest', err)

    @unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
    def test_cli_replay_exit_codes(self):
        evs = fixture_events()
        runs = ((FIXTURE.parent, 0),
                (write_events(self.dir / 'fail.jsonl', failing(evs)), 1),
                (write_events(self.dir / 'error.jsonl', variant(evs, error_at=50)), 2))

        def headless(app, **kw):
            quiet(app).run(headless=True, size=(100, 30))

        with mock.patch.object(tui, '_has_tty', return_value=True), \
                mock.patch.object(tui, '_run_app', side_effect=headless), \
                mock.patch.object(tui, 'EXIT_HOLD', 0):
            for path, code in runs:
                got, out, err = tc.run_cli(['tui', '--replay', str(path), '--speed', '0', '--exit-on-done'])
                self.assertEqual(got, code, err)

    @unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
    def test_headless_needs_no_tty(self):
        evs = fixture_events()
        runs = ((FIXTURE.parent, 0, 'PASS, smallest passing quant Q8_0 (cuda PASS, cpu PASS)'),
                (write_events(self.dir / 'fail.jsonl', failing(evs)), 1, 'FAIL'),
                (write_events(self.dir / 'error.jsonl', variant(evs, error_at=50)), 2,
                 'ended without a verdict (qc_logits exited with code 3)'))
        real = tui._run_app
        seen = []

        def run(app, headless=False):
            seen.append((headless, app.source.speed, app.opts['exitHold']))
            real(quiet(app), headless=headless)

        with mock.patch.object(tui, '_run_app', side_effect=run):            # stdout is not a TTY here
            for path, code, text in runs:
                got, out, err = tc.run_cli(['tui', '--replay', str(path), '--exit-on-done', '--headless'])
                self.assertEqual(got, code, err)
                self.assertIn(f'tui replay: {text}', out)
                self.assertIn(f'exit {code}', out)
            self.assertEqual(seen, [(True, None, 0)] * 3)                     # no pauses, no hold
            got, out, err = tc.run_cli(['tui', '--replay', str(FIXTURE), '--headless'])
            self.assertEqual(got, 2)
            self.assertIn('--headless needs --exit-on-done', err)
            self.assertEqual(len(seen), 3)
        res = subprocess.run([sys.executable, '-m', 'quantcheck', 'tui', '--replay', 'test/fixtures/tui',
                              '--exit-on-done', '--headless'], cwd=ROOT, capture_output=True, text=True,
                             encoding='ascii', timeout=120)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn('tui replay: PASS, smallest passing quant Q8_0', res.stdout)

    @unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
    def test_replay_finds_the_noise_floor_shipped_with_it(self):
        evs = [dict(e) for e in fixture_events()]
        evs[0] = dict(evs[0], provenance=dict(evs[0]['provenance'],
                                              noiseFloor='runs/elsewhere/noise-floor.json'))
        run = self.dir / 'replay'
        run.mkdir()
        write_events(run / events.EVENTS_FILE, evs)
        argv = ['tui', '--replay', str(run)]
        args = cli.build_parser().parse_args(argv)
        _, opts = tui._replay_options(args, argv)
        self.assertIsNone(opts['noiseFloor'])
        self.assertIn('runs/elsewhere/noise-floor.json not found', opts['noiseNote'])
        floor = {'format': 'quantcheck-noise/1',
                 'floor': {'kldMeanMax': 1e-4, 'kldMaxMax': 0.01, 'flipMaxMargin': 0.18,
                           'confidentFlipRateMax': 0.0, 'marginThreshold': 0.693},
                 'configs': [{'label': 'cpu-t8', 'kld': {}, 'flips': {}, 'top1Agreement': {}}]}
        (run / 'noise-floor.json').write_text(json.dumps(floor), encoding='utf-8')
        _, opts = tui._replay_options(args, argv)
        self.assertEqual(opts['noiseFloor']['floor']['flipMaxMargin'], 0.18)
        self.assertEqual(opts['noiseFloorPath'], (run / 'noise-floor.json').as_posix())
        self.assertIsNone(opts['noiseNote'])


class TestShots(Cwd, unittest.TestCase):
    """tools/qc_tui_shots.py on the fixture replay (SVG only, no Chrome)."""

    @unittest.skipUnless(HAVE_TEXTUAL, 'textual not installed')
    def test_scenes_and_titles(self):
        import html
        sys.path.insert(0, str(ROOT / 'tools'))
        import qc_tui_shots as shots
        self.assertEqual(shots.mid_title('cpu'), 'quant check · replay, mid-run (CPU scoring)')
        with tempfile.TemporaryDirectory(prefix='qc-tui-shots-') as tmp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = shots.main(['--replay', 'test/fixtures/tui', '--out', tmp, '--no-png'])
            self.assertEqual(code, 0)
            svgs = {p.name: html.unescape(p.read_text(encoding='utf-8')).replace('\xa0', ' ')
                    for p in Path(tmp).glob('*.svg')}
        self.assertEqual(sorted(svgs), ['tui-devices.svg', 'tui-flip.svg', 'tui-grid.svg', 'tui-outcome.svg'])
        self.assertIn('quant check · replay, mid-run (CPU scoring)', svgs['tui-grid.svg'])
        self.assertNotIn('live grid', svgs['tui-grid.svg'])
        self.assertIn('REPLAY', svgs['tui-grid.svg'])
        self.assertIn('first different text', svgs['tui-outcome.svg'])
        self.assertNotIn('(token)', svgs['tui-outcome.svg'])


if __name__ == '__main__':
    unittest.main()

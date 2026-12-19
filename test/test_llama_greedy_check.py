"""Regression tests for tools/llama_greedy_check.py and the llama_greedy wrappers
(tools/gguf_screen_llama.py, tools/gguf_audit_llama.py, tools/gguf_demo.py).

No model or llama.cpp needed: test/fake_llama_greedy.py stands in for the binary
and injects faults. Optional real-binary checks run only when LLAMA_GREEDY_BIN is
set (argument validation, no model load); LLAMA_GREEDY_GGUF adds a 1-step smoke.

  python test/test_llama_greedy_check.py -v
  LLAMA_GREEDY_BIN=<scratch>/llama_greedy [LLAMA_GREEDY_GGUF=<model.gguf>] python3 test/test_llama_greedy_check.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'test'))

import fake_llama_greedy as fake  # noqa: E402
import llama_greedy_check as check  # noqa: E402

FAKE_BIN = ROOT / 'test' / 'fake_llama_greedy.py'
PROMPTS = ['The capital of France is', '1, 1, 2, 3, 5, 8,', 'def f(x):\n    ']
STEPS = 4
VOCAB = fake.DEFAULT_VOCAB
IDS = [fake.tokenize(p) for p in PROMPTS]


def fake_run(screen, faults='', kind='patched', audit=False, threads=None, prompts=PROMPTS, steps=STEPS,
            ngl=None):
    env = {'FAKE_LLAMA_KIND': kind, 'FAKE_LLAMA_FAULT': faults}
    if screen:
        env['CERTHEAD_SCREEN'] = '1'
    if audit:
        env['CERTHEAD_AUDIT'] = '1'
    if threads is not None:
        env['QC_THREADS'] = threads
    if ngl is not None:
        env['QC_NGL'] = str(ngl)
    return fake.render(prompts, str(steps), env)


def greedy(screen, faults='', kind='patched', threads=None, ngl=None, **kw):
    """threads None = QC_THREADS unset (default 24, not explicit); a value = explicit request."""
    out, err, rc = fake_run(screen, faults, kind, threads=None if threads is None else str(threads), ngl=ngl, **kw)
    return check.check_greedy_output(out, rc, mode='screen' if screen else 'dense', steps=STEPS,
                                     prompts=PROMPTS, prompt_ids=IDS, vocab=VOCAB, stderr_text=err,
                                     threads=24 if threads is None else threads,
                                     threads_explicit=threads is not None,
                                     ngl=ngl, backend=None if ngl is None else ('CUDA' if ngl > 0 else 'CPU'))


def problems_text(report):
    return ' | '.join(report['problems'])


class Inputs(unittest.TestCase):
    def test_threads_default_and_valid(self):
        self.assertEqual(check.parse_threads(None), 24)
        self.assertEqual(check.parse_threads('1'), 1)
        self.assertEqual(check.parse_threads('8'), 8)
        self.assertEqual(check.parse_threads('512'), 512)
        self.assertEqual(check.threads_from_env({}), 24)
        self.assertEqual(check.threads_from_env({'QC_THREADS': '6'}), 6)
        self.assertEqual(check.threads_from_env({'CERTHEAD_THREADS': '6'}), 6)  # alias
        self.assertEqual(check.thread_request({}), {'requested': 24, 'explicit': False})
        self.assertEqual(check.thread_request({'QC_THREADS': '24'}), {'requested': 24, 'explicit': True})
        self.assertEqual(check.thread_request({'CERTHEAD_THREADS': '24'}), {'requested': 24, 'explicit': True})
        with self.assertRaisesRegex(ValueError, 'invalid QC_THREADS'):
            check.thread_request({'QC_THREADS': '0'})

    def test_threads_invalid(self):
        for bad in ['', '0', '-1', '+4', ' 4', '4 ', '4x', '1e3', '0x10', '3.0', '513', '99999999999999999999']:
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, 'invalid QC_THREADS'):
                check.parse_threads(bad)

    def test_ngl_parse(self):
        self.assertEqual(check.parse_ngl(None), 0)
        self.assertEqual(check.parse_ngl('0'), 0)
        self.assertEqual(check.parse_ngl('99'), 99)
        self.assertEqual(check.parse_ngl('999'), 999)
        for bad in ['', '-1', ' 4', '4x', '1e3', '0x10', '1000', '99999999999999999999']:
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, 'invalid QC_NGL'):
                check.parse_ngl(bad)

    def test_positive_counts(self):
        import argparse
        self.assertEqual(check.positive_int('3'), 3)
        for bad in ['0', '-2', 'x', '1.5']:
            with self.subTest(value=bad), self.assertRaises(argparse.ArgumentTypeError):
                check.positive_int(bad)
        self.assertEqual(check.steps_arg('1024'), 1024)
        with self.assertRaises(argparse.ArgumentTypeError):
            check.steps_arg('1025')

    def test_select_prompts(self):
        meta = {'prompts': PROMPTS, 'promptIds': IDS}
        self.assertEqual(check.select_prompts(meta, 2), (PROMPTS[:2], IDS[:2]))
        self.assertEqual(check.select_prompts({'prompts': PROMPTS}, 1), (PROMPTS[:1], None))
        with self.assertRaisesRegex(ValueError, 'requested 4 prompts, meta has 3'):
            check.select_prompts(meta, 4)
        with self.assertRaisesRegex(ValueError, 'at least 1'):
            check.select_prompts(meta, 0)
        with self.assertRaisesRegex(ValueError, 'promptIds'):
            check.select_prompts({'prompts': PROMPTS, 'promptIds': IDS[:1]}, 1)
        with self.assertRaisesRegex(ValueError, 'prompt list'):
            check.select_prompts({'prompts': []}, 1)

    def test_env_and_command(self):
        env = check.greedy_env(False, base={'CERTHEAD_SCREEN': '1', 'CERTHEAD_AUDIT': '1', 'QC_THREADS': '3'})
        self.assertEqual(env, {'QC_THREADS': '3'})
        env = check.greedy_env(True, audit=True, base={})
        self.assertEqual(env, {'CERTHEAD_SCREEN': '1', 'CERTHEAD_AUDIT': '1'})
        self.assertEqual(check.greedy_command('build/bin/llama_greedy.exe', 'm.gguf', 2, ['a', 'b']),
                         ['build/bin/llama_greedy.exe', 'm.gguf', '2', 'a', 'b'])
        self.assertEqual(check.greedy_command('x.py', 'm', 1, ['a'])[:2], [sys.executable, 'x.py'])


class Greedy(unittest.TestCase):
    def test_valid_dense_and_screened(self):
        runs, rep = greedy(False)
        self.assertTrue(rep['ok'], problems_text(rep))
        self.assertEqual([s['marker'] for s in rep['step0']], ['dense'] * 3)
        self.assertEqual(rep['binary']['threads'], 24)
        self.assertEqual((rep['binary']['backend'], rep['binary']['nGpuLayers'], rep['binary']['device']),
                         ('CPU', 0, '-'))
        self.assertEqual(set(runs[0]), {'promptIds', 'tokens', 'step0'})
        runs, rep = greedy(True)
        self.assertTrue(rep['ok'], problems_text(rep))
        self.assertEqual([s['marker'] for s in rep['step0']], ['screened'] * 3)

    def test_stock_never_passes_as_screened(self):
        _, rep = greedy(True, kind='stock')
        self.assertFalse(rep['ok'])
        self.assertIn("marker is 'dense', expected 'screened'", problems_text(rep))
        self.assertIn('did not screen', problems_text(rep))
        _, rep = greedy(False, kind='stock')
        self.assertTrue(rep['ok'], problems_text(rep))

    def test_dense_run_must_not_be_screened(self):
        out, err, rc = fake_run(True)
        _, rep = check.check_greedy_output(out, rc, mode='dense', steps=STEPS, prompts=PROMPTS, vocab=VOCAB)
        self.assertIn("marker is 'screened', expected 'dense'", problems_text(rep))

    def test_partial_row_is_invalid_marker(self):
        _, rep = greedy(False, 'partial_row')
        self.assertIn("marker is 'invalid'", problems_text(rep))
        out, _, rc = fake_run(False, 'partial_row')  # without a vocab, > 1 finite logits counts as dense
        _, rep = check.check_greedy_output(out, rc, mode='dense', steps=STEPS, prompts=PROMPTS)
        self.assertTrue(rep['ok'], problems_text(rep))

    def test_faults(self):
        cases = {
            'exit1': 'exit code 1',
            'nan_score': 'score nan is not finite',
            'inf_score': 'score inf is not finite',
            'missing_step0': 'prompt 0 has no step0 line',
            'short_tokens': f'prompt 0 has {STEPS - 1} tokens, expected {STEPS}',
            'wrong_ids': 'prompt 0 IDs',
            'wrong_label': 'prompt label 1, expected 0',
            'best_mismatch': 'step0 best',
            'threads_header': 'binary used threads=25/25, requested 24',
        }
        for fault, needle in cases.items():
            for screen in (False, True):
                with self.subTest(fault=fault, screen=screen):
                    _, rep = greedy(screen, fault)
                    self.assertFalse(rep['ok'])
                    self.assertIn(needle, problems_text(rep))

    def test_counts(self):
        out, err, rc = fake_run(True, prompts=PROMPTS[:2])
        _, rep = check.check_greedy_output(out, rc, mode='screen', steps=STEPS, prompts=PROMPTS)
        self.assertIn('2 prompt runs, expected 3', problems_text(rep))
        out, err, rc = fake_run(True, steps=STEPS + 1)
        _, rep = check.check_greedy_output(out, rc, mode='screen', steps=STEPS, prompts=PROMPTS)
        self.assertIn(f'has {STEPS + 1} tokens, expected {STEPS}', problems_text(rep))

    def test_threads_env_reaches_binary(self):
        _, rep = greedy(True, threads=7)
        self.assertTrue(rep['ok'], problems_text(rep))
        self.assertEqual(rep['binary']['threads'], 7)
        self.assertEqual(rep['binary']['source'], 'QC_THREADS')
        self.assertEqual(check.thread_summary({'requested': 7, 'explicit': True}, rep, rep)['effective'], 7)

    def test_threads_alias_env_reaches_binary(self):
        env = {'FAKE_LLAMA_KIND': 'patched', 'FAKE_LLAMA_FAULT': '', 'CERTHEAD_THREADS': '5',
               'CERTHEAD_SCREEN': '1'}
        out, err, rc = fake.render(PROMPTS, str(STEPS), env)
        _, rep = check.check_greedy_output(out, rc, mode='screen', steps=STEPS, prompts=PROMPTS,
                                           prompt_ids=IDS, vocab=VOCAB, stderr_text=err,
                                           threads=5, threads_explicit=True)
        self.assertTrue(rep['ok'], problems_text(rep))
        self.assertEqual(rep['binary']['source'], 'CERTHEAD_THREADS')

    def test_ngl_env_reaches_binary(self):
        _, rep = greedy(True, ngl=99)
        self.assertTrue(rep['ok'], problems_text(rep))
        self.assertEqual((rep['binary']['backend'], rep['binary']['nGpuLayers'], rep['binary']['device']),
                         ('CUDA', 99, 'Fake CUDA Device'))
        _, rep = greedy(True, ngl=0)
        self.assertTrue(rep['ok'], problems_text(rep))
        self.assertEqual((rep['binary']['backend'], rep['binary']['nGpuLayers']), ('CPU', 0))

    def test_binary_ignoring_ngl_env_fails(self):
        _, rep = greedy(True, 'ngl_ignored', ngl=99)
        self.assertFalse(rep['ok'])
        self.assertIn('binary used n_gpu_layers=0, requested 99', problems_text(rep))

    def test_stale_binary_fails_closed_on_explicit_threads(self):
        for threads in (7, 24):
            for screen in (False, True):
                with self.subTest(threads=threads, screen=screen):
                    _, rep = greedy(screen, kind='legacy', threads=threads)
                    self.assertFalse(rep['ok'])
                    self.assertIn(f'QC_THREADS={threads} was requested but the binary printed no',
                                  problems_text(rep))

    def test_binary_ignoring_threads_env_fails(self):
        _, rep = greedy(True, 'threads_ignored', threads=24)  # count happens to match, source does not
        self.assertIn('binary ignored QC_THREADS (source=default)', problems_text(rep))
        _, rep = greedy(True, 'threads_ignored', threads=7)
        self.assertIn('binary used threads=24/24, requested 7', problems_text(rep))

    def test_legacy_binary_accepted_only_for_default_threads(self):
        _, rep = greedy(True, kind='legacy')
        self.assertTrue(rep['ok'], problems_text(rep))
        self.assertIsNone(rep['binary'])
        summary = check.thread_summary({'requested': 24, 'explicit': False}, rep)
        self.assertEqual(summary, {'requested': 24, 'explicit': False, 'effective': None})

    def test_malformed_and_truncated_stdout(self):
        text = 'prompt 0 ids: 1 2\ntokens: 3 x\nstep0: best=3 score=1.0\n'
        runs, problems = check.parse_greedy(text)
        self.assertIn('malformed tokens line', ' '.join(problems))
        self.assertIn('malformed step0 line', ' '.join(problems))
        runs, problems = check.parse_greedy('prompt 0 ids: 1 2\ntokens: 3 4')  # binary died mid-run
        self.assertNotIn('step0', runs[0])
        _, rep = check.check_greedy_output('step0: best=1 score=1 finite=1\n', 1, mode='screen', steps=1,
                                           prompts=['a'])
        self.assertIn('step0 line without a tokens line', problems_text(rep))
        self.assertIn('exit code 1', problems_text(rep))

    def test_vocab_range(self):
        text = f'prompt 0 ids: 1\ntokens: {VOCAB}\nstep0: best={VOCAB} score=1.0 finite=1\n'
        _, rep = check.check_greedy_output(text, 0, mode='screen', steps=1, prompts=['a'], vocab=VOCAB)
        self.assertIn('outside [0, 64)', problems_text(rep))


class Pair(unittest.TestCase):
    def test_identical(self):
        dense, _ = greedy(False)
        screen, _ = greedy(True)
        rep = check.compare_pair(dense, screen, require_identical=True)
        self.assertTrue(rep['ok'], problems_text(rep))
        self.assertTrue(rep['tokensIdentical'])
        self.assertTrue(rep['step0ScoreMatchesDense'])

    def test_token_difference(self):
        dense, _ = greedy(False)
        screen, _ = greedy(True, 'screen_differs')
        rep = check.compare_pair(dense, screen)
        self.assertTrue(rep['ok'])  # recorded, not fatal by default (gguf_screen_llama compat)
        self.assertEqual((rep['tokensIdentical'], rep['differingPositions']), (False, 3))
        rep = check.compare_pair(dense, screen, require_identical=True)
        self.assertIn('differ from dense at 3 positions', problems_text(rep))

    def test_step0_score_and_ids(self):
        dense, _ = greedy(False)
        screen, _ = greedy(True, 'screen_score')
        rep = check.compare_pair(dense, screen)
        self.assertFalse(rep['ok'])
        self.assertFalse(rep['step0ScoreMatchesDense'])
        screen, _ = greedy(True, 'wrong_ids')
        self.assertIn('IDs differ', problems_text(check.compare_pair(dense, screen)))
        self.assertIn('1 screened runs', problems_text(check.compare_pair(dense, screen[:1])))


class Audit(unittest.TestCase):
    def audit(self, faults=''):
        out, err, rc = fake_run(True, faults, audit=True)
        runs, _ = check.parse_greedy(out)
        rows, problems = check.parse_audit(err)
        return check.check_audit(rows, prompts=len(PROMPTS), steps=STEPS, parse_problems=problems,
                                 tokens=[t for r in runs for t in r['tokens']])

    def test_clean(self):
        rep = self.audit()
        self.assertTrue(rep['ok'], problems_text(rep))
        self.assertEqual(rep['summary']['positions'], len(PROMPTS) * STEPS)
        self.assertEqual(list(rep['summary']), ['positions', 'prompts', 'steps', 'violations', 'pickMismatches',
                                                'maxBoundUse', 'meanSurvivors', 'fallbacks', 'seedChanged'])

    def test_violations_alone_fail(self):
        rep = self.audit('violation')
        self.assertEqual((rep['summary']['violations'], rep['summary']['pickMismatches']), (1, 0))
        self.assertIn('1 interval violations', problems_text(rep))

    def test_pick_mismatch_alone_fails(self):
        rep = self.audit('pick_mismatch')
        self.assertEqual((rep['summary']['violations'], rep['summary']['pickMismatches']), (0, 1))
        self.assertIn('1 picks differ from the dense argmax', problems_text(rep))

    def test_count_malformed_and_token_cross_check(self):
        self.assertIn('11 audit lines, expected 12', problems_text(self.audit('audit_missing')))
        rep = self.audit('audit_nan')
        self.assertIn('malformed audit line', problems_text(rep))
        self.assertIn('11 audit lines', problems_text(rep))
        self.assertIn('audited pick', problems_text(self.audit('audit_token')))

    def test_stock_has_no_audit_rows(self):
        out, err, rc = fake_run(True, kind='stock', audit=True)
        rows, problems = check.parse_audit(err)
        rep = check.check_audit(rows, prompts=len(PROMPTS), steps=STEPS, parse_problems=problems)
        self.assertIn('0 audit lines', problems_text(rep))


class Wrappers(unittest.TestCase):
    """End-to-end: the real wrapper scripts against the fake binary."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.meta = self.dir / 'meta.json'
        self.meta.write_text(json.dumps({'prompts': PROMPTS, 'promptIds': IDS, 'v': VOCAB}), encoding='utf-8')
        self.gguf = self.dir / 'model.gguf'
        self.gguf.write_bytes(b'GGUF')

    def tearDown(self):
        self.tmp.cleanup()

    def wrapper(self, script, *extra, faults='', kind='patched', threads=None, out='out.json'):
        env = {k: v for k, v in os.environ.items() if not k.startswith(('CERTHEAD_', 'QC_', 'FAKE_LLAMA_'))}
        env.update({'FAKE_LLAMA_FAULT': faults, 'FAKE_LLAMA_KIND': kind})
        if threads is not None:
            env['QC_THREADS'] = threads
        cmd = [sys.executable, str(ROOT / 'tools' / script), '--bin', str(FAKE_BIN), '--gguf', str(self.gguf),
               '--meta', str(self.meta), '--steps', str(STEPS), '--out', str(self.dir / out),
               '--validation-out', str(self.dir / 'validation.json')] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT)

    def validation(self):
        return json.loads((self.dir / 'validation.json').read_text(encoding='utf-8'))

    def test_screen_llama_pass(self):
        res = self.wrapper('gguf_screen_llama.py', '--prompts', '3', threads='5')
        self.assertEqual(res.returncode, 0, res.stderr)
        printed = json.loads(res.stdout)
        self.assertNotIn('validation', printed)
        self.assertTrue(printed['tokensIdentical'])
        self.assertEqual(printed['screenFiniteLogits'], [1, 1, 1])
        out = json.loads((self.dir / 'out.json').read_text(encoding='utf-8'))
        self.assertTrue(out['validation']['ok'])
        self.assertEqual(out['threads'], {'requested': 5, 'explicit': True, 'effective': 5})
        self.assertEqual(out['validation']['threads'], out['threads'])
        self.assertEqual(out['validation']['checks']['screen']['binary']['threads'], 5)
        self.assertEqual(len(out['denseRuns']), 3)
        self.assertEqual(set(out['denseRuns'][0]), {'promptIds', 'tokens', 'step0'})
        self.assertTrue(self.validation()['ok'])

    def test_stale_binary_with_explicit_threads_fails(self):
        for script in ('gguf_screen_llama.py', 'gguf_audit_llama.py', 'gguf_demo.py'):
            with self.subTest(script=script):
                res = self.wrapper(script, '--prompts', '1', kind='legacy', threads='8')
                self.assertEqual(res.returncode, 1)
                self.assertIn('QC_THREADS=8 was requested but the binary printed no', res.stderr)
                self.assertFalse((self.dir / 'out.json').exists())
                self.assertEqual(self.validation()['threads'], {'requested': 8, 'explicit': True, 'effective': None})
        res = self.wrapper('gguf_screen_llama.py', '--prompts', '1', kind='legacy')  # default 24, no request
        self.assertEqual(res.returncode, 0, res.stderr)
        out = json.loads((self.dir / 'out.json').read_text(encoding='utf-8'))
        self.assertEqual(out['threads'], {'requested': 24, 'explicit': False, 'effective': None})

    def test_screen_llama_rejects_stock(self):
        res = self.wrapper('gguf_screen_llama.py', '--prompts', '2', kind='stock')
        self.assertEqual(res.returncode, 1)
        self.assertIn('validation failed', res.stderr)
        self.assertIn('did not screen', res.stderr)
        self.assertFalse((self.dir / 'out.json').exists())
        rep = self.validation()
        self.assertFalse(rep['ok'])
        self.assertTrue(rep['checks']['dense']['ok'])
        self.assertFalse(rep['checks']['screen']['ok'])

    def test_screen_llama_fails_on_later_token_mismatch(self):
        # step 0 agrees (same pick and score); only the last greedy step differs per prompt
        res = self.wrapper('gguf_screen_llama.py', '--prompts', '3', faults='screen_differs')
        self.assertEqual(res.returncode, 1)
        self.assertIn('screened tokens differ from dense at 3 positions', res.stderr)
        self.assertEqual(res.stdout, '')
        self.assertFalse((self.dir / 'out.json').exists())
        pair = self.validation()['checks']['pair']
        self.assertEqual((pair['tokensIdentical'], pair['differingPositions'], pair['step0ScoreMatchesDense']),
                         (False, 3, True))

    def test_paired_pass(self):
        res = self.wrapper('gguf_paired_llama.py', '--prompts', '2', '--rounds', '2', threads='3')
        self.assertEqual(res.returncode, 0, res.stderr)
        out = json.loads((self.dir / 'out.json').read_text(encoding='utf-8'))
        self.assertEqual(out['roundsWithIdenticalTokens'], 2)
        self.assertEqual(out['threads'], {'requested': 3, 'explicit': True, 'effective': 3})
        self.assertTrue(out['validation']['ok'])
        self.assertEqual(set(out['validation']['checks']),
                         {'round0_dense', 'round0_screen', 'round0_pair', 'round1_dense', 'round1_screen', 'round1_pair'})
        self.assertEqual(out['dense']['tokens'], out['screen']['tokens'])
        self.assertEqual(len(out['dense']['tokens'][0]), 2 * STEPS)
        self.assertTrue(self.validation()['ok'])

    def test_paired_fails_closed(self):
        cases = [({'faults': 'screen_differs'}, 'screened tokens differ from dense at 2 positions'),
                 ({'kind': 'stock'}, 'did not screen'),
                 ({'kind': 'legacy', 'threads': '8'}, 'QC_THREADS=8 was requested but the binary printed no'),
                 ({'faults': 'short_tokens'}, 'prompt 0'),
                 ({'faults': 'exit1'}, 'exit code 1')]
        for kw, needle in cases:
            with self.subTest(**kw):
                (self.dir / 'out.json').unlink(missing_ok=True)
                res = self.wrapper('gguf_paired_llama.py', '--prompts', '2', '--rounds', '2', **kw)
                self.assertEqual(res.returncode, 1, res.stdout)
                self.assertIn('validation failed', res.stderr)
                self.assertIn(needle, res.stderr)
                self.assertFalse((self.dir / 'out.json').exists())
                self.assertFalse(self.validation()['ok'])

    def test_audit_pass_and_failures(self):
        res = self.wrapper('gguf_audit_llama.py', '--prompts', '3')
        self.assertEqual(res.returncode, 0, res.stderr)
        printed = json.loads(res.stdout)
        self.assertEqual((printed['positions'], printed['violations'], printed['pickMismatches']), (12, 0, 0))
        self.assertTrue(json.loads((self.dir / 'out.json').read_text(encoding='utf-8'))['validation']['ok'])
        for faults, needle in [('violation', 'interval violations'), ('pick_mismatch', 'picks differ'),
                               ('audit_nan', 'malformed audit line'), ('exit1', 'exit code 1')]:
            with self.subTest(faults=faults):
                (self.dir / 'out.json').unlink(missing_ok=True)
                res = self.wrapper('gguf_audit_llama.py', '--prompts', '3', faults=faults)
                self.assertEqual(res.returncode, 1)
                self.assertIn(needle, res.stderr)
                self.assertFalse((self.dir / 'out.json').exists())
        res = self.wrapper('gguf_audit_llama.py', '--prompts', '1', kind='stock')
        self.assertEqual(res.returncode, 1)
        self.assertIn('0 audit lines', res.stderr)
        self.assertIn('did not screen', res.stderr)

    def test_demo_fails_before_transcript(self):
        for kind, faults, needle in [('stock', '', 'did not screen'),
                                     ('patched', 'screen_differs', 'screened tokens differ from dense')]:
            with self.subTest(kind=kind, faults=faults):
                res = self.wrapper('gguf_demo.py', '--prompts', '2', kind=kind, faults=faults, out='demo.md')
                self.assertEqual(res.returncode, 1)
                self.assertIn(needle, res.stderr)
                self.assertFalse((self.dir / 'demo.md').exists())
                self.assertFalse(self.validation()['ok'])

    def test_cli_errors(self):
        cases = [
            (('--prompts', '0'), {}, 'expected a positive integer, got 0'),
            (('--prompts', '4'), {}, 'requested 4 prompts, meta has 3'),
            (('--steps', '-1'), {}, 'expected a positive integer'),
            (('--prompts', '1'), {'threads': 'abc'}, "invalid QC_THREADS='abc'"),
            (('--prompts', '1'), {'threads': '0'}, "invalid QC_THREADS='0'"),
        ]
        for script in ('gguf_screen_llama.py', 'gguf_audit_llama.py', 'gguf_demo.py'):
            for extra, kw, needle in cases:
                with self.subTest(script=script, extra=extra, kw=kw):
                    res = self.wrapper(script, *extra, **kw)
                    self.assertEqual(res.returncode, 2)
                    self.assertIn(needle, res.stderr)
            res = self.wrapper(script, '--prompts', '1', '--bin', str(self.dir / 'missing'))
            self.assertEqual(res.returncode, 2)
            self.assertIn('not found', res.stderr)
            res = self.wrapper(script, '--prompts', '1', '--gguf', str(self.dir / 'missing.gguf'))
            self.assertIn('missing.gguf: file not found', res.stderr)

    def test_check_cli_on_captured_output(self):
        out, err, _ = fake_run(True, audit=True, threads='6')
        (self.dir / 'stdout.txt').write_text(out, encoding='utf-8')
        (self.dir / 'stderr.txt').write_text(err, encoding='utf-8')
        env = {k: v for k, v in os.environ.items() if not k.startswith(('CERTHEAD_', 'QC_'))}
        base = [sys.executable, str(ROOT / 'tools' / 'llama_greedy_check.py'), str(self.dir / 'stdout.txt'),
                '--steps', str(STEPS), '--prompts', '3', '--meta', str(self.meta), '--threads', '6']
        res = subprocess.run(base + ['--mode', 'screen', '--audit-stderr', str(self.dir / 'stderr.txt')],
                             capture_output=True, text=True, env=env)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        rep = json.loads(res.stdout)
        self.assertTrue(rep['checks']['audit']['ok'])
        self.assertEqual(rep['threads'], {'requested': 6, 'explicit': True, 'effective': 6})
        res = subprocess.run(base + ['--mode', 'dense'], capture_output=True, text=True, env=env)
        self.assertEqual(res.returncode, 1)
        self.assertFalse(json.loads(res.stdout)['ok'])
        # a default-thread capture checked as if CERTHEAD_THREADS=24 had been set: source mismatch
        out, err, _ = fake_run(True)
        (self.dir / 'stdout.txt').write_text(out, encoding='utf-8')
        (self.dir / 'stderr.txt').write_text(err, encoding='utf-8')
        cmd = base[:-1] + ['24', '--mode', 'screen', '--stderr', str(self.dir / 'stderr.txt')]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env)
        self.assertEqual(res.returncode, 1)
        self.assertIn('source=default', res.stdout)
        res = subprocess.run(cmd[:-6] + cmd[-4:], capture_output=True, text=True, env=env)  # no --threads
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_check_cli_threads(self):
        out, err, _ = fake_run(True, kind='legacy')
        (self.dir / 'stdout.txt').write_text(out, encoding='utf-8')
        (self.dir / 'stderr.txt').write_text(err, encoding='utf-8')
        env = {k: v for k, v in os.environ.items() if not k.startswith(('CERTHEAD_', 'QC_'))}
        base = [sys.executable, str(ROOT / 'tools' / 'llama_greedy_check.py'), str(self.dir / 'stdout.txt'),
                '--steps', str(STEPS), '--prompts', '3', '--meta', str(self.meta), '--mode', 'screen',
                '--stderr', str(self.dir / 'stderr.txt')]
        for extra, extra_env in [(['--threads', '4'], {}), ([], {'CERTHEAD_THREADS': '4'})]:
            with self.subTest(extra=extra, env=extra_env):
                res = subprocess.run(base + extra, capture_output=True, text=True, env=dict(env, **extra_env))
                self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
                rep = json.loads(res.stdout)
                self.assertIn('QC_THREADS=4 was requested', ' '.join(rep['problems']))
                self.assertEqual(rep['threads'], {'requested': 4, 'explicit': True, 'effective': None})
        res = subprocess.run(base, capture_output=True, text=True, env=env)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        res = subprocess.run(base, capture_output=True, text=True, env=dict(env, CERTHEAD_THREADS='x'))
        self.assertEqual(res.returncode, 2)
        self.assertIn("invalid QC_THREADS='x'", res.stderr)


@unittest.skipUnless(os.environ.get('LLAMA_GREEDY_BIN'), 'set LLAMA_GREEDY_BIN to test the real binary')
class RealBinary(unittest.TestCase):
    """Argument validation happens before the model loads, so no GGUF is needed."""

    def run_bin(self, steps, threads=None, ngl=None, gguf='missing.gguf', prompts=('a',)):
        env = {k: v for k, v in os.environ.items() if not k.startswith(('CERTHEAD_', 'QC_'))}
        if threads is not None:
            env['QC_THREADS'] = threads
        if ngl is not None:
            env['QC_NGL'] = str(ngl)
        return subprocess.run([os.environ['LLAMA_GREEDY_BIN'], gguf, steps] + list(prompts),
                              capture_output=True, text=True, encoding='utf-8', errors='replace', env=env)

    def test_invalid_threads(self):
        for bad in ['', '0', '-1', 'abc', '4x', ' 4', '513', '99999999999999999999']:
            with self.subTest(value=bad):
                res = self.run_bin('1', threads=bad)
                self.assertEqual(res.returncode, 1)
                self.assertIn('invalid QC_THREADS', res.stderr)
                self.assertEqual(res.stdout, '')

    def test_invalid_ngl(self):
        for bad in ['', '-1', 'abc', '1e3', '1000']:
            with self.subTest(value=bad):
                res = self.run_bin('1', ngl=bad)
                self.assertEqual(res.returncode, 1)
                self.assertIn('invalid QC_NGL', res.stderr)
                self.assertEqual(res.stdout, '')

    def test_invalid_steps(self):
        for bad in ['0', '-3', 'x', '1025', '2.5']:
            with self.subTest(value=bad):
                res = self.run_bin(bad)
                self.assertEqual(res.returncode, 1)
                self.assertIn(f"invalid steps '{bad}'", res.stderr)

    def test_valid_threads_reach_model_load(self):
        res = self.run_bin('1', threads='2')
        self.assertEqual(res.returncode, 1)
        self.assertIn('failed to load missing.gguf', res.stderr)

    def test_valid_ngl_reaches_model_load(self):
        res = self.run_bin('1', ngl='0')
        self.assertEqual(res.returncode, 1)
        self.assertIn('failed to load missing.gguf', res.stderr)

    @unittest.skipUnless(os.environ.get('LLAMA_GREEDY_GGUF'), 'set LLAMA_GREEDY_GGUF for a 1-step smoke')
    def test_smoke_one_step(self):
        prompt = 'The capital of France is'
        res = self.run_bin('1', threads='2', gguf=os.environ['LLAMA_GREEDY_GGUF'], prompts=(prompt,))
        self.assertEqual(res.returncode, 0, res.stderr[-2000:])
        header = check.parse_header(res.stderr)
        self.assertEqual((header['threads'], header['threadsBatch'], header['source']), (2, 2, 'QC_THREADS'))
        self.assertEqual((header['backend'], header['nGpuLayers']), ('CPU', 0))
        self.assertNotIn(header['device'], (None, ''))
        _, rep = check.check_greedy_output(res.stdout, res.returncode, mode='dense', steps=1, prompts=[prompt],
                                           vocab=header['nVocab'], stderr_text=res.stderr, threads=2,
                                           threads_explicit=True)
        self.assertTrue(rep['ok'], problems_text(rep))


if __name__ == '__main__':
    unittest.main()

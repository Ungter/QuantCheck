"""Tests for the quantcheck package (reference pack, teacher-forced scorer, metrics).

No model and no GPU: synthetic logits cover the metric edges and
test/fake_qc_logits.py stands in for build/bin/qc_logits (run through
`sys.executable`, with fault injection). Real-binary checks are skipped unless
LLAMA_QC_BIN is set.

  python -m unittest discover -s test -p "test_*.py"
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import fake_qc_logits as fake  # noqa: E402
from quantcheck import engine, metrics, refpack, scorer  # noqa: E402

FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]
VOCAB = fake.DEFAULT_VOCAB
PROMPTS = ['The capital of France is', '1, 1, 2, 3, 5, 8,', 'def f(x):\n    ']
K = 8
STEPS = 3


def dense_topk(probs, k):
    """(ids, logprobs, lse) of the top-k of a probability vector (dense -> top-k)."""
    probs = np.asarray(probs, dtype=np.float64)
    logits = np.log(probs)
    order = np.argsort(-logits, kind='stable')[:k]
    lse = float(np.log(np.sum(np.exp(logits - logits.max()))) + logits.max())
    return order.tolist(), [float(logits[i] - lse) for i in order], lse


def exact_kld(p, q):
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(np.sum(np.where(p > 0, p * np.log(p / q), 0.0)))


class TestMetrics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.p = rng.dirichlet(np.ones(8) * 0.7)
        self.q = rng.dirichlet(np.ones(8) * 0.7)

    def test_kld_exact_when_k_equals_vocab(self):
        ids, lps, _ = dense_topk(self.p, 8)
        qids, qlps, _ = dense_topk(self.q, 8)
        got = metrics.position_kld(ids, lps, qids, qlps)
        self.assertAlmostEqual(got, exact_kld(self.p, self.q), places=10)

    def test_kld_is_a_lower_bound_for_small_k(self):
        for k in (2, 3, 4):
            ids, lps, _ = dense_topk(self.p, k)
            qids, qlps, _ = dense_topk(self.q, k)
            bound = metrics.position_kld(ids, lps, qids, qlps)
            self.assertGreaterEqual(bound, 0.0)
            self.assertLessEqual(bound, exact_kld(self.p, self.q) + 1e-12)

    def test_kld_zero_for_identical_distributions(self):
        ids, lps, _ = dense_topk(self.p, 4)
        self.assertEqual(metrics.position_kld(ids, lps, ids, lps), 0.0)

    def test_kld_hand_computed_with_lumped_tail(self):
        # p = [0.4, 0.3, 0.2, 0.1], q = [0.3, 0.4, 0.15, 0.15], k = 2
        # M = {0, 1}: 0.4 ln(4/3) + 0.3 ln(3/4) = 0.1 ln(4/3); tail bucket P = Q = 0.3
        p = [0.4, 0.3, 0.2, 0.1]
        q = [0.3, 0.4, 0.15, 0.15]
        p_ids, p_lps, _ = dense_topk(p, 2)
        q_ids, q_lps, _ = dense_topk(q, 2)
        got = metrics.position_kld(p_ids, p_lps, q_ids, q_lps)
        self.assertAlmostEqual(got, 0.1 * math.log(4.0 / 3.0), places=12)
        self.assertLess(got, exact_kld(p, q))
        # the same distribution with k = vocab is exact
        p_ids, p_lps, _ = dense_topk(p, 4)
        q_ids, q_lps, _ = dense_topk(q, 4)
        self.assertAlmostEqual(metrics.position_kld(p_ids, p_lps, q_ids, q_lps), exact_kld(p, q), places=12)

    def test_kld_floors_zero_quant_tail_and_stays_a_lower_bound(self):
        # ref has mass 0.4 outside the quant's top-2; the quant's top-2 hold all its mass,
        # so the true KLD is +inf. The floor keeps the value finite and still a lower bound:
        # it is the value with q_tail = TAIL_ZERO, and q_tail >= TAIL_ZERO only lowers it.
        ref_ids, ref_lps = [0, 1], [math.log(0.4), math.log(0.2)]
        q_ids, q_lps = [0, 1], [math.log(0.5), math.log(0.5)]
        got = metrics.position_kld(ref_ids, ref_lps, q_ids, q_lps)
        self.assertTrue(math.isfinite(got))
        expect = 0.4 * math.log(0.4 / 0.5) + 0.2 * math.log(0.2 / 0.5) + 0.4 * math.log(0.4 / metrics.TAIL_ZERO)
        self.assertAlmostEqual(got, expect, places=9)
        self.assertGreater(got, 10.0)

    def test_kld_tiny_tail_masses_stay_small(self):
        # both tails are ~1e-9 (extremely peaked position): no +inf, negligible KLD
        p1, p2, p_tail = 0.7, 0.3 - 1.2e-9, 1.2e-9
        q1, q2, q_tail = 0.7, 0.3 - 0.96e-9, 0.96e-9
        ref_ids, ref_lps = [0, 1], [math.log(p1), math.log(p2)]
        q_ids, q_lps = [0, 1], [math.log(q1), math.log(q2)]
        got = metrics.position_kld(ref_ids, ref_lps, q_ids, q_lps)
        self.assertTrue(math.isfinite(got))
        expect = p1 * math.log(p1 / q1) + p2 * math.log(p2 / q2) + p_tail * math.log(p_tail / q_tail)
        self.assertAlmostEqual(got, expect, places=9)
        self.assertLess(got, 1e-6)

    def test_kld_ref_logprob_recovers_the_reference_top1_from_the_tail(self):
        # p = [0.4, 0.3, 0.2, 0.1] (reference top-1 is token 0), q = [0.05, 0.5, 0.4, 0.05]:
        # the quant's top-2 (tokens 1, 2) does not contain token 0, whose exact
        # quant probability exp(ref_logprob) = 0.05 is known.
        p = [0.4, 0.3, 0.2, 0.1]
        q = [0.05, 0.5, 0.4, 0.05]
        p_ids, p_lps, _ = dense_topk(p, 2)
        q_ids, q_lps, _ = dense_topk(q, 2)
        old = metrics.position_kld(p_ids, p_lps, q_ids, q_lps)
        got = metrics.position_kld(p_ids, p_lps, q_ids, q_lps, ref_logprob=math.log(0.05))
        self.assertGreater(got, old)
        expect = (0.4 * math.log(0.4 / 0.05) + 0.3 * math.log(0.3 / 0.5)
                  + 0.3 * math.log(0.3 / 0.45))
        self.assertAlmostEqual(got, expect, places=12)
        self.assertLessEqual(got, exact_kld(p, q) + 1e-12)
        # a reference top-1 already inside the quant top-k is unaffected
        q_ids2, q_lps2, _ = dense_topk(q, 3)
        self.assertEqual(metrics.position_kld(p_ids, p_lps, q_ids2, q_lps2,
                                               ref_logprob=math.log(0.05)),
                         metrics.position_kld(p_ids, p_lps, q_ids2, q_lps2))

    def test_kld_ref_logprob_bound_properties_on_random_distributions(self):
        rng = np.random.default_rng(2026)
        for _ in range(200):
            p = rng.dirichlet(np.ones(12) * 0.8)
            q = rng.dirichlet(np.ones(12) * 0.8)
            k = int(rng.integers(2, 12))
            p_ids, p_lps, _ = dense_topk(p, k)
            q_ids, q_lps, _ = dense_topk(q, k)
            ref_top1 = int(p_ids[0])
            old = metrics.position_kld(p_ids, p_lps, q_ids, q_lps)
            new = metrics.position_kld(p_ids, p_lps, q_ids, q_lps,
                                       ref_logprob=float(np.log(q[ref_top1])))
            self.assertGreaterEqual(new, old - 1e-15)
            self.assertLessEqual(new, exact_kld(p, q) + 1e-12)

    def test_kld_ref_logprob_exact_when_k_equals_vocab(self):
        ids, lps, _ = dense_topk(self.p, 8)
        qids, qlps, _ = dense_topk(self.q, 8)
        got = metrics.position_kld(ids, lps, qids, qlps,
                                   ref_logprob=float(np.log(self.q[int(ids[0])])))
        self.assertAlmostEqual(got, exact_kld(self.p, self.q), places=10)

    def test_kld_ref_logprob_must_be_finite(self):
        ids, lps, _ = dense_topk(self.p, 4)
        qids, qlps, _ = dense_topk(self.q, 4)
        for bad in (float('nan'), float('inf'), float('-inf')):
            with self.assertRaises(ValueError):
                metrics.position_kld(ids, lps, qids, qlps, ref_logprob=bad)

    def test_kld_ref_logprob_only_recovers_a_token_in_the_reference_topk(self):
        p = [0.4, 0.3, 0.2, 0.1]
        q = [0.05, 0.5, 0.4, 0.05]
        p_ids, p_lps, _ = dense_topk(p, 2)              # reference top-k: tokens 0, 1
        q_ids, q_lps, _ = dense_topk(q, 2)              # quant top-k: tokens 1, 2
        old = metrics.position_kld(p_ids, p_lps, q_ids, q_lps)
        # reference token 3 is outside the reference top-k: its p is unknown, keep the old bound
        self.assertEqual(metrics.position_kld(p_ids, p_lps, q_ids, q_lps,
                                              ref_logprob=math.log(0.05), ref_token=3), old)
        # reference token 1 is already matched in both top-k sets
        self.assertEqual(metrics.position_kld(p_ids, p_lps, q_ids, q_lps,
                                              ref_logprob=math.log(0.5), ref_token=1), old)
        # reference token 0 is in the reference top-k but not the quant's: recovered
        got = metrics.position_kld(p_ids, p_lps, q_ids, q_lps,
                                   ref_logprob=math.log(0.05), ref_token=0)
        self.assertGreater(got, old)

    def test_kld_ref_logprob_far_negative_stays_finite(self):
        # reference top-1 (token 0) is outside the quant top-k and the quant's
        # log-probability for it is -800 (finite, but exp(-800) underflows to 0):
        # the matched term p (ln p - ref_logprob) stays finite in log space
        p0, p1 = 0.6, 0.3
        p_ids, p_lps = [0, 1], [math.log(p0), math.log(p1)]
        q_ids, q_lps = [2, 3], [math.log(0.5), math.log(0.4)]
        got = metrics.position_kld(p_ids, p_lps, q_ids, q_lps, ref_logprob=-800.0)
        self.assertTrue(math.isfinite(got))
        p_miss = 1.0 - p0
        expect = p0 * (math.log(p0) - (-800.0)) + p_miss * math.log(p_miss / 1.0)
        self.assertAlmostEqual(got, expect, places=9)
        self.assertGreater(got, 100.0)

    def test_kld_matched_token_tiny_quant_prob_stays_finite(self):
        # matched token with q = exp(-740) ~ 4e-322: p / q overflows float64 to inf
        # though p (ln p - ln q) is finite
        p0, p1 = 0.5, 0.3
        lp_q0 = -740.0
        p_ids, p_lps = [0, 1], [math.log(p0), math.log(p1)]
        q_ids, q_lps = [0, 1], [lp_q0, math.log(0.5)]
        got = metrics.position_kld(p_ids, p_lps, q_ids, q_lps)
        self.assertTrue(math.isfinite(got))
        q_miss = 1.0 - (math.exp(lp_q0) + 0.5)
        p_miss = 1.0 - (p0 + p1)
        expect = (p0 * (math.log(p0) - lp_q0) + p1 * math.log(p1 / 0.5)
                  + p_miss * math.log(p_miss / q_miss))
        self.assertAlmostEqual(got, expect, places=9)
        self.assertGreater(got, 100.0)

    def test_kld_duplicate_ids_and_length_mismatch_raise(self):
        with self.assertRaises(ValueError):
            metrics.position_kld([0, 0], [-0.1, -0.2], [0, 1], [-0.1, -0.2])
        with self.assertRaises(ValueError):
            metrics.position_kld([0, 1], [-0.1], [0, 1], [-0.1, -0.2])

    def test_tail_mass_validation(self):
        self.assertAlmostEqual(metrics.tail_mass([math.log(0.6), math.log(0.3)]), 0.1, places=12)
        with self.assertRaises(ValueError):
            metrics.tail_mass([math.log(0.7), math.log(0.6)])

    def test_flip_class_edges(self):
        thr = metrics.DEFAULT_MARGIN_THRESHOLD
        self.assertEqual(thr, math.log(2.0))
        self.assertEqual(metrics.flip_class(0.0), metrics.NEAR_TIE)
        self.assertEqual(metrics.flip_class(thr - 1e-12), metrics.NEAR_TIE)
        self.assertEqual(metrics.flip_class(thr), metrics.CONFIDENT)
        self.assertEqual(metrics.flip_class(thr + 1e-12), metrics.CONFIDENT)
        self.assertEqual(metrics.flip_class(1.0, threshold=2.0), metrics.NEAR_TIE)
        self.assertEqual(metrics.flip_class(3.0, threshold=2.0), metrics.CONFIDENT)
        with self.assertRaises(ValueError):
            metrics.flip_class(-0.1)
        with self.assertRaises(ValueError):
            metrics.flip_class(float('nan'))

    def test_margin_summary(self):
        s = metrics.margin_summary([0.1, 0.2, 0.5, 3.0, 4.0])
        self.assertEqual(s['count'], 5)
        self.assertEqual(s['median'], 0.5)
        self.assertEqual(s['min'], 0.1)
        self.assertEqual(s['max'], 4.0)
        self.assertAlmostEqual(s['fractionBelowThreshold'], 3 / 5)
        with self.assertRaises(ValueError):
            metrics.margin_summary([-1.0])
        with self.assertRaises(ValueError):
            metrics.margin_summary([])

    def _two_prompt_case(self):
        """Ref/quant arrays for 2 prompts x 2 positions with known agreement and flips."""
        # position layout: (p0,0) agree, (p0,1) near-tie flip, (p1,0) confident flip, (p1,1) agree
        ref_ids = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [5, 6, 7, 8], [5, 6, 7, 8]])
        q_ids = np.array([[1, 2, 3, 4], [2, 1, 3, 4], [6, 5, 7, 8], [5, 6, 7, 8]])
        ref_lps = np.log(np.array([[0.5, 0.2, 0.1, 0.05]] * 4))
        q_lps = np.log(np.array([[0.5, 0.2, 0.1, 0.05]] * 4))
        ref_margin = np.array([1.0, 0.2, 2.0, 3.0])
        q_margin = np.array([1.0, 0.2, 2.0, 3.0])
        prompt_index = np.array([0, 0, 1, 1], dtype=np.int32)
        token = np.array([1, 1, 5, 5], dtype=np.int32)
        ref = {'token': token, 'topk_ids': ref_ids, 'topk_logprobs': ref_lps, 'margin': ref_margin,
               'prompt_index': prompt_index, 'pos': np.arange(4, dtype=np.int32)}
        quant = {'token': token, 'topk_ids': q_ids, 'topk_logprobs': q_lps, 'margin': q_margin,
                 'prompt_index': prompt_index, 'pos': np.arange(4, dtype=np.int32),
                 'ref_logprob': np.log(np.array([0.5, 0.4, 0.3, 0.5]))}
        return ref, quant

    def test_compute_aggregates_and_flips(self):
        ref, quant = self._two_prompt_case()
        out = metrics.compute(ref, quant, prompt_labels=['a', 'b'])
        self.assertEqual(out['positions'], 4)
        self.assertEqual(out['k'], 4)
        self.assertEqual(out['top1Agreement'], {'agree': 2, 'total': 4, 'rate': 0.5})
        self.assertEqual(out['flips']['total'], 2)
        self.assertEqual(out['flips']['nearTie'], 1)     # margin 0.2 < ln 2
        self.assertEqual(out['flips']['confident'], 1)   # margin 2.0 >= ln 2
        self.assertAlmostEqual(out['meanRefLogprob']['quant'], float(np.mean(np.log([0.5, 0.4, 0.3, 0.5]))))
        self.assertEqual(len(out['perPrompt']), 2)
        p0, p1 = out['perPrompt']
        self.assertEqual((p0['label'], p0['positions'], p0['flips']['nearTie'], p0['flips']['confident']), ('a', 2, 1, 0))
        self.assertEqual((p1['label'], p1['flips']['nearTie'], p1['flips']['confident']), ('b', 0, 1))
        self.assertEqual(p0['firstFlip'], 1)
        self.assertEqual(p1['firstFlip'], 0)
        self.assertEqual(p0['flipMargins'], [0.2])
        self.assertEqual(p1['flipMargins'], [2.0])
        self.assertNotIn('confidentMargins', p0)
        self.assertEqual(out['flips']['refMargins'], [0.2, 2.0])
        classes = sorted(e['class'] for e in out['flipExamples'])
        self.assertEqual(classes, [metrics.CONFIDENT, metrics.NEAR_TIE])
        # agree positions have identical top-k -> 0; flip positions swap the top two
        # ids with the same probabilities -> 0.3 ln(2.5) each
        per_pos = [0.0, 0.3 * math.log(2.5), 0.3 * math.log(2.5), 0.0]
        self.assertAlmostEqual(out['kld']['mean'], float(np.mean(per_pos)), places=12)
        self.assertAlmostEqual(p0['meanKld'], float(np.mean(per_pos[:2])), places=12)
        self.assertAlmostEqual(p1['meanKld'], float(np.mean(per_pos[2:])), places=12)
        self.assertIn('lower bound', out['kld']['method'])

    def test_compute_custom_threshold(self):
        ref, quant = self._two_prompt_case()
        out = metrics.compute(ref, quant, margin_threshold=2.5)
        self.assertEqual(out['flips']['nearTie'], 2)   # margins 0.2 and 2.0 both below 2.5
        self.assertEqual(out['flips']['confident'], 0)
        self.assertEqual(out['marginThreshold'], 2.5)
        self.assertAlmostEqual(out['refMargin']['fractionBelowThreshold'], 3 / 4)  # 1.0, 0.2, 2.0 < 2.5
        out = metrics.compute(ref, quant, margin_threshold=0.1)
        self.assertEqual(out['flips']['confident'], 2)

    def test_compute_flip_margins_keep_both_classes_in_position_order(self):
        ref_ids = np.array([[1, 2, 3, 4]] * 4)
        q_ids = np.array([[2, 1, 3, 4], [1, 2, 3, 4], [2, 1, 3, 4], [2, 1, 3, 4]])
        lps = np.log(np.array([[0.5, 0.2, 0.1, 0.05]] * 4))
        ref_margin = np.array([3.0, 1.0, 0.1, 2.0])
        prompt_index = np.array([0, 0, 0, 0], dtype=np.int32)
        token = np.array([1, 1, 1, 1], dtype=np.int32)
        ref = {'token': token, 'topk_ids': ref_ids, 'topk_logprobs': lps, 'margin': ref_margin,
               'prompt_index': prompt_index, 'pos': np.arange(4, dtype=np.int32)}
        quant = {'token': token, 'topk_ids': q_ids, 'topk_logprobs': lps, 'margin': ref_margin,
                 'prompt_index': prompt_index, 'pos': np.arange(4, dtype=np.int32),
                 'ref_logprob': np.log(np.array([0.4, 0.5, 0.4, 0.4]))}
        out = metrics.compute(ref, quant)
        p0 = out['perPrompt'][0]
        self.assertEqual((p0['flips']['total'], p0['flips']['nearTie'], p0['flips']['confident']),
                         (3, 1, 2))
        self.assertEqual(p0['flipMargins'], [3.0, 0.1, 2.0])
        self.assertNotIn('confidentMargins', p0)
        self.assertEqual(out['flips']['refMargins'], [3.0, 0.1, 2.0])

    def test_compute_rejects_mismatches(self):
        ref, quant = self._two_prompt_case()
        bad = dict(quant)
        bad['token'] = quant['token'] + 1
        with self.assertRaises(ValueError):
            metrics.compute(ref, bad)
        bad = dict(quant)
        bad['topk_ids'] = quant['topk_ids'][:-1]
        with self.assertRaises(ValueError):
            metrics.compute(ref, bad)
        bad = dict(quant)
        bad['topk_ids'] = quant['topk_ids'][:, :1]
        bad['topk_logprobs'] = quant['topk_logprobs'][:, :1]
        with self.assertRaises(ValueError):
            metrics.compute(ref, bad)
        bad = dict(quant)
        del bad['ref_logprob']
        with self.assertRaises(ValueError):
            metrics.compute(ref, bad)

    def test_check_ranking(self):
        order = ['Q8_0', 'Q6_K', 'Q4_K_M']
        good = {'Q8_0': 0.01, 'Q6_K': 0.03, 'Q4_K_M': 0.09}
        res = metrics.check_ranking(good, order)
        self.assertTrue(res['holds'])
        self.assertEqual(res['observedOrder'], order)
        bad = {'Q8_0': 0.01, 'Q6_K': 0.12, 'Q4_K_M': 0.09}
        res = metrics.check_ranking(bad, order)
        self.assertFalse(res['holds'])
        self.assertEqual(res['violations'][0]['better'], 'Q6_K')
        self.assertEqual(res['violations'][0]['worse'], 'Q4_K_M')
        self.assertEqual(res['observedOrder'], ['Q8_0', 'Q4_K_M', 'Q6_K'])
        with self.assertRaises(ValueError):
            metrics.check_ranking({'Q8_0': 0.1}, order)


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_threads_and_ngl(self):
        self.assertEqual(engine.parse_threads(None), 24)
        self.assertEqual(engine.parse_threads('8'), 8)
        self.assertEqual(engine.parse_ngl(None), 0)
        self.assertEqual(engine.parse_ngl('99'), 99)
        for bad in ('0', '-1', '8x', ' 8', '513', '', 'abc'):
            with self.assertRaises(ValueError):
                engine.parse_threads(bad)
        for bad in ('-1', '1000', '9.9', 'x', ''):
            with self.assertRaises(ValueError):
                engine.parse_ngl(bad)

    def test_build_env_sets_and_strips(self):
        env = engine.build_env(8, 99, base={'CERTHEAD_THREADS': '4', 'PATH': 'x'})
        self.assertEqual(env['QC_THREADS'], '8')
        self.assertEqual(env['QC_NGL'], '99')
        self.assertNotIn('CERTHEAD_THREADS', env)
        self.assertEqual(env['PATH'], 'x')

    def _prompts(self, entries=None):
        path = self.dir / 'prompts.json'
        path.write_text(json.dumps({'prompts': entries or [{'id': 'a', 'prompt': PROMPTS[0]}]}), encoding='utf-8')
        return path

    def test_run_gen_parses_output(self):
        prompts = self._prompts([{'id': 'a', 'prompt': PROMPTS[0]}, {'id': 'b', 'prompt': PROMPTS[1]}])
        out = self.dir / 'gen.jsonl'
        parsed = engine.run(FAKE_BIN, 'gen', 'cache/BF16.gguf', prompts, out, k=K, steps=STEPS,
                            threads=8, ngl=0)
        self.assertEqual(parsed['header']['mode'], 'gen')
        self.assertEqual(parsed['header']['backend'], 'CPU')
        self.assertEqual(parsed['header']['threads'], 8)
        self.assertEqual(len(parsed['prompts']), 2)
        self.assertEqual(len(parsed['positions']), 2 * STEPS)
        self.assertEqual(parsed['end'], {'type': 'end', 'prompts': 2, 'positions': 2 * STEPS})
        self.assertEqual(parsed['stderr']['source'], 'QC_THREADS')
        arrays = engine.positions_to_arrays(parsed)
        self.assertEqual(arrays['topk_ids'].shape, (2 * STEPS, K))
        self.assertEqual(arrays['token'].tolist(), arrays['topk_ids'][:, 0].tolist())
        self.assertNotIn('ref_logprob', arrays)

    def test_run_force_parses_ref_fields(self):
        prompts = self._prompts([{'id': 'a', 'prompt_ids': fake.tokenize(PROMPTS[0], VOCAB),
                                  'reference': [5, 6]}])
        out = self.dir / 'force.jsonl'
        parsed = engine.run(FAKE_BIN, 'force', 'cache/Q4_K_M.gguf', prompts, out, k=K, threads=8, ngl=99)
        self.assertEqual(len(parsed['positions']), 2)
        self.assertEqual(parsed['positions'][0]['token'], 5)
        self.assertIn('refLogprob', parsed['positions'][0])
        ids = fake.tokenize(PROMPTS[0], VOCAB)
        expect = fake.row_stats(fake.logits_for(ids, 0, VOCAB, fake.DEFAULT_NOISE), K, ref=5)
        self.assertEqual(parsed['positions'][0]['refRank'], expect['ref_rank'])
        self.assertAlmostEqual(parsed['positions'][0]['refLogprob'], expect['ref_logprob'], places=9)
        self.assertEqual(parsed['header']['backend'], 'CUDA')
        arrays = engine.positions_to_arrays(parsed)
        expect1 = fake.row_stats(fake.logits_for(ids, 1, VOCAB, fake.DEFAULT_NOISE), K, ref=6)
        self.assertEqual(arrays['ref_rank'].tolist(), [expect['ref_rank'], expect1['ref_rank']])

    def _fault(self, fault, mode='gen', ngl=0):
        os.environ['FAKE_QC_FAULT'] = fault
        try:
            prompts = self._prompts([{'id': 'a', 'prompt': PROMPTS[0]},
                                     {'id': 'b', 'prompt': PROMPTS[1]}]) if mode == 'gen' else \
                self._prompts([{'id': 'a', 'prompt_ids': fake.tokenize(PROMPTS[0], VOCAB), 'reference': [5, 6]}])
            out = self.dir / 'out.jsonl'
            return engine.run(FAKE_BIN, mode, 'cache/BF16.gguf', prompts, out, k=K, steps=STEPS,
                              threads=8, ngl=ngl)
        finally:
            os.environ.pop('FAKE_QC_FAULT', None)

    def test_faults_fail_closed(self):
        cases = [('exit1', 'gen', 0), ('truncate', 'gen', 0), ('short_pos', 'gen', 0),
                 ('threads_header', 'gen', 0), ('ngl_ignored', 'gen', 99),
                 ('no_stderr_header', 'gen', 0), ('bad_tool', 'gen', 0),
                 ('nan_lse', 'gen', 0), ('unsorted_lp', 'gen', 0), ('positive_lp', 'gen', 0),
                 ('dup_topk', 'gen', 0), ('ref_fields_in_gen', 'gen', 0), ('wrong_pos_order', 'gen', 0),
                 ('missing_ref_fields', 'force', 0)]
        for fault, mode, ngl in cases:
            with self.subTest(fault=fault):
                with self.assertRaises(engine.EngineError):
                    self._fault(fault, mode=mode, ngl=ngl)

    def test_threads_mismatch_fails(self):
        # fake honours QC_THREADS; request 8, then check against a header that says 9
        os.environ['FAKE_QC_FAULT'] = 'threads_header'
        try:
            prompts = self._prompts()
            with self.assertRaises(engine.EngineError):
                engine.run(FAKE_BIN, 'gen', 'cache/BF16.gguf', prompts, self.dir / 'o.jsonl', k=K,
                           steps=STEPS, threads=8, ngl=0)
        finally:
            os.environ.pop('FAKE_QC_FAULT', None)

    def test_unknown_flag_and_bad_k(self):
        prompts = self._prompts()
        # unknown flag injected through a wrapper binary is covered by the fake's own parser
        rc, err = fake.render(['--mode', 'gen', '--bogus'], {})
        self.assertEqual(rc, 1)
        self.assertIn('unknown argument', err)
        with self.assertRaises(ValueError):
            engine.run(FAKE_BIN, 'score', 'm.gguf', prompts, self.dir / 'o.jsonl')
        with self.assertRaises(ValueError):
            engine.run(FAKE_BIN, 'gen', 'm.gguf', prompts, self.dir / 'o.jsonl', k=0)

    def test_missing_binary_fails(self):
        with self.assertRaises(engine.EngineError):
            engine.run(str(self.dir / 'nope.exe'), 'gen', 'm.gguf', self._prompts(), self.dir / 'o.jsonl')

    def test_parse_jsonl_rejects_bad_shapes(self):
        hdr = {'type': 'header', 'tool': 'qc_logits/1', 'mode': 'gen', 'model': 'm', 'k': 2, 'chat': False,
               'threads': 8, 'threads_batch': 8, 'n_ctx': 1024, 'n_vocab': 16, 'backend': 'CPU',
               'n_gpu_layers': 0, 'device': '-'}
        prompt = {'type': 'prompt', 'index': 0, 'id': 'a', 'n_prompt': 1, 'n_positions': 1,
                  'chat': False, 'prompt_ids': [1]}
        pos = {'type': 'pos', 'prompt': 0, 'pos': 0, 'token': 3, 'lse': 1.0, 'margin': 0.5,
               'topk_ids': [3, 4], 'topk_logprobs': [-1.0, -2.0]}
        end = {'type': 'end', 'prompts': 1, 'positions': 1}
        text = '\n'.join(json.dumps(x) for x in (hdr, prompt, pos, end))
        parsed = engine.parse_jsonl(text, expect_mode='gen', k=2)
        self.assertEqual(parsed['positions'][0]['token'], 3)
        with self.assertRaises(engine.EngineError):
            engine.parse_jsonl(text, expect_mode='force')
        with self.assertRaises(engine.EngineError):
            engine.parse_jsonl(text, k=4)
        bad_end = dict(end, positions=2)
        with self.assertRaises(engine.EngineError):
            engine.parse_jsonl('\n'.join(json.dumps(x) for x in (hdr, prompt, pos, bad_end)))
        with self.assertRaises(engine.EngineError):
            engine.parse_jsonl('not json')
        with self.assertRaises(engine.EngineError):
            engine.parse_jsonl('')
        bad_hdr = dict(hdr, backend='CUDA')
        with self.assertRaises(engine.EngineError):
            engine.parse_jsonl('\n'.join(json.dumps(x) for x in (bad_hdr, prompt, pos, end)))

    def test_read_build_flags(self):
        bdir = self.dir / 'build'
        bdir.mkdir()
        (bdir / 'CMakeCache.txt').write_text(
            '# comment\n//doc\nGGML_CUDA:BOOL=ON\nCMAKE_CUDA_ARCHITECTURES:STRING=86\n'
            'CMAKE_BUILD_TYPE:STRING=Release\nUNRELATED:STRING=x\n', encoding='utf-8')
        flags = engine.read_build_flags(bdir)
        self.assertEqual(flags, {'CMAKE_BUILD_TYPE': 'Release', 'CMAKE_CUDA_ARCHITECTURES': '86',
                                 'GGML_CUDA': 'ON'})
        with self.assertRaises(engine.EngineError):
            engine.read_build_flags(self.dir / 'missing')

    def test_provenance_requires_gpu_for_cuda(self):
        hdr = {'tool': 'qc_logits/1', 'mode': 'gen', 'threads': 8, 'threads_batch': 8, 'backend': 'CUDA',
               'device': 'Fake CUDA Device'}
        bdir = self.dir / 'build'
        bdir.mkdir()
        (bdir / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')
        # gpu injected: no nvidia-smi needed
        with self.assertRaises(engine.EngineError):
            engine.provenance(hdr, 8, 99, llama_repo=str(ROOT), build_dir=bdir, gpu={})
        prov = engine.provenance(hdr, 8, 99, llama_repo=str(ROOT), build_dir=bdir,
                                 gpu={'name': 'Fake GPU', 'driver': '1.0'})
        self.assertEqual(prov['gpu'], 'Fake GPU')
        self.assertEqual(prov['driver'], '1.0')
        self.assertEqual(prov['backend'], 'CUDA')
        self.assertEqual(prov['n_gpu_layers'], 99)
        self.assertEqual(prov['threads'], 8)
        self.assertEqual(len(prov['llamaCommit']), 40)
        cpu_hdr = dict(hdr, backend='CPU', device='-')
        prov = engine.provenance(cpu_hdr, 8, 0, llama_repo=str(ROOT), build_dir=bdir, gpu=None)
        self.assertEqual(prov['backend'], 'CPU')

    def test_gpu_info_shape(self):
        info = engine.gpu_info()
        if info is not None:
            self.assertIn('name', info)
            self.assertIn('driver', info)


class TestRefpackAndScorer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.build = self.dir / 'build'
        self.build.mkdir()
        (self.build / 'CMakeCache.txt').write_text(
            'GGML_CUDA:BOOL=ON\nCMAKE_CUDA_ARCHITECTURES:STRING=86\nCMAKE_BUILD_TYPE:STRING=Release\n',
            encoding='utf-8')
        self.bf16 = self.dir / 'LFM3-BF16.gguf'
        self.bf16.write_bytes(b'fake bf16 weights')
        self.q4 = self.dir / 'LFM3-Q4_K_M.gguf'
        self.q4.write_bytes(b'fake q4 weights')
        self.prompts = self.dir / 'prompts.json'
        self.prompts.write_text(json.dumps({'prompts': 0, 'prompts': PROMPTS}), encoding='utf-8')
        self.gpu = {'name': 'Fake GPU', 'driver': '1.0'}

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, name='pack', **kw):
        args = dict(binary=FAKE_BIN, k=K, steps=STEPS, threads=8, ngl=0, llama_repo=str(ROOT),
                    build_dir=self.build, gpu=self.gpu)
        args.update(kw)
        return refpack.build_refpack(self.bf16, self.prompts, self.dir / name, **args)

    def test_build_refpack_manifest_and_data(self):
        manifest = self._build()
        self.assertEqual(manifest['format'], refpack.REFPACK_FORMAT)
        self.assertEqual(manifest['tool']['version'], engine.TOOL_VERSION)
        self.assertEqual(manifest['model']['sha256'], refpack.sha256_file(self.bf16))
        self.assertEqual(manifest['model']['role'], 'reference')
        self.assertEqual(manifest['workload']['promptCount'], len(PROMPTS))
        self.assertEqual(manifest['workload']['positions'], len(PROMPTS) * STEPS)
        self.assertEqual(manifest['workload']['k'], K)
        self.assertFalse(manifest['workload']['chat'])
        self.assertEqual(manifest['engine']['backend'], 'CPU')
        self.assertEqual(manifest['engine']['threads'], 8)
        self.assertEqual(manifest['engine']['gpu'], 'Fake GPU')
        self.assertEqual(manifest['engine']['driver'], '1.0')
        self.assertEqual(len(manifest['engine']['llamaCommit']), 40)
        self.assertEqual(manifest['engine']['buildFlags']['GGML_CUDA'], 'ON')
        self.assertEqual(manifest['data']['sha256'],
                         refpack.sha256_file(self.dir / 'pack' / refpack.DATA_FILE))
        self.assertEqual(manifest['workload']['promptsSha256'],
                         refpack.prompts_hash(refpack.load_prompts_file(self.prompts), False, K, STEPS))
        loaded, arrays = refpack.load_refpack(self.dir / 'pack')
        self.assertEqual(loaded['format'], refpack.REFPACK_FORMAT)
        self.assertEqual(arrays['topk_ids'].shape, (len(PROMPTS) * STEPS, K))
        self.assertEqual(arrays['prompt_labels'].tolist(), ['p0', 'p1', 'p2'])
        self.assertEqual(int(arrays['prompt_offsets'][-1]), int(arrays['prompt_tokens'].size))

    def test_build_refpack_chat(self):
        manifest = self._build('chatpack', chat=True)
        self.assertTrue(manifest['workload']['chat'])
        self.assertTrue(manifest['chatTemplate'])
        loaded, arrays = refpack.load_refpack(self.dir / 'chatpack')
        self.assertTrue(loaded['workload']['chat'])
        raw = (self.dir / 'chatpack' / refpack.GEN_RAW_FILE).read_text(encoding='utf-8')
        first_prompt = json.loads(raw.splitlines()[1])
        self.assertTrue(first_prompt['chat'])
        self.assertIn('<|im_start|>', first_prompt['text'])

    def test_prompts_hash_changes_with_workload(self):
        entries = refpack.load_prompts_file(self.prompts)
        base = refpack.prompts_hash(entries, False, K, STEPS)
        self.assertNotEqual(base, refpack.prompts_hash(entries, True, K, STEPS))
        self.assertNotEqual(base, refpack.prompts_hash(entries, False, K + 1, STEPS))
        self.assertNotEqual(base, refpack.prompts_hash(entries, False, K, STEPS + 1))
        self.assertEqual(base, refpack.prompts_hash(entries, False, K, STEPS))

    def test_load_refpack_fails_closed_on_tampering(self):
        self._build()
        pack = self.dir / 'pack'
        data = pack / refpack.DATA_FILE
        original = data.read_bytes()
        data.write_bytes(original + b'\x00')
        with self.assertRaises(refpack.RefpackError) as ctx:
            refpack.load_refpack(pack)
        self.assertIn('sha256', str(ctx.exception))
        data.write_bytes(original)
        mpath = pack / refpack.MANIFEST_FILE
        manifest = json.loads(mpath.read_text(encoding='utf-8'))
        manifest['data']['sha256'] = '0' * 64
        mpath.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaises(refpack.RefpackError):
            refpack.load_refpack(pack)
        manifest = json.loads(mpath.read_text(encoding='utf-8'))
        manifest['format'] = 'something-else'
        mpath.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaises(refpack.RefpackError):
            refpack.load_refpack(pack)
        mpath.unlink()
        with self.assertRaises(refpack.RefpackError):
            refpack.load_refpack(pack)

    def test_load_refpack_fails_closed_on_bad_arrays(self):
        # gen-derived packs store the emitted (top-1) token, so a corrupted token is caught
        self._build(reference_logits='gen')
        pack = self.dir / 'pack'
        npz_path = pack / refpack.DATA_FILE
        with np.load(npz_path) as npz:
            arrays = {k: npz[k] for k in npz.files}
        broken = dict(arrays)
        broken['topk_ids'] = arrays['topk_ids'][:, :K - 1]
        np.savez(npz_path, **broken)
        mpath = pack / refpack.MANIFEST_FILE
        manifest = json.loads(mpath.read_text(encoding='utf-8'))
        manifest['data']['sha256'] = refpack.sha256_file(npz_path)   # hash matches, shape does not
        mpath.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaises(refpack.RefpackError):
            refpack.load_refpack(pack)
        broken = dict(arrays)
        broken['token'] = arrays['token'].copy()
        broken['token'][0] = (broken['token'][0] + 1) % VOCAB
        np.savez(npz_path, **broken)
        manifest['data']['sha256'] = refpack.sha256_file(npz_path)
        mpath.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaises(refpack.RefpackError):
            refpack.load_refpack(pack)

    def test_build_refpack_rejects_bad_input(self):
        with self.assertRaises(refpack.RefpackError):
            refpack.build_refpack(str(self.dir / 'missing.gguf'), self.prompts, self.dir / 'p',
                                  binary=FAKE_BIN, k=K, steps=STEPS, threads=8, ngl=0,
                                  llama_repo=str(ROOT), build_dir=self.build, gpu=self.gpu)
        with self.assertRaises(refpack.RefpackError):
            self._build(k=0)
        with self.assertRaises(refpack.RefpackError):
            self._build(steps=0)
        bad_prompts = self.dir / 'bad.json'
        bad_prompts.write_text('{"prompts": []}', encoding='utf-8')
        with self.assertRaises(refpack.RefpackError):
            refpack.build_refpack(self.bf16, bad_prompts, self.dir / 'p', binary=FAKE_BIN, k=K, steps=STEPS,
                                  threads=8, ngl=0, llama_repo=str(ROOT), build_dir=self.build, gpu=self.gpu)
        bad_prompts.write_text('not json', encoding='utf-8')
        with self.assertRaises(refpack.RefpackError):
            refpack.build_refpack(self.bf16, bad_prompts, self.dir / 'p', binary=FAKE_BIN, k=K, steps=STEPS,
                                  threads=8, ngl=0, llama_repo=str(ROOT), build_dir=self.build, gpu=self.gpu)

    def _score(self, quant, name='pack', **kw):
        args = dict(binary=FAKE_BIN, threads=8, ngl=0, workdir=self.dir / 'work',
                    llama_repo=str(ROOT), build_dir=self.build, gpu=self.gpu)
        args.update(kw)
        return scorer.score(self.dir / name, quant, **args)

    def test_score_reference_against_itself_is_perfect(self):
        self._build()
        res = self._score(self.bf16)
        m = res['metrics']
        self.assertEqual(m['positions'], len(PROMPTS) * STEPS)
        self.assertEqual(m['top1Agreement']['agree'], m['positions'])
        self.assertEqual(m['flips']['total'], 0)
        self.assertEqual(m['kld']['mean'], 0.0)
        self.assertAlmostEqual(m['meanRefLogprob']['quant'], m['meanRefLogprob']['ref'], places=12)
        self.assertEqual(res['quant']['sha256'], refpack.sha256_file(self.bf16))
        self.assertEqual(res['reference']['sha256'], refpack.sha256_file(self.bf16))
        self.assertEqual(res['engine']['threads'], 8)
        self.assertEqual(res['engine']['gpu'], 'Fake GPU')
        self.assertEqual(len(res['metrics']['perPrompt']), len(PROMPTS))

    def test_score_quant_has_flips_and_kld(self):
        self._build()
        res = self._score(self.q4)
        m = res['metrics']
        self.assertEqual(m['positions'], len(PROMPTS) * STEPS)
        self.assertEqual(m['flips']['total'], m['positions'] - m['top1Agreement']['agree'])
        self.assertEqual(m['flips']['nearTie'] + m['flips']['confident'], m['flips']['total'])
        self.assertGreater(m['kld']['mean'], 0.0)
        self.assertEqual(len(m['flipExamples']), m['flips']['total'])
        self.assertEqual(res['quant']['sha256'], refpack.sha256_file(self.q4))
        self.assertNotEqual(res['quant']['sha256'], res['reference']['sha256'])
        self.assertEqual(sum(p['flips']['total'] for p in m['perPrompt']), m['flips']['total'])

    def test_score_k_mismatch_and_missing_quant(self):
        self._build()
        with self.assertRaises(scorer.ScorerError):
            self._score(self.dir / 'missing.gguf')
        with self.assertRaises(scorer.ScorerError):
            scorer.score(self.dir / 'no-such-pack', self.q4, binary=FAKE_BIN, threads=8, ngl=0,
                         workdir=self.dir / 'work', llama_repo=str(ROOT), build_dir=self.build,
                         gpu=self.gpu)

    def test_score_fails_closed_when_force_output_disagrees(self):
        self._build()
        for fault in ('wrong_ref_token', 'wrong_prompt_ids', 'short_pos', 'truncate'):
            with self.subTest(fault=fault):
                os.environ['FAKE_QC_FAULT'] = fault
                try:
                    with self.assertRaises((scorer.ScorerError, engine.EngineError)):
                        self._score(self.q4)
                finally:
                    os.environ.pop('FAKE_QC_FAULT', None)

    def test_score_with_tampered_refpack_fails(self):
        self._build()
        data = self.dir / 'pack' / refpack.DATA_FILE
        data.write_bytes(data.read_bytes() + b'\x00')
        with self.assertRaises(scorer.ScorerError):
            self._score(self.q4)

    def test_force_prompts_layout(self):
        self._build()
        manifest, data = refpack.load_refpack(self.dir / 'pack')
        spec = scorer.build_force_prompts(manifest, data)
        self.assertEqual(len(spec['prompts']), len(PROMPTS))
        for pi, p in enumerate(spec['prompts']):
            self.assertEqual(p['prompt_ids'], fake.tokenize(PROMPTS[pi], VOCAB))
            self.assertEqual(len(p['reference']), STEPS)
            self.assertEqual(p['id'], f'p{pi}')


@unittest.skipUnless(os.environ.get('LLAMA_QC_BIN'), 'LLAMA_QC_BIN not set')
class TestRealBinary(unittest.TestCase):
    """Argument validation only (no model load); LLAMA_QC_GGUF adds a 1-step smoke."""

    def test_usage_errors_exit_nonzero(self):
        binary = os.environ['LLAMA_QC_BIN']
        res = subprocess.run([binary, '--mode', 'gen'], capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0)
        res = subprocess.run([binary, '--mode', 'bogus', '--model', 'x', '--prompts', 'y', '--out', 'z'],
                             capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0)

    def test_smoke(self):
        gguf = os.environ.get('LLAMA_QC_GGUF')
        if not gguf:
            self.skipTest('LLAMA_QC_GGUF not set')
        with tempfile.TemporaryDirectory() as tmp:
            prompts = Path(tmp) / 'p.json'
            prompts.write_text(json.dumps({'prompts': [{'id': 'a', 'prompt': 'The capital of France is'}]}),
                               encoding='utf-8')
            parsed = engine.run(os.environ['LLAMA_QC_BIN'], 'gen', gguf, prompts, Path(tmp) / 'o.jsonl',
                                k=4, steps=1, threads=4, ngl=0, timeout=300)
            self.assertEqual(len(parsed['positions']), 1)
            self.assertEqual(parsed['positions'][0]['token'], parsed['positions'][0]['topkIds'][0])


if __name__ == '__main__':
    unittest.main()

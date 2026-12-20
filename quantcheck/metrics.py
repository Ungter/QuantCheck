"""Fidelity metrics from stored top-k log-probabilities (roadmap step 2).

KLD(ref || quant) with only the top-k of each distribution is a *lower bound*:

  Let R be the reference top-k set and Q the quant top-k set, M = R ∩ Q. Merge
  every token outside M into one bucket: p̃ keeps p_i for i ∈ M and gives the
  bucket mass P = 1 - Σ_{i∈M} p_i; q̃ likewise with Q = 1 - Σ_{i∈M} q_i. Then

      KLD(p || q) = KLD(p̃ || q̃) + Σ_buckets p(b) KLD(p(·|b) || q(·|b))
                  ≥ KLD(p̃ || q̃)
                        = Σ_{i∈M} p_i ln(p_i / q_i) + P ln(P / Q)

  (data-processing inequality: coarsening never increases KL). The gap is the
  within-bucket divergence that the stored top-k cannot see. When k = vocab,
  M is the whole vocabulary, P = Q = 0 and the bound is the exact KLD.
  Convention 0 ln 0 = 0. The bucket mass Q is floored at TAIL_ZERO = 1e-12 so
  a quant whose stored top-k leaves no tail mass gives a large finite value
  instead of +inf; raising q only lowers the term, so the result stays a lower
  bound. Reference bucket mass below TAIL_ZERO is numerical noise and adds 0.

  When the exact quant probability q_t of the reference token t (the forced
  reference greedy token; normally the reference top-1) is known
  (quant['ref_logprob']), t is in the reference top-k R and t is outside the
  quant top-k Q, t is added to M with q_t = exp(ref_logprob): {t} becomes its
  own bucket instead of invisible tail mass. That is a finer partition of the
  true distributions, so the coarsened value can only rise, stays a lower bound
  on KLD(p || q) and stays at or above the top-k-only bound below.

Flip classes use the reference top-1 margin, margin = logit(top1) - logit(top2)
= ln(p1/p2) in nats (see tools/qc_logits.cpp). A top-1 disagreement is a
*near-tie* when the reference margin is below the threshold and *confident*
when it is at or above it. The default threshold is ln 2 ≈ 0.693: the reference
top-2 odds are under 2:1, i.e. the original model itself barely preferred its
top token. It is configurable per call.
"""
import math
import random

import numpy as np

DEFAULT_MARGIN_THRESHOLD = math.log(2.0)   # nats: reference top-2 odds under 2:1
NEAR_TIE = 'near_tie'
CONFIDENT = 'confident'
KLD_METHOD = ('coarsened lumped-tail lower bound: KLD(p̃||q̃) <= KLD(p||q); '
              'the reference token keeps its exact quant probability when it is in '
              'the reference top-k but missing from the quant top-k; exact when k == vocab')
EPS = 1e-9
TAIL_ZERO = 1e-12   # floor for the quant's lumped-bucket mass (see module docstring)

# Uncertainty in the verdict: prompt-level bootstrap and exact McNemar.
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260101
CI_LEVEL = 0.95
MCNEMAR_ALPHA = 0.05
CLEAR_PASS = 'clear pass'
CLEAR_FAIL = 'clear fail'
BORDERLINE = 'borderline'
CONFIDENCE_ORDER = {CLEAR_PASS: 0, BORDERLINE: 1, CLEAR_FAIL: 2}


def position_kld(ref_ids, ref_lps, quant_ids, quant_lps, ref_logprob=None, ref_token=None):
    """Lower-bound KLD(ref || quant) for one position from top-k ids and log-probs.

    `ref_logprob` is the quant's exact log-probability of the reference token
    (quant['ref_logprob']); `ref_token` is that token's id (default: the
    reference top-1). When it is in the reference top-k but missing from the
    quant's, it is added to the matched set with q = exp(ref_logprob): the
    worst flips leave the lumped tail, which is a finer partition, so the value
    stays a lower bound and never drops below the top-k-only one."""
    if len(ref_ids) != len(ref_lps) or len(quant_ids) != len(quant_lps):
        raise ValueError('ids and log-probabilities differ in length')
    if len(set(ref_ids)) != len(ref_ids) or len(set(quant_ids)) != len(quant_ids):
        raise ValueError('duplicate token ids in a top-k row')
    ref_p = {int(i): math.exp(float(lp)) for i, lp in zip(ref_ids, ref_lps)}
    quant_p = {int(i): math.exp(float(lp)) for i, lp in zip(quant_ids, quant_lps)}
    target = int(ref_token) if ref_token is not None else (int(ref_ids[0]) if len(ref_ids) else None)
    if ref_logprob is not None:
        ref_logprob = float(ref_logprob)
        if not math.isfinite(ref_logprob):
            raise ValueError(f'non-finite ref_logprob {ref_logprob!r}')
    kl = 0.0
    sum_p = sum_q = 0.0
    for tok in ref_p:
        p = ref_p[tok]
        if tok not in quant_p:
            if ref_logprob is not None and tok == target:
                q = math.exp(ref_logprob)
                if p > 0.0:
                    if q <= 0.0:
                        return math.inf
                    kl += p * math.log(p / q)
                sum_p += p
                sum_q += q
            continue
        q = quant_p[tok]
        if p > 0.0:
            if q <= 0.0:
                return math.inf
            kl += p * math.log(p / q)
        sum_p += p
        sum_q += q
    p_miss = 1.0 - sum_p
    q_miss = 1.0 - sum_q
    if p_miss < 0.0:
        if p_miss < -1e-6:
            raise ValueError(f'reference top-k mass exceeds 1 by {-p_miss:.6g}')
        p_miss = 0.0
    if q_miss < 0.0:
        if q_miss < -1e-6:
            raise ValueError(f'quant top-k mass exceeds 1 by {-q_miss:.6g}')
        q_miss = 0.0
    if p_miss > TAIL_ZERO:
        if q_miss < TAIL_ZERO:
            q_miss = TAIL_ZERO
        kl += p_miss * math.log(p_miss / q_miss)
    return kl


def tail_mass(topk_logprobs):
    """Mass outside the top-k: 1 - sum(exp(logprob)); validated >= 0."""
    mass = 1.0 - float(np.sum(np.exp(np.asarray(topk_logprobs, dtype=np.float64))))
    if mass < -1e-6:
        raise ValueError(f'top-k probabilities sum above 1 (tail {mass:.6g})')
    return max(mass, 0.0)


def flip_class(ref_margin, threshold=DEFAULT_MARGIN_THRESHOLD):
    """near_tie when the reference margin is below the threshold, else confident."""
    if not math.isfinite(float(ref_margin)) or ref_margin < 0.0:
        raise ValueError(f'invalid reference margin {ref_margin!r}')
    return NEAR_TIE if float(ref_margin) < float(threshold) else CONFIDENT


def _percentile(values, q):
    if len(values) == 0:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def margin_summary(margins, threshold=DEFAULT_MARGIN_THRESHOLD):
    """Distribution of reference margins and where the threshold sits in it."""
    arr = np.asarray(margins, dtype=np.float64)
    if arr.size == 0:
        raise ValueError('no reference margins')
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError('reference margins must be finite and non-negative')
    return {
        'threshold': float(threshold),
        'thresholdRule': 'near-tie when ref margin < threshold (ln(p1/p2) in nats); default ln 2',
        'count': int(arr.size),
        'mean': float(arr.mean()),
        'median': float(np.median(arr)),
        'p05': _percentile(arr, 5),
        'p25': _percentile(arr, 25),
        'p75': _percentile(arr, 75),
        'p95': _percentile(arr, 95),
        'min': float(arr.min()),
        'max': float(arr.max()),
        'fractionBelowThreshold': float(np.mean(arr < float(threshold))),
    }


def compute(ref, quant, *, margin_threshold=DEFAULT_MARGIN_THRESHOLD, prompt_labels=None):
    """Per-position and aggregate metrics for one quant against a reference pack.

    `ref` and `quant` are dicts of arrays with the same positions in the same
    order: token, topk_ids (N,k), topk_logprobs (N,k), margin, prompt_index.
    `quant` additionally has ref_logprob (log-probability the quant assigns to
    the reference token) and ref_rank."""
    ref_tokens = np.asarray(ref['token'], dtype=np.int64)
    q_tokens = np.asarray(quant['token'], dtype=np.int64)
    n = int(ref_tokens.size)
    if n == 0:
        raise ValueError('no positions to score')
    if int(q_tokens.size) != n:
        raise ValueError(f'quant has {q_tokens.size} positions, reference has {n}')
    if not np.array_equal(ref_tokens, q_tokens):
        raise ValueError('quant was not scored on the reference tokens (token mismatch)')
    ref_ids = np.asarray(ref['topk_ids'], dtype=np.int64)
    ref_lps = np.asarray(ref['topk_logprobs'], dtype=np.float64)
    q_ids = np.asarray(quant['topk_ids'], dtype=np.int64)
    q_lps = np.asarray(quant['topk_logprobs'], dtype=np.float64)
    if ref_ids.shape != q_ids.shape or ref_ids.shape[0] != n or ref_ids.shape[1] < 2:
        raise ValueError('top-k shapes differ or k < 2')
    ref_margins = np.asarray(ref['margin'], dtype=np.float64)
    ref_tail = np.asarray([tail_mass(ref_lps[i]) for i in range(n)])
    q_tail = np.asarray([tail_mass(q_lps[i]) for i in range(n)])
    if 'ref_logprob' not in quant:
        raise ValueError('quant result lacks ref_logprob (run qc_logits in force mode)')
    ref_lp_quant = np.asarray(quant['ref_logprob'], dtype=np.float64)
    if not np.all(np.isfinite(ref_lp_quant)):
        raise ValueError('non-finite ref_logprob')

    kld = np.asarray([position_kld(ref_ids[i], ref_lps[i], q_ids[i], q_lps[i],
                                   ref_logprob=float(ref_lp_quant[i]),
                                   ref_token=int(ref_tokens[i]))
                     for i in range(n)],
                     dtype=np.float64)
    agree = ref_ids[:, 0] == q_ids[:, 0]
    flips = np.flatnonzero(~agree)
    classes = [flip_class(ref_margins[i], margin_threshold) for i in flips]
    near = int(sum(1 for c in classes if c == NEAR_TIE))
    confident = int(len(classes) - near)
    prompt_index = np.asarray(ref['prompt_index'], dtype=np.int64)
    ref_own_lp = ref_lps[:, 0]
    flip_examples = [{
        'prompt': int(prompt_index[i]), 'pos': int(ref['pos'][i]) if 'pos' in ref else None,
        'refToken': int(ref_ids[i, 0]), 'quantToken': int(q_ids[i, 0]),
        'refTokenLabel': int(ref_tokens[i]),
        'refMargin': float(ref_margins[i]), 'class': flip_class(ref_margins[i], margin_threshold),
    } for i in flips]

    per_prompt = []
    for pi in sorted(set(int(x) for x in prompt_index)):
        sel = prompt_index == pi
        p_flips = [c for i, c in zip(flips, classes) if prompt_index[i] == pi]
        p_near = sum(1 for c in p_flips if c == NEAR_TIE)
        p_confident_margins = [float(ref_margins[i]) for i, c in zip(flips, classes)
                               if prompt_index[i] == pi and c == CONFIDENT]
        p_kld = kld[sel]
        p_agree = agree[sel]
        per_prompt.append({
            'prompt': pi,
            'label': (prompt_labels[pi] if prompt_labels is not None else f'p{pi}'),
            'positions': int(sel.sum()),
            'top1Agreement': {'agree': int(p_agree.sum()), 'total': int(sel.sum()),
                              'rate': float(p_agree.mean())},
            'meanKld': float(np.mean(p_kld)),
            'maxKld': float(np.max(p_kld)),
            'flips': {'total': len(p_flips), 'nearTie': p_near, 'confident': len(p_flips) - p_near},
            'confidentMargins': p_confident_margins,
            'meanRefLogprob': float(np.mean(ref_lp_quant[sel])),
            'meanRefTop1Logprob': float(np.mean(ref_own_lp[sel])),
            'firstFlip': int(np.flatnonzero(~p_agree)[0]) if (~p_agree).any() else None,
        })

    finite_kld = kld[np.isfinite(kld)]
    return {
        'positions': n,
        'k': int(ref_ids.shape[1]),
        'marginThreshold': float(margin_threshold),
        'top1Agreement': {'agree': int(agree.sum()), 'total': n, 'rate': float(agree.mean())},
        'kld': {
            'method': KLD_METHOD,
            'mean': float(np.mean(kld)) if np.all(np.isfinite(kld)) else math.inf,
            'median': float(np.median(finite_kld)) if finite_kld.size else math.inf,
            'p95': _percentile(finite_kld, 95) if finite_kld.size else math.inf,
            'max': float(np.max(kld)) if np.all(np.isfinite(kld)) else math.inf,
            'infinite': int(n - finite_kld.size),
            'meanRefTailMass': float(ref_tail.mean()),
            'meanQuantTailMass': float(q_tail.mean()),
        },
        'flips': {'total': int(flips.size), 'nearTie': near, 'confident': confident,
                  'nearTieRate': (near / flips.size) if flips.size else None,
                  'confidentRateOfPositions': confident / n,
                  'refMargins': [float(ref_margins[i]) for i in flips]},
        'meanRefLogprob': {'quant': float(np.mean(ref_lp_quant)), 'ref': float(np.mean(ref_own_lp))},
        'refMargin': margin_summary(ref_margins, margin_threshold),
        'perPrompt': per_prompt,
        'flipExamples': flip_examples,
    }


def check_ranking(kld_by_quant, expected_order):
    """Compare mean KLD across quants with the expected order (best -> worst).

    -> {'expectedOrder', 'observedOrder', 'holds': bool, 'violations': [...]}."""
    missing = [q for q in expected_order if q not in kld_by_quant]
    if missing:
        raise ValueError(f'missing quants for the ranking check: {missing}')
    observed = sorted(expected_order, key=lambda q: (kld_by_quant[q], expected_order.index(q)))
    violations = []
    for better, worse in zip(expected_order, expected_order[1:]):
        if kld_by_quant[better] > kld_by_quant[worse]:
            violations.append({'better': better, 'worse': worse,
                               'kldBetter': kld_by_quant[better], 'kldWorse': kld_by_quant[worse]})
    return {'expectedOrder': list(expected_order), 'observedOrder': observed,
            'holds': not violations, 'violations': violations}


# ------------------------------------------------------------------ uncertainty
def bootstrap_mean_ci(values, weights, *, floor=0.0, resamples=BOOTSTRAP_RESAMPLES,
                      seed=BOOTSTRAP_SEED, level=CI_LEVEL):
    """Percentile bootstrap CI of a weighted mean, resampling whole units
    (prompts) with replacement: positions inside one prompt are correlated, so
    the prompt is the resampling unit.

    `values[i]` is the per-prompt mean (or rate) and `weights[i]` its number of
    positions. `floor` is subtracted from each resampled mean and the result is
    clamped at 0 (the gated above-floor value). Fixed seed -> deterministic
    reports. Returns {'low', 'high'} or None without data; raises ValueError on
    invalid input (fail closed)."""
    if len(values) != len(weights):
        raise ValueError('bootstrap values and weights differ in length')
    if resamples < 1 or not 0.0 < level < 1.0:
        raise ValueError('bootstrap needs resamples >= 1 and 0 < level < 1')
    vals = [float(v) for v in values]
    wts = [float(w) for w in weights]
    if not vals:
        return None
    if any(not math.isfinite(v) for v in vals) or any(not math.isfinite(w) or w <= 0 for w in wts):
        raise ValueError('bootstrap values must be finite and weights positive')
    floor = float(floor)
    if not math.isfinite(floor):
        raise ValueError('bootstrap floor must be finite')
    n = len(vals)
    rng = random.Random(int(seed))
    means = []
    for _ in range(int(resamples)):
        sw = sv = 0.0
        for _ in range(n):
            j = rng.randrange(n)
            w = wts[j]
            sw += w
            sv += w * vals[j]
        means.append(max(0.0, sv / sw - floor))
    alpha = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(np.asarray(means, dtype=np.float64), [alpha, 100.0 - alpha])
    return {'low': float(lo), 'high': float(hi)}


def prompt_uncertainty(stats, *, kld_floor=0.0, flip_margin_floor=None,
                       resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
                       level=CI_LEVEL):
    """95% prompt-bootstrap intervals for one quant.

    `stats` is one entry per prompt (and variant): {'positions', 'meanKld',
    'confident', 'margins'} where `margins` are the reference margins of that
    prompt's confident flips. With `flip_margin_floor` (a measured noise floor's
    effective margin threshold) the flip-rate CI is for flips above the floor,
    else for all confident flips; `kld_floor` is subtracted from the mean KLD.
    Returns {'method', 'unit', 'resamples', 'seed', 'level', 'kldCi',
    'confidentFlipRateCi'}; an interval is None when its per-prompt data is
    missing or inconsistent."""
    kld_vals, weights, kld_ok = [], [], bool(stats)
    rate_vals, above_vals, flips_ok, above_ok = [], [], bool(stats), bool(stats)
    for s in stats or ():
        positions = int(s.get('positions') or 0)
        if positions <= 0:
            kld_ok = flips_ok = above_ok = False
            continue
        weights.append(positions)
        kld = s.get('meanKld')
        if kld is None or not math.isfinite(float(kld)):
            kld_ok = False
        else:
            kld_vals.append(float(kld))
        confident = int(s.get('confident') or 0)
        margins = s.get('margins')
        rate_vals.append(confident / positions)
        if not isinstance(margins, list) or len(margins) != confident:
            above_ok = False
        else:
            above = sum(1 for m in margins if float(m) > float(flip_margin_floor)) \
                if flip_margin_floor is not None else confident
            above_vals.append(above / positions)
    kld_ci = (bootstrap_mean_ci(kld_vals, weights, floor=kld_floor, resamples=resamples,
                                seed=seed, level=level) if kld_ok else None)
    if flip_margin_floor is None:
        flip_ci = (bootstrap_mean_ci(rate_vals, weights, resamples=resamples, seed=seed, level=level)
                   if flips_ok else None)
    elif not above_ok or not flips_ok:
        flip_ci = None
    else:
        flip_ci = bootstrap_mean_ci(above_vals, weights, resamples=resamples, seed=seed, level=level)
    return {'method': 'prompt bootstrap percentile', 'unit': 'prompt',
            'resamples': int(resamples), 'seed': int(seed), 'level': float(level),
            'kldCi': kld_ci, 'confidentFlipRateCi': flip_ci}


def check_confidence(value, threshold, ci=None):
    """'clear pass' when the CI upper bound is under the threshold, 'clear fail'
    when its lower bound is over it, else 'borderline' (also without a CI, so a
    strict gate never passes a check it cannot bound)."""
    if ci is None or value is None:
        return BORDERLINE
    if float(ci['high']) < float(threshold):
        return CLEAR_PASS
    if float(ci['low']) > float(threshold):
        return CLEAR_FAIL
    return BORDERLINE


def worst_confidence(labels):
    """Most severe label of an iterable ('clear pass' < 'borderline' < 'clear fail')."""
    labels = [x for x in labels if x in CONFIDENCE_ORDER]
    return max(labels, key=lambda x: CONFIDENCE_ORDER[x]) if labels else None


def mcnemar_exact_p(regressions, improvements):
    """Exact one-sided McNemar p-value on the discordant outcome pairs:
    P(Binomial(b + c, 1/2) >= b) with b = regressions (base passed, quant
    failed) and c = improvements (base failed, quant passed). No discordant
    pair -> 1.0 (no evidence of excess regressions)."""
    b, c = int(regressions), int(improvements)
    if b < 0 or c < 0:
        raise ValueError('regressions and improvements must be non-negative')
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(b, n + 1))
    return tail / (2 ** n)


def outcome_confidence(value, threshold, p_value):
    """Confidence label of one outcome preset check: clear fail above the
    threshold; borderline when the exact McNemar test still shows significantly
    more regressions than improvements (p <= MCNEMAR_ALPHA); else clear pass."""
    if value is None or threshold is None:
        return BORDERLINE
    if int(value) > int(threshold):
        return CLEAR_FAIL
    if p_value is not None and float(p_value) <= MCNEMAR_ALPHA:
        return BORDERLINE
    return CLEAR_PASS

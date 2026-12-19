import { describe, expect, it } from 'vitest'
import { argmax, comparePosition, kldCoarsened, logprobsAt, logSumExp, summarize, tailMass, topK, TAIL_FLOOR } from './score.ts'

const logits = Float32Array.from([1, 3, 2, 0, -1])

describe('logSumExp / argmax', () => {
  it('matches the direct computation', () => {
    const expected = Math.log([1, 3, 2, 0, -1].reduce((a, v) => a + Math.exp(v), 0))
    expect(logSumExp(logits)).toBeCloseTo(expected, 12)
  })

  it('reads a window inside a larger buffer', () => {
    const big = Float32Array.from([99, 99, 1, 3, 2, 0, -1, 99])
    expect(logSumExp(big, 2, 5)).toBeCloseTo(logSumExp(logits), 12)
    expect(argmax(big, 2, 5)).toBe(1)
  })

  it('fails closed on an empty window or a non-finite logit', () => {
    expect(() => logSumExp(logits, 0, 0)).toThrow(/at least one logit/)
    expect(() => logSumExp(Float32Array.from([0, NaN]))).toThrow(/non-finite/)
    expect(() => argmax(logits, 0, 0)).toThrow(/at least one logit/)
  })
})

describe('topK / logprobsAt', () => {
  it('returns ids descending with log-probabilities that sum below 1', () => {
    const top = topK(logits, 3)
    expect(top.ids).toEqual([1, 2, 0])
    const lse = logSumExp(logits)
    expect(top.logprobs[0]).toBeCloseTo(3 - lse, 12)
    expect(top.logprobs.reduce((a, lp) => a + Math.exp(lp), 0)).toBeLessThan(1)
  })

  it('covers the whole vocabulary when k equals its size', () => {
    const top = topK(logits, logits.length)
    expect(top.ids).toEqual([1, 2, 0, 3, 4])
    expect(top.logprobs.reduce((a, lp) => a + Math.exp(lp), 0)).toBeCloseTo(1, 12)
  })

  it('rejects a bad k and out-of-range token ids', () => {
    expect(() => topK(logits, 0)).toThrow(/1 <= k <= 5/)
    expect(() => topK(logits, 6)).toThrow(/1 <= k <= 5/)
    expect(() => logprobsAt(logits, [5], logSumExp(logits))).toThrow(/outside the vocabulary/)
  })

  it('reads logprobs at explicit ids in the requested order', () => {
    const lse = logSumExp(logits)
    const lp = logprobsAt(logits, [0, 1], lse)
    expect(lp[0]).toBeCloseTo(1 - lse, 12)
    expect(lp[1]).toBeCloseTo(3 - lse, 12)
  })
})

describe('kldCoarsened', () => {
  const p = topK(logits, 3)
  const q = topK(Float32Array.from([1.2, 2.9, 2.1, 0.1, -0.9]), 3)

  it('is zero for identical distributions', () => {
    expect(kldCoarsened(p, p)).toBeCloseTo(0, 12)
  })

  it('is zero when the buckets cover the whole vocabulary (exact KLD)', () => {
    const full = topK(logits, logits.length)
    const other = topK(Float32Array.from([1.1, 2.8, 2.2, 0.2, -0.8]), logits.length)
    expect(kldCoarsened(full, full)).toBeCloseTo(0, 12)
    expect(kldCoarsened(full, other)).toBeGreaterThan(0)
  })

  it('is a lower bound of the full-vocab KLD when the tail is lumped', () => {
    const fullP = topK(logits, logits.length)
    const fullQ = topK(Float32Array.from([1.2, 2.9, 2.1, 0.1, -0.9]), logits.length)
    const exact = kldCoarsened(fullP, fullQ)
    const coarsened = kldCoarsened(topK(logits, 2), topK(Float32Array.from([1.2, 2.9, 2.1, 0.1, -0.9]), 2))
    expect(coarsened).toBeLessThanOrEqual(exact + 1e-12)
  })

  it('floors a vanishing tail bucket', () => {
    const sharp = { ids: [0, 1], logprobs: [0, -60] }
    expect(tailMass(sharp.logprobs)).toBe(TAIL_FLOOR)
    expect(kldCoarsened(sharp, sharp)).toBeCloseTo(0, 12)
  })

  it('rejects distributions with different buckets', () => {
    expect(() => kldCoarsened(p, topK(logits, 2))).toThrow(/same buckets/)
    expect(() => kldCoarsened(p, { ids: [2, 1, 0], logprobs: p.logprobs })).toThrow(/bucket 0 differs/)
  })
})

describe('comparePosition / summarize', () => {
  const recorded = topK(logits, 3)

  it('detects agreement and disagreement of the top-1 token', () => {
    const lse = logSumExp(logits)
    const same = comparePosition(recorded, { top1: recorded.ids[0]!, logprobs: logprobsAt(logits, recorded.ids, lse) })
    expect(same.top1Agree).toBe(true)
    expect(same.kld).toBeCloseTo(0, 12)
    const flipped = comparePosition(recorded, { top1: recorded.ids[1]!, logprobs: logprobsAt(logits, recorded.ids, lse) })
    expect(flipped.top1Agree).toBe(false)
  })

  it('rejects a browser distribution that does not cover the recorded buckets', () => {
    expect(() => comparePosition(recorded, { top1: 1, logprobs: [0, -1] })).toThrow(/cover the recorded buckets/)
  })

  it('summarizes agreement, mean and max KLD over positions', () => {
    const lse = logSumExp(logits)
    const good = { top1: 1, logprobs: logprobsAt(logits, recorded.ids, lse) }
    const otherLogits = Float32Array.from([1.2, 2.0, 2.9, 0.1, -0.9])
    const other = topK(otherLogits, 3)
    const bad = { top1: other.ids[0]!, logprobs: logprobsAt(otherLogits, recorded.ids, logSumExp(otherLogits)) }
    const summary = summarize([
      { pos: 0, recorded, browser: good },
      { pos: 1, recorded, browser: bad },
    ])
    expect(summary.positions).toBe(2)
    expect(summary.top1Agree).toBe(1)
    expect(summary.kldMean).toBeCloseTo(summary.kldMax / 2, 12)
    expect(summary.perPosition[1]!.browserTop1).toBe(other.ids[0])
    expect(() => summarize([])).toThrow(/at least one position/)
  })
})

/**
 * Teacher-forced scoring maths for the browser demo. Pure functions over logit arrays: the same
 * definitions as quantcheck/metrics.py, so the browser's numbers are comparable with the recorded
 * CUDA/CPU results:
 *   logprob(i) = logits[i] - lse(logits)            (nats)
 *   top-1      = argmax(logits)
 *   KLD        = coarsened KLD(p||q) over the same bucket ids + one tail bucket
 *                (a lower bound of the full-vocab KLD, exact when the ids cover the vocab)
 */

/** Tail bucket floor, same convention as quantcheck/metrics.py. */
export const TAIL_FLOOR = 1e-12

export interface TopKDistribution {
  /** Token ids, descending by logprob. */
  ids: number[]
  /** Natural-log probabilities for `ids`, in the same order. */
  logprobs: number[]
}

export interface PositionScore {
  /** WebGPU argmax at this position. */
  top1: number
  /** WebGPU log-probability of the reference token. */
  refLogprob: number
  /** WebGPU log-probabilities for the comparison distribution's ids (same order). */
  logprobs: number[]
}

/** log-sum-exp of `logits[offset .. offset+length)`, computed in float64. */
export function logSumExp(logits: Float32Array, offset = 0, length = logits.length - offset): number {
  if (length <= 0) throw new Error('logSumExp needs at least one logit')
  let max = -Infinity
  for (let i = 0; i < length; i++) {
    const v = logits[offset + i]!
    if (v > max) max = v
  }
  if (!Number.isFinite(max)) throw new Error('logSumExp: non-finite logit (model output is broken)')
  let sum = 0
  for (let i = 0; i < length; i++) sum += Math.exp(logits[offset + i]! - max)
  if (!Number.isFinite(sum)) throw new Error('logSumExp: non-finite logit (model output is broken)')
  return max + Math.log(sum)
}

export function argmax(logits: Float32Array, offset = 0, length = logits.length - offset): number {
  if (length <= 0) throw new Error('argmax needs at least one logit')
  let best = 0
  let bestValue = logits[offset]!
  for (let i = 1; i < length; i++) {
    const v = logits[offset + i]!
    if (v > bestValue) {
      bestValue = v
      best = i
    }
  }
  return best
}

/** Top-k ids + logprobs of `logits[offset .. offset+length)`, descending. */
export function topK(logits: Float32Array, k: number, offset = 0, length = logits.length - offset): TopKDistribution {
  if (!Number.isInteger(k) || k < 1 || k > length) throw new Error(`topK needs 1 <= k <= ${length} (got ${k})`)
  const ids: number[] = []
  const values: number[] = []
  for (let i = 0; i < length; i++) {
    const v = logits[offset + i]!
    if (ids.length === k && v <= values[k - 1]!) continue
    let at = ids.length
    while (at > 0 && values[at - 1]! < v) at--
    ids.splice(at, 0, i)
    values.splice(at, 0, v)
    if (ids.length > k) {
      ids.pop()
      values.pop()
    }
  }
  const lse = logSumExp(logits, offset, length)
  return { ids, logprobs: values.map((v) => v - lse) }
}

/** Log-probabilities of the given token ids, in nats. */
export function logprobsAt(
  logits: Float32Array,
  ids: readonly number[],
  lse: number,
  offset = 0,
  length = logits.length - offset,
): number[] {
  return ids.map((id) => {
    if (!Number.isInteger(id) || id < 0 || id >= length) throw new Error(`token id ${id} outside the vocabulary (${length})`)
    return logits[offset + id]! - lse
  })
}

/** Mass left over by the listed logprobs, floored (the tail bucket). */
export function tailMass(logprobs: readonly number[]): number {
  let listed = 0
  for (const lp of logprobs) listed += Math.exp(lp)
  return Math.max(1 - listed, TAIL_FLOOR)
}

/**
 * Coarsened KLD(p || q) in nats over the same bucket ids plus one tail bucket. `p` and `q` must
 * list the same ids in the same order; each tail bucket carries the probability mass the listed
 * ids leave over (floored at TAIL_FLOOR), so the result is a lower bound of the full-vocab KLD.
 */
export function kldCoarsened(p: TopKDistribution, q: TopKDistribution): number {
  if (p.ids.length !== q.ids.length) throw new Error('kldCoarsened: distributions must have the same buckets')
  for (let i = 0; i < p.ids.length; i++) {
    if (p.ids[i] !== q.ids[i]) throw new Error(`kldCoarsened: bucket ${i} differs (${p.ids[i]} vs ${q.ids[i]})`)
  }
  let total = 0
  for (let i = 0; i < p.ids.length; i++) {
    const pMass = Math.exp(p.logprobs[i]!)
    const qMass = Math.max(Math.exp(q.logprobs[i]!), TAIL_FLOOR)
    if (pMass > 0) total += pMass * (p.logprobs[i]! - Math.log(qMass))
  }
  const pTail = tailMass(p.logprobs)
  const qTail = tailMass(q.logprobs)
  return total + pTail * (Math.log(pTail) - Math.log(qTail))
}

export interface PositionComparison {
  top1Agree: boolean
  kld: number
}

/** One position: does the browser's top-1 match the recorded distribution, and how far is it? */
export function comparePosition(recorded: TopKDistribution, browser: { top1: number; logprobs: number[] }): PositionComparison {
  if (browser.logprobs.length !== recorded.ids.length) {
    throw new Error('comparePosition: browser logprobs must cover the recorded buckets')
  }
  return {
    top1Agree: browser.top1 === recorded.ids[0],
    kld: kldCoarsened(recorded, { ids: recorded.ids, logprobs: browser.logprobs }),
  }
}

export interface PromptComparison {
  positions: number
  top1Agree: number
  kldMean: number
  kldMax: number
  perPosition: Array<{ pos: number; top1Agree: boolean; kld: number; browserTop1: number; recordedTop1: number }>
}

export function summarize(rows: Array<{ pos: number; recorded: TopKDistribution; browser: { top1: number; logprobs: number[] } }>): PromptComparison {
  if (rows.length === 0) throw new Error('summarize needs at least one position')
  const perPosition = rows.map((row) => {
    const c = comparePosition(row.recorded, row.browser)
    return { pos: row.pos, top1Agree: c.top1Agree, kld: c.kld, browserTop1: row.browser.top1, recordedTop1: row.recorded.ids[0]! }
  })
  const klds = perPosition.map((p) => p.kld)
  return {
    positions: perPosition.length,
    top1Agree: perPosition.filter((p) => p.top1Agree).length,
    kldMean: klds.reduce((a, b) => a + b, 0) / klds.length,
    kldMax: Math.max(...klds),
    perPosition,
  }
}

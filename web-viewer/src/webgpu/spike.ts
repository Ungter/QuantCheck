/**
 * Dev-only spike page: proves what the browser can and cannot do with each runtime. Driven by
 * web-viewer/scripts/webgpu-spike.mjs through window.__spike; not part of the production build.
 *
 * Hybrid decision (docs/quant-check/webgpu.md): route A runs the exact Q4_K_M GGUF bytes but its
 * bundle decodes greedily with a fused lm_head (no logits), so it provides the teacher-forced
 * top-1 path (one greedy step per reference position, flip classes from the reference margins);
 * route B (ONNX q4f16, a different quantization format) provides full-vocab logits and KLD.
 */
import { ROUTE_A, ROUTE_B, RUNTIME_URL, SPACE_SHA, requireGpuAdapter, type AdapterInfo } from './config'
import {
  importRouteA,
  loadRouteA,
  probeRouteAForward,
  routeAGreedyPick,
  type RouteAForwardAttempt,
  type RouteALoadProbe,
  type RouteAModel,
  type RouteAStaticProbe,
} from './routeA'
import { forwardTeacherForced, loadRouteB, type LoadedRouteB } from './routeB'
import { argmax, comparePosition, logSumExp, logprobsAt, type TopKDistribution } from './score'

/** Flip classes, same definition as quantcheck/metrics.py (near-tie when ref margin < ln 2). */
export const DEFAULT_MARGIN_THRESHOLD = Math.LN2
export type FlipClass = 'agree' | 'near_tie' | 'confident'

export interface ScoreRequest {
  promptIds: number[]
  refTokens: number[]
  /** Recorded comparison distributions per continuation position, keyed by name. */
  recorded: Record<string, TopKDistribution[]>
}

export interface ComparisonSummary {
  name: string
  top1Agree: number
  kldMean: number
  kldMax: number
  refLogprobMean: number
  perPosition: Array<{ pos: number; top1: number; top1Agree: boolean; kld: number; refLogprob: number }>
}

export interface ScoreResponse {
  promptLength: number
  sequenceLength: number
  positions: number
  forwardMs: number
  readMs: number
  comparisons: ComparisonSummary[]
}

export interface Top1Request {
  promptIds: number[]
  refTokens: number[]
  /** Reference top-1 token id per continuation position. */
  refTop1: number[]
  /** Reference top-1 margin per continuation position (nats). */
  refMargins: number[]
  /** Recorded CUDA top-1 token id per continuation position. */
  cudaTop1: number[]
  marginThreshold?: number
}

export interface Top1Response {
  positions: number
  top1Agree: number
  cudaAgree: number
  flips: { agree: number; near_tie: number; confident: number }
  totalMs: number
  msPerPosition: number
  perPosition: Array<{
    pos: number
    picked: number
    refTop1: number
    cudaTop1: number
    agree: boolean
    cudaAgree: boolean
    flip: FlipClass
    refMargin: number
  }>
}

const log: string[] = []
const note = (line: string): void => {
  log.push(`${new Date().toISOString()} ${line}`)
}

let routeA: { model: RouteAModel; probe: RouteALoadProbe } | null = null
let routeB: LoadedRouteB | null = null

async function adapter(): Promise<AdapterInfo> {
  const { info } = await requireGpuAdapter()
  note(`adapter ${info.vendor} ${info.architecture} ${info.description}`)
  return info
}

async function routeAStatic(): Promise<RouteAStaticProbe> {
  const { probe } = await importRouteA()
  note(`route A exports ${probe.exports.join(', ')}`)
  return probe
}

async function routeALoad(): Promise<RouteALoadProbe> {
  if (routeA) return routeA.probe
  const { model, probe } = await loadRouteA((event) => {
    const e = event as { status?: string; progress?: number; file?: string }
    if (e.status === 'ready' || e.progress === 100) note(`route A load ${e.status ?? ''} ${e.file ?? ''}`)
  })
  routeA = { model, probe }
  note(`route A loaded in ${probe.loadMs} ms (runtime ${probe.runtimeType}, contextLength ${probe.contextLength})`)
  return probe
}

/** Try every route A logits path over the first prompt; returns the recorded errors as evidence. */
async function routeAForward(request: { promptIds: number[]; refTokens: number[] }): Promise<RouteAForwardAttempt[]> {
  if (!routeA) throw new Error('route A model is not loaded; call routeALoad first')
  const attempts = await probeRouteAForward(routeA.model, request.promptIds, request.refTokens)
  for (const attempt of attempts) note(`route A ${attempt.path}: ${attempt.ok ? 'ok' : 'failed'} — ${attempt.detail}`)
  return attempts
}

/**
 * Route A teacher-forced top-1: at every reference position t, greedy-decode one token from
 * prompt + reference[:t] and compare it with the reference top-1 (flip class from the reference
 * margin) and the recorded CUDA top-1.
 */
async function routeATop1(request: Top1Request): Promise<Top1Response> {
  if (!routeA) throw new Error('route A model is not loaded; call routeALoad first')
  const { promptIds, refTokens, refTop1, refMargins, cudaTop1 } = request
  const positions = refTokens.length
  if (refTop1.length !== positions || refMargins.length !== positions || cudaTop1.length !== positions) {
    throw new Error('routeATop1: refTop1, refMargins and cudaTop1 must match refTokens in length')
  }
  const threshold = request.marginThreshold ?? DEFAULT_MARGIN_THRESHOLD
  const perPosition: Top1Response['perPosition'] = []
  const flips = { agree: 0, near_tie: 0, confident: 0 }
  let top1Agree = 0
  let cudaAgree = 0
  const started = performance.now()
  for (let j = 0; j < positions; j++) {
    const ids = [...promptIds, ...refTokens.slice(0, j)]
    const picked = await routeAGreedyPick(routeA.model, ids)
    const agree = picked === refTop1[j]
    const agreesWithCuda = picked === cudaTop1[j]
    const flip: FlipClass = agree ? 'agree' : refMargins[j]! < threshold ? 'near_tie' : 'confident'
    flips[flip]++
    if (agree) top1Agree++
    if (agreesWithCuda) cudaAgree++
    perPosition.push({ pos: j, picked, refTop1: refTop1[j]!, cudaTop1: cudaTop1[j]!, agree, cudaAgree: agreesWithCuda, flip, refMargin: refMargins[j]! })
  }
  const totalMs = Math.round(performance.now() - started)
  note(
    `route A top-1 over ${positions} positions: agree ${top1Agree}/${positions}, cuda agree ${cudaAgree}/${positions}, flips ${flips.agree}/${flips.near_tie}/${flips.confident} in ${totalMs} ms`,
  )
  return { positions, top1Agree, cudaAgree, flips, totalMs, msPerPosition: totalMs / positions, perPosition }
}

async function routeBLoad(): Promise<{ loadMs: number; vocabSize: number; repo: string; revision: string; dtype: string }> {
  if (routeB) {
    return { loadMs: routeB.loadMs, vocabSize: routeB.vocabSize, repo: ROUTE_B.repo, revision: ROUTE_B.revision, dtype: ROUTE_B.dtype }
  }
  routeB = await loadRouteB((event) => {
    if (event.status === 'ready') note(`route B ready`)
  })
  note(`route B loaded in ${routeB.loadMs} ms`)
  return { loadMs: routeB.loadMs, vocabSize: routeB.vocabSize, repo: ROUTE_B.repo, revision: ROUTE_B.revision, dtype: ROUTE_B.dtype }
}

/**
 * Route B teacher-forced scoring: one forward over prompt + continuation, full-vocab logits per
 * continuation position, compared against every recorded distribution by name.
 */
async function routeBScore(request: ScoreRequest): Promise<ScoreResponse> {
  if (!routeB) throw new Error('route B model is not loaded; call routeBLoad first')
  const { promptIds, refTokens, recorded } = request
  const names = Object.keys(recorded)
  if (names.length === 0) throw new Error('routeBScore: at least one recorded distribution set is required')
  for (const name of names) {
    if (recorded[name]!.length !== refTokens.length) {
      throw new Error(`routeBScore: recorded[${name}] has ${recorded[name]!.length} positions, reference ${refTokens.length}`)
    }
  }
  const inputIds = [...promptIds, ...refTokens]
  const started = performance.now()
  const { logits, vocab, firstRow } = await forwardTeacherForced(routeB.model, inputIds, promptIds.length)
  const forwardMs = Math.round(performance.now() - started)
  const readStarted = performance.now()
  const perPosition = new Map<string, ComparisonSummary['perPosition']>(names.map((name) => [name, []]))
  const summaries = new Map<string, { agree: number; kldSum: number; kldMax: number; refSum: number }>(
    names.map((name) => [name, { agree: 0, kldSum: 0, kldMax: 0, refSum: 0 }]),
  )
  for (let j = 0; j < refTokens.length; j++) {
    const offset = (firstRow + j) * vocab
    const lse = logSumExp(logits, offset, vocab)
    const top1 = argmax(logits, offset, vocab)
    for (const name of names) {
      const row = recorded[name]![j]!
      const browser = { top1, logprobs: logprobsAt(logits, row.ids, lse, offset, vocab) }
      const comparison = comparePosition(row, browser)
      const refLogprob = logprobsAt(logits, [refTokens[j]!], lse, offset, vocab)[0]!
      const summary = summaries.get(name)!
      if (comparison.top1Agree) summary.agree++
      summary.kldSum += comparison.kld
      if (comparison.kld > summary.kldMax) summary.kldMax = comparison.kld
      summary.refSum += refLogprob
      perPosition.get(name)!.push({ pos: j, top1, top1Agree: comparison.top1Agree, kld: comparison.kld, refLogprob })
    }
  }
  const readMs = Math.round(performance.now() - readStarted)
  const comparisons: ComparisonSummary[] = names.map((name) => {
    const summary = summaries.get(name)!
    return {
      name,
      top1Agree: summary.agree,
      kldMean: summary.kldSum / refTokens.length,
      kldMax: summary.kldMax,
      refLogprobMean: summary.refSum / refTokens.length,
      perPosition: perPosition.get(name)!,
    }
  })
  for (const comparison of comparisons) {
    note(`route B vs ${comparison.name}: agree ${comparison.top1Agree}/${refTokens.length}, kldMean ${comparison.kldMean.toExponential(3)}`)
  }
  return {
    promptLength: promptIds.length,
    sequenceLength: inputIds.length,
    positions: refTokens.length,
    forwardMs,
    readMs,
    comparisons,
  }
}

async function dispose(): Promise<void> {
  const model = routeA?.model
  routeA = null
  await model?.dispose?.()
  const b = routeB
  routeB = null
  await b?.model.dispose?.()
}

declare global {
  interface Window {
    __spike: {
      adapter: typeof adapter
      routeAStatic: typeof routeAStatic
      routeALoad: typeof routeALoad
      routeAForward: typeof routeAForward
      routeATop1: typeof routeATop1
      routeBLoad: typeof routeBLoad
      routeBScore: typeof routeBScore
      dispose: typeof dispose
      log: string[]
      config: typeof spikeConfig
    }
  }
}

const spikeConfig = { runtimeUrl: RUNTIME_URL, spaceSha: SPACE_SHA, routeA: ROUTE_A, routeB: ROUTE_B }

window.__spike = {
  adapter,
  routeAStatic,
  routeALoad,
  routeAForward,
  routeATop1,
  routeBLoad,
  routeBScore,
  dispose,
  log,
  config: spikeConfig,
}



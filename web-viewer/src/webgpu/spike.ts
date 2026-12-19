/**
 * Dev-only spike page: proves what the browser can and cannot do with each runtime. Driven by
 * web-viewer/scripts/webgpu-spike.mjs through window.__spike; not part of the production build.
 */
import { ROUTE_A, ROUTE_B, RUNTIME_URL, SPACE_SHA, requireGpuAdapter, type AdapterInfo } from './config'
import { importRouteA, loadRouteA, type RouteALoadProbe, type RouteAStaticProbe } from './routeA'
import { forwardTeacherForced, loadRouteB, type LoadedRouteB } from './routeB'
import { argmax, comparePosition, logSumExp, logprobsAt, type TopKDistribution } from './score'

export interface ScoreRequest {
  promptIds: number[]
  refTokens: number[]
  /** Recorded comparison distribution per continuation position (CUDA force output). */
  recorded: TopKDistribution[]
}

export interface ScoreResponse {
  promptLength: number
  sequenceLength: number
  positions: number
  top1Agree: number
  kldMean: number
  kldMax: number
  refLogprobMean: number
  forwardMs: number
  readMs: number
  perPosition: Array<{ pos: number; top1: number; top1Agree: boolean; kld: number; refLogprob: number }>
}

const log: string[] = []
const note = (line: string): void => {
  log.push(`${new Date().toISOString()} ${line}`)
}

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
  const { model, probe } = await loadRouteA((event) => {
    const e = event as { status?: string; progress?: number; file?: string }
    if (e.status === 'ready' || e.progress === 100) note(`route A load ${e.status ?? ''} ${e.file ?? ''}`)
  })
  note(`route A loaded in ${probe.loadMs} ms; forwardError=${probe.forwardError}`)
  await model.dispose?.()
  return probe
}

async function routeBLoad(): Promise<{ loadMs: number; vocabSize: number; repo: string; revision: string; dtype: string }> {
  routeB = await loadRouteB((event) => {
    if (event.status === 'ready') note(`route B ready`)
  })
  note(`route B loaded in ${routeB.loadMs} ms`)
  return { loadMs: routeB.loadMs, vocabSize: routeB.vocabSize, repo: ROUTE_B.repo, revision: ROUTE_B.revision, dtype: ROUTE_B.dtype }
}

async function routeBScore(request: ScoreRequest): Promise<ScoreResponse> {
  if (!routeB) throw new Error('route B model is not loaded; call routeBLoad first')
  const { promptIds, refTokens, recorded } = request
  if (refTokens.length !== recorded.length) throw new Error('refTokens and recorded must have the same length')
  const inputIds = [...promptIds, ...refTokens]
  const started = performance.now()
  const { logits, vocab, firstRow } = await forwardTeacherForced(routeB.model, inputIds, promptIds.length)
  const forwardMs = Math.round(performance.now() - started)
  const readStarted = performance.now()
  const perPosition: ScoreResponse['perPosition'] = []
  let agree = 0
  let kldSum = 0
  let kldMax = 0
  let refSum = 0
  for (let j = 0; j < refTokens.length; j++) {
    const offset = (firstRow + j) * vocab
    const lse = logSumExp(logits, offset, vocab)
    const top1 = argmax(logits, offset, vocab)
    const browser = { top1, logprobs: logprobsAt(logits, recorded[j]!.ids, lse, offset, vocab) }
    const comparison = comparePosition(recorded[j]!, browser)
    const refLogprob = logprobsAt(logits, [refTokens[j]!], lse, offset, vocab)[0]!
    if (comparison.top1Agree) agree++
    kldSum += comparison.kld
    if (comparison.kld > kldMax) kldMax = comparison.kld
    refSum += refLogprob
    perPosition.push({ pos: j, top1, top1Agree: comparison.top1Agree, kld: comparison.kld, refLogprob })
  }
  const readMs = Math.round(performance.now() - readStarted)
  note(`route B scored ${refTokens.length} positions: agree ${agree}/${refTokens.length}, kldMean ${(kldSum / refTokens.length).toExponential(3)}`)
  return {
    promptLength: promptIds.length,
    sequenceLength: inputIds.length,
    positions: refTokens.length,
    top1Agree: agree,
    kldMean: kldSum / refTokens.length,
    kldMax,
    refLogprobMean: refSum / refTokens.length,
    forwardMs,
    readMs,
    perPosition,
  }
}

async function dispose(): Promise<void> {
  await routeB?.model.dispose?.()
  routeB = null
}

declare global {
  interface Window {
    __spike: {
      adapter: typeof adapter
      routeAStatic: typeof routeAStatic
      routeALoad: typeof routeALoad
      routeBLoad: typeof routeBLoad
      routeBScore: typeof routeBScore
      dispose: typeof dispose
      log: string[]
      config: typeof spikeConfig
    }
  }
}

const spikeConfig = { runtimeUrl: RUNTIME_URL, spaceSha: SPACE_SHA, routeA: ROUTE_A, routeB: ROUTE_B }

window.__spike = { adapter, routeAStatic, routeALoad, routeBLoad, routeBScore, dispose, log, config: spikeConfig }

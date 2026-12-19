/**
 * Playwright driver for the WebGPU spike: opens the dev-only spike page in real Chrome, probes the
 * WebGPU adapter, tries route A (the pinned HF Space GGUF runtime) and route B (transformers.js +
 * ONNX q4f16), scores two refpack prompts teacher-forced against the recorded CUDA Q4_K_M output,
 * and writes docs/results/quant-check/webgpu-spike.json.
 *
 * Usage: node scripts/webgpu-spike.mjs [--url http://localhost:5174/spike/] [--out <file>]
 *        [--prompts p0,p3] [--headless]
 */
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const here = dirname(fileURLToPath(import.meta.url))
const root = resolve(here, '..', '..')
const args = process.argv.slice(2)
const option = (name, fallback) => {
  const at = args.indexOf(`--${name}`)
  return at >= 0 && args[at + 1] ? args[at + 1] : fallback
}
const url = option('url', 'http://localhost:5174/spike/')
const outPath = resolve(root, option('out', 'docs/results/quant-check/webgpu-spike.json'))
const labels = option('prompts', 'p0,p3').split(',').filter(Boolean)
const headless = args.includes('--headless')
const REFPACK_GEN = 'runs/quant-check/lfm3-cuda/refpack/gen.jsonl'
const CUDA_FORCE = 'runs/quant-check/lfm3-cuda/work/score-Q4_K_M/force.jsonl'

function readJsonl(path) {
  return readFileSync(resolve(root, path), 'utf8')
    .split(/\r?\n/)
    .filter((line) => line.trim() !== '')
    .map((line) => JSON.parse(line))
}

function loadPrompt(label) {
  const gen = readJsonl(REFPACK_GEN)
  const header = gen.find((line) => line.type === 'header')
  const prompt = gen.find((line) => line.type === 'prompt' && line.id === label)
  if (!header || !prompt) throw new Error(`refpack ${REFPACK_GEN} has no prompt ${label}`)
  const refTokens = gen.filter((line) => line.type === 'pos' && line.prompt === prompt.index).sort((a, b) => a.pos - b.pos).map((line) => line.token)
  if (refTokens.length !== prompt.n_positions) throw new Error(`prompt ${label}: ${refTokens.length} reference tokens, expected ${prompt.n_positions}`)

  const force = readJsonl(CUDA_FORCE)
  const forceHeader = force.find((line) => line.type === 'header')
  const forcePrompt = force.find((line) => line.type === 'prompt' && line.prompt_ids.join(',') === prompt.prompt_ids.join(','))
  if (!forcePrompt) throw new Error(`CUDA force output has no prompt with ids ${prompt.prompt_ids.join(',')}`)
  const recorded = force
    .filter((line) => line.type === 'pos' && line.prompt === forcePrompt.index)
    .sort((a, b) => a.pos - b.pos)
    .map((line) => ({ ids: line.topk_ids, logprobs: line.topk_logprobs }))
  if (recorded.length !== refTokens.length) throw new Error(`prompt ${label}: CUDA has ${recorded.length} positions, reference ${refTokens.length}`)
  return {
    label,
    promptIds: prompt.prompt_ids,
    refTokens,
    recorded,
    cudaHeader: {
      model: forceHeader.model,
      backend: forceHeader.backend,
      n_gpu_layers: forceHeader.n_gpu_layers,
      device: forceHeader.device,
      threads: forceHeader.threads,
      k: forceHeader.k,
      tool: forceHeader.tool,
    },
  }
}

async function main() {
  const prompts = labels.map(loadPrompt)
  console.log(`prompts: ${prompts.map((p) => `${p.label} (${p.promptIds.length} prompt + ${p.refTokens.length} ref tokens)`).join(', ')}`)

  const browser = await chromium.launch({ channel: 'chrome', headless })
  const context = await browser.newContext()
  const page = await context.newPage()
  const consoleLines = []
  page.on('console', (message) => consoleLines.push(`${message.type()}: ${message.text()}`))
  page.on('pageerror', (error) => consoleLines.push(`pageerror: ${error.message}`))

  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 120000 })
  await page.waitForFunction(() => Boolean(window.__spike), null, { timeout: 120000 })

  const browserInfo = await browser.version()
  const adapter = await page.evaluate(() => window.__spike.adapter())
  console.log(`adapter: ${adapter.vendor} | ${adapter.architecture} | ${adapter.description}`)

  const pathsTried = []
  const staticProbe = await page.evaluate(() => window.__spike.routeAStatic())
  pathsTried.push({
    path: 'routeA.import',
    ok: true,
    detail: `exports: ${staticProbe.exports.join(', ')}; Lfm3ForCausalLM.prototype: ${listMembers(staticProbe.prototypeMembers)}; statics: ${staticProbe.staticMembers.join(', ')}; hasForward=${staticProbe.hasForward} hasRuntime=${staticProbe.hasRuntime}`,
  })

  let routeALoad = null
  try {
    routeALoad = await page.evaluate(() => window.__spike.routeALoad())
    pathsTried.push({
      path: 'routeA.load+forward',
      ok: false,
      detail: `loaded in ${routeALoad.loadMs} ms; instance members: ${routeALoad.instanceMembers.join(', ')}; forward: ${routeALoad.forwardError ?? 'returned without error'}; runtime: ${routeALoad.runtimeError ?? 'present'}; create_session: ${routeALoad.sessionError ?? `members: ${routeALoad.sessionMembers.join(', ')}`}`,
    })
  } catch (error) {
    pathsTried.push({ path: 'routeA.load+forward', ok: false, detail: `load failed: ${String(error.message ?? error).split('\n')[0]}` })
  }

  const routeAFailed = !routeALoad || routeALoad.forwardError !== null || routeALoad.runtimeError !== null
  let routeB = null
  let routeBScores = []
  if (routeAFailed) {
    routeB = await page.evaluate(() => window.__spike.routeBLoad())
    pathsTried.push({ path: 'routeB.load', ok: true, detail: `${routeB.repo}@${routeB.revision} ${routeB.dtype} on webgpu, loaded in ${routeB.loadMs} ms, vocab ${routeB.vocabSize}` })
    for (const prompt of prompts) {
      const score = await page.evaluate(
        (request) => window.__spike.routeBScore(request),
        { promptIds: prompt.promptIds, refTokens: prompt.refTokens, recorded: prompt.recorded },
      )
      routeBScores.push({ label: prompt.label, ...score })
      console.log(`${prompt.label}: agree ${score.top1Agree}/${score.positions}, kldMean ${score.kldMean.toExponential(3)}, forward ${score.forwardMs} ms`)
    }
    pathsTried.push({ path: 'routeB.score', ok: true, detail: `teacher-forced forward over prompt+continuation (use_cache=false), logits read from the ONNX output` })
    await page.evaluate(() => window.__spike.dispose())
  }

  const route = routeBScores.length > 0 ? 'B' : 'A'
  const positions = routeBScores.reduce((a, s) => a + s.positions, 0)
  const agree = routeBScores.reduce((a, s) => a + s.top1Agree, 0)
  const kldWeighted = positions > 0 ? routeBScores.reduce((a, s) => a + s.kldMean * s.positions, 0) / positions : null
  const pageLog = await page.evaluate(() => window.__spike.log)
  const config = await page.evaluate(() => window.__spike.config)

  const result = {
    format: 'quantcheck-webgpu-spike/1',
    createdUtc: new Date().toISOString().replace(/\.\d+Z$/, 'Z'),
    route,
    runtimeUrl: config.runtimeUrl,
    spaceSha: config.spaceSha,
    adapter,
    models: {
      routeA: { repo: config.routeA.repo, file: config.routeA.file, sha256: config.routeA.sha256, bytes: config.routeA.bytes },
      routeB: {
        package: config.routeB.package,
        version: config.routeB.version,
        repo: config.routeB.repo,
        revision: config.routeB.revision,
        dtype: config.routeB.dtype,
        device: config.routeB.device,
        file: config.routeB.file,
        bytes: config.routeB.bytes,
      },
    },
    pathsTried,
    loadTimeMs: { routeA: routeALoad?.loadMs ?? null, routeB: routeB?.loadMs ?? null },
    comparison: {
      against: 'CUDA Q4_K_M force output (same token ids, same continuation)',
      cudaReference: prompts[0].cudaHeader,
      cudaFile: CUDA_FORCE,
      referenceFile: REFPACK_GEN,
      kldMethod: 'coarsened KLD over the recorded top-k ids plus one tail bucket (lower bound of the full-vocab KLD)',
      prompts: routeBScores.map((s) => ({
        label: s.label,
        promptTokens: s.promptLength,
        positions: s.positions,
        top1Agree: s.top1Agree,
        kldMean: s.kldMean,
        kldMax: s.kldMax,
        refLogprobMean: s.refLogprobMean,
        forwardMs: s.forwardMs,
        readMs: s.readMs,
        perPosition: s.perPosition.map((p) => ({ pos: p.pos, top1: p.top1, top1Agree: p.top1Agree, kld: Number(p.kld.toPrecision(6)), refLogprob: Number(p.refLogprob.toPrecision(6)) })),
      })),
      totals: { positions, top1Agree: agree, kldMean: kldWeighted },
    },
    browser: { version: browserInfo, userAgent: await page.evaluate(() => navigator.userAgent) },
    pageLog,
    consoleTail: consoleLines.slice(-20),
    notes: [
      'Route A (pinned Space bundle) exposes only greedy chat sessions; its forward() is stripped from the bundle, so no logits are reachable through the public API.',
      'Route B scores the ONNX q4f16 artifact, not our Q4_K_M GGUF: same model, different quant format.',
    ],
  }

  mkdirSync(dirname(outPath), { recursive: true })
  writeFileSync(outPath, `${JSON.stringify(result, null, 1)}\n`)
  console.log(`wrote ${outPath}`)
  await browser.close()
}

const listMembers = (members) => (Array.isArray(members) && members.length > 0 ? members.join(', ') : 'none')

main().catch((error) => {
  console.error(error)
  process.exitCode = 1
})

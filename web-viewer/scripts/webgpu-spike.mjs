/**
 * Playwright driver for the WebGPU spike: opens the dev-only spike page in real Chrome, probes the
 * WebGPU adapter, tries route A (the pinned HF Space GGUF runtime: logits paths + teacher-forced
 * top-1 via greedy generate) and route B (transformers.js + ONNX q4f16: full-vocab logits and KLD),
 * compares two refpack prompts with the recorded CUDA Q4_K_M force output and the BF16 reference,
 * and writes docs/results/quant-check/webgpu-spike.json.
 *
 * Serve the built page first: `npm run build && npm run preview -- --port 5174 --strictPort`.
 * Usage: node scripts/webgpu-spike.mjs [--url http://localhost:5174/spike/index.html]
 *        [--out <file>] [--prompts p0,p3] [--headless] [--profile <dir>]
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const here = dirname(fileURLToPath(import.meta.url))
const root = resolve(here, '..', '..')
const args = process.argv.slice(2)
const option = (name, fallback) => {
  const at = args.indexOf(`--${name}`)
  return at >= 0 && args[at + 1] ? args[at + 1] : fallback
}
const url = option('url', 'http://localhost:5174/spike/index.html')
const outPath = resolve(root, option('out', 'docs/results/quant-check/webgpu-spike.json'))
const labels = option('prompts', 'p0,p3').split(',').filter(Boolean)
const headless = args.includes('--headless')
const profileDir = option('profile', join(process.env.EMPRYO_TMP || tmpdir(), 'qc-webgpu-spike-profile'))
const REFPACK_GEN = 'runs/quant-check/lfm3-cuda/refpack/gen.jsonl'
const CUDA_FORCE = 'runs/quant-check/lfm3-cuda/work/score-Q4_K_M-cuda/force.jsonl'
const MARGIN_THRESHOLD = Math.LN2

function readJsonl(path) {
  return readFileSync(resolve(root, path), 'utf8')
    .split(/\r?\n/)
    .filter((line) => line.trim() !== '')
    .map((line) => JSON.parse(line))
}

const headerOf = (lines) => {
  const header = lines.find((line) => line.type === 'header')
  if (!header) throw new Error('missing header line')
  return {
    tool: header.tool,
    mode: header.mode,
    model: header.model,
    backend: header.backend,
    n_gpu_layers: header.n_gpu_layers,
    device: header.device,
    threads: header.threads,
    k: header.k,
    chat: header.chat,
    n_vocab: header.n_vocab,
  }
}

function loadPrompt(label, gen, force) {
  const prompt = gen.find((line) => line.type === 'prompt' && line.id === label)
  if (!prompt) throw new Error(`refpack ${REFPACK_GEN} has no prompt ${label}`)
  const refPos = gen
    .filter((line) => line.type === 'pos' && line.prompt === prompt.index)
    .sort((a, b) => a.pos - b.pos)
  const refTokens = refPos.map((line) => line.token)
  if (refTokens.length !== prompt.n_positions) {
    throw new Error(`prompt ${label}: ${refTokens.length} reference tokens, expected ${prompt.n_positions}`)
  }

  const forcePrompt = force.find((line) => line.type === 'prompt' && line.prompt_ids.join(',') === prompt.prompt_ids.join(','))
  if (!forcePrompt) throw new Error(`CUDA force output has no prompt with ids ${prompt.prompt_ids.join(',')}`)
  const cudaPos = force
    .filter((line) => line.type === 'pos' && line.prompt === forcePrompt.index)
    .sort((a, b) => a.pos - b.pos)
  if (cudaPos.length !== refTokens.length) {
    throw new Error(`prompt ${label}: CUDA has ${cudaPos.length} positions, reference ${refTokens.length}`)
  }

  return {
    label,
    promptIds: prompt.prompt_ids,
    refTokens,
    refTop1: refPos.map((line) => line.topk_ids[0]),
    refMargins: refPos.map((line) => line.margin),
    recorded: {
      cudaQ4KM: cudaPos.map((line) => ({ ids: line.topk_ids, logprobs: line.topk_logprobs })),
      bf16Ref: refPos.map((line) => ({ ids: line.topk_ids, logprobs: line.topk_logprobs })),
    },
    cudaTop1: cudaPos.map((line) => line.topk_ids[0]),
  }
}

async function main() {
  const gen = readJsonl(REFPACK_GEN)
  const force = readJsonl(CUDA_FORCE)
  const refHeader = headerOf(gen)
  const cudaHeader = headerOf(force)
  if (refHeader.k !== 32 || cudaHeader.k !== 32) throw new Error('expected k=32 in both the reference pack and the CUDA force output')
  if (cudaHeader.backend !== 'CUDA' || cudaHeader.n_gpu_layers !== 99) {
    throw new Error(`CUDA force output header is ${cudaHeader.backend}/${cudaHeader.n_gpu_layers}, expected CUDA/99`)
  }
  const prompts = labels.map((label) => loadPrompt(label, gen, force))
  console.log(`prompts: ${prompts.map((p) => `${p.label} (${p.promptIds.length} prompt + ${p.refTokens.length} ref tokens)`).join(', ')}`)

  const context = await chromium.launchPersistentContext(profileDir, { channel: 'chrome', headless })
  try {
    return await run(context, prompts, outPath, url, { refHeader, cudaHeader })
  } catch (error) {
    console.error(`spike failed: ${error.message ?? error}`)
    throw error
  } finally {
    await context.close()
  }
}

async function run(context, prompts, outPath, url, headers) {
  const page = await context.newPage()
  const consoleLines = []
  page.on('console', (message) => consoleLines.push(`${message.type()}: ${message.text()}`))
  page.on('pageerror', (error) => consoleLines.push(`pageerror: ${error.message}`))

  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 120000 })
  await page.waitForFunction(() => Boolean(window.__spike), null, { timeout: 120000 })

  const userAgent = await page.evaluate(() => navigator.userAgent)
  const browserVersion = userAgent.match(/Chrome\/([\d.]+)/)?.[1] ?? null
  const adapter = await page.evaluate(() => window.__spike.adapter())
  console.log(`adapter: ${adapter.vendor} | ${adapter.architecture} | ${adapter.description}`)
  if (/swiftshader|software|llvmpipe|microsoft basic/i.test(`${adapter.vendor} ${adapter.description}`)) {
    throw new Error(`WebGPU adapter looks like a software fallback: ${adapter.description || adapter.vendor}`)
  }

  const pathsTried = []
  const staticProbe = await page.evaluate(() => window.__spike.routeAStatic())
  pathsTried.push({
    path: 'routeA.import',
    ok: true,
    detail: `importMode=${staticProbe.importMode} (HF serves the bundle as ${staticProbe.contentType || 'unknown content type'}), ${staticProbe.bytes} bytes, sha256 ${staticProbe.sha256 || 'not measured'}; exports: ${staticProbe.exports.join(', ')}; Lfm3ForCausalLM.prototype: ${listMembers(staticProbe.prototypeMembers)}; statics: ${staticProbe.staticMembers.join(', ')}; hasForward=${staticProbe.hasForward} hasRuntime=${staticProbe.hasRuntime}`,
  })

  let routeALoad = null
  try {
    routeALoad = await page.evaluate(() => window.__spike.routeALoad())
    pathsTried.push({
      path: 'routeA.load',
      ok: true,
      detail: `loaded in ${routeALoad.loadMs} ms; instance members: ${routeALoad.instanceMembers.join(', ')}; runtime ${routeALoad.runtimeType}; contextLength ${routeALoad.contextLength}`,
    })
  } catch (error) {
    pathsTried.push({ path: 'routeA.load', ok: false, detail: `load failed: ${firstLine(error)}` })
  }

  if (routeALoad) {
    try {
      const attempts = await page.evaluate(
        (request) => window.__spike.routeAForward(request),
        { promptIds: prompts[0].promptIds, refTokens: prompts[0].refTokens },
      )
      for (const attempt of attempts) {
        pathsTried.push({ path: `routeA.${attempt.path}`, ok: attempt.ok, detail: attempt.detail })
      }
    } catch (error) {
      pathsTried.push({ path: 'routeA.forward', ok: false, detail: `probe failed: ${firstLine(error)}` })
    }
  }

  const routeA = { ok: false, error: null, marginThreshold: MARGIN_THRESHOLD, prompts: [], totals: null }
  if (routeALoad) {
    try {
      for (const prompt of prompts) {
        const score = await page.evaluate(
          (request) => window.__spike.routeATop1(request),
          {
            promptIds: prompt.promptIds,
            refTokens: prompt.refTokens,
            refTop1: prompt.refTop1,
            refMargins: prompt.refMargins,
            cudaTop1: prompt.cudaTop1,
            marginThreshold: MARGIN_THRESHOLD,
          },
        )
        routeA.prompts.push({ label: prompt.label, promptTokens: prompt.promptIds.length, ...score })
        console.log(
          `${prompt.label} route A top-1: agree ${score.top1Agree}/${score.positions}, cuda agree ${score.cudaAgree}/${score.positions}, flips ${score.flips.agree}/${score.flips.near_tie}/${score.flips.confident}, ${score.msPerPosition.toFixed(1)} ms/pos`,
        )
      }
      pathsTried.push({
        path: 'routeA.top1',
        ok: true,
        detail: 'one greedy generate(max_new_tokens=1) per reference position over prompt + ref[:t]; picked token read with runtime.readTensor',
      })
      const positions = sum(routeA.prompts, (p) => p.positions)
      routeA.totals = {
        positions,
        top1Agree: sum(routeA.prompts, (p) => p.top1Agree),
        cudaAgree: sum(routeA.prompts, (p) => p.cudaAgree),
        flips: {
          agree: sum(routeA.prompts, (p) => p.flips.agree),
          near_tie: sum(routeA.prompts, (p) => p.flips.near_tie),
          confident: sum(routeA.prompts, (p) => p.flips.confident),
        },
        totalMs: sum(routeA.prompts, (p) => p.totalMs),
        msPerPosition: sum(routeA.prompts, (p) => p.totalMs) / positions,
      }
      routeA.ok = true
    } catch (error) {
      routeA.error = firstLine(error)
      pathsTried.push({ path: 'routeA.top1', ok: false, detail: `failed: ${firstLine(error)}` })
    }
  }

  const routeB = { ok: false, error: null, loadMs: null, prompts: [], totals: null }
  let routeBLoad = null
  try {
    routeBLoad = await page.evaluate(() => window.__spike.routeBLoad())
    routeB.loadMs = routeBLoad.loadMs
    pathsTried.push({
      path: 'routeB.load',
      ok: true,
      detail: `${routeBLoad.repo}@${routeBLoad.revision} ${routeBLoad.dtype} on webgpu, loaded in ${routeBLoad.loadMs} ms, vocab ${routeBLoad.vocabSize}`,
    })
  } catch (error) {
    routeB.error = firstLine(error)
    pathsTried.push({ path: 'routeB.load', ok: false, detail: `load failed: ${firstLine(error)}` })
  }

  if (routeBLoad) {
    try {
      for (const prompt of prompts) {
        const score = await page.evaluate(
          (request) => window.__spike.routeBScore(request),
          { promptIds: prompt.promptIds, refTokens: prompt.refTokens, recorded: prompt.recorded },
        )
        routeB.prompts.push({ label: prompt.label, promptTokens: prompt.promptIds.length, ...score })
        for (const comparison of score.comparisons) {
          console.log(
            `${prompt.label} route B vs ${comparison.name}: agree ${comparison.top1Agree}/${score.positions}, kldMean ${comparison.kldMean.toExponential(3)}, forward ${score.forwardMs} ms`,
          )
        }
      }
      pathsTried.push({
        path: 'routeB.score',
        ok: true,
        detail: 'one teacher-forced forward over prompt+continuation (input_ids + attention_mask, use_cache=false), full-vocab logits read from the ONNX output',
      })
      const positions = sum(routeB.prompts, (p) => p.positions)
      const byName = {}
      for (const name of Object.keys(prompts[0].recorded)) {
        const rows = routeB.prompts.map((p) => p.comparisons.find((c) => c.name === name))
        byName[name] = {
          top1Agree: sum(rows, (c) => c.top1Agree),
          kldMean: rows.reduce((a, c) => a + c.kldMean * c.positions, 0) / positions,
          kldMax: Math.max(...rows.map((c) => c.kldMax)),
        }
      }
      routeB.totals = { positions, byName }
      routeB.ok = true
    } catch (error) {
      routeB.error = firstLine(error)
      pathsTried.push({ path: 'routeB.score', ok: false, detail: `failed: ${firstLine(error)}` })
    }
  }

  const pageLog = await page.evaluate(() => window.__spike.log)
  const config = await page.evaluate(() => window.__spike.config)
  await page.evaluate(() => window.__spike.dispose())

  const route = routeA.ok ? 'A' : 'B'
  if (!routeA.ok && !routeB.ok) throw new Error('both route A (top-1) and route B (logits) failed; see pathsTried')

  const result = {
    format: 'quantcheck-webgpu-spike/1',
    createdUtc: new Date().toISOString().replace(/\.\d+Z$/, 'Z'),
    route,
    kldRoute: routeB.ok ? 'B' : null,
    runtimeUrl: config.runtimeUrl,
    spaceSha: config.spaceSha,
    runtimeSource: {
      importMode: staticProbe.importMode,
      contentType: staticProbe.contentType,
      bytes: staticProbe.bytes,
      sha256: staticProbe.sha256,
    },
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
    loadTimeMs: { routeA: routeALoad?.loadMs ?? null, routeB: routeB.loadMs },
    comparison: {
      marginThreshold: MARGIN_THRESHOLD,
      flipRule: 'agree when the picked token equals the reference top-1; otherwise near_tie when the reference margin < threshold, else confident',
      cudaAgainst: 'CUDA Q4_K_M force output (same token ids, same continuation)',
      cudaHeader: headers.cudaHeader,
      cudaFile: CUDA_FORCE,
      referenceHeader: headers.refHeader,
      referenceFile: REFPACK_GEN,
      kldMethod: 'coarsened KLD over the recorded top-32 ids plus one tail bucket (lower bound of the full-vocab KLD)',
      routeBNote: 'route B weights are ONNX q4f16, a different quantization than the Q4_K_M GGUF route A runs',
    },
    routeA,
    routeB,
    browser: { version: browserVersion, userAgent },
    pageLog,
    consoleTail: consoleLines.slice(-20),
    notes: buildNotes(routeA, routeB, staticProbe),
  }

  mkdirSync(dirname(outPath), { recursive: true })
  writeFileSync(outPath, `${JSON.stringify(result, null, 1)}\n`)
  console.log(`wrote ${outPath}`)
}

function buildNotes(routeA, routeB, staticProbe) {
  const notes = []
  const forward = []
  notes.push(
    `Route A (pinned Space bundle, sha256 ${staticProbe.sha256 || 'not measured'}) runs the exact Q4_K_M GGUF bytes; its Lfm3ForCausalLM.forward throws (no logits path: the lm_head is fused with greedy picking), so route A contributes the teacher-forced top-1 path and the flip classes from the reference margins.`,
  )
  if (routeA.ok) {
    notes.push(
      `Route A top-1 over ${routeA.totals.positions} positions: ${routeA.totals.top1Agree}/${routeA.totals.positions} match the BF16 reference top-1, ${routeA.totals.cudaAgree}/${routeA.totals.positions} match the recorded CUDA Q4_K_M top-1; flips agree ${routeA.totals.flips.agree} / near-tie ${routeA.totals.flips.near_tie} / confident ${routeA.totals.flips.confident}; ${routeA.totals.msPerPosition.toFixed(1)} ms per position.`,
    )
  } else {
    notes.push(`Route A top-1 failed: ${routeA.error}`)
  }
  if (routeB.ok) {
    const cuda = routeB.totals.byName.cudaQ4KM
    const ref = routeB.totals.byName.bf16Ref
    notes.push(
      `Route B (ONNX q4f16 on WebGPU, a different quantization than our GGUF) vs CUDA Q4_K_M: top-1 ${cuda.top1Agree}/${routeB.totals.positions}, mean KLD ${cuda.kldMean.toPrecision(4)}; vs the BF16 reference: top-1 ${ref.top1Agree}/${routeB.totals.positions}, mean KLD ${ref.kldMean.toPrecision(4)} (recorded CUDA Q4_K_M vs BF16 KLD is 0.0351).`,
    )
  } else {
    notes.push(`Route B logits failed: ${routeB.error}`)
  }
  notes.push('Nothing from the runtime bundle, the GGUF or the ONNX files is vendored; the page fetches them from the pinned URLs at run time.')
  return notes
}

const firstLine = (error) => String(error?.message ?? error).split('\n')[0]
const sum = (items, pick) => items.reduce((a, item) => a + pick(item), 0)
const listMembers = (members) => (Array.isArray(members) && members.length > 0 ? members.join(', ') : 'none')

main().catch((error) => {
  console.error(error)
  process.exitCode = 1
})

/**
 * Route A: the GGUF WebGPU runtime from the pinned Hugging Face Space, imported at run time from
 * its pinned URL (never vendored). This module inspects what the bundle exposes so the spike can
 * prove — in a real browser — whether a logits path exists.
 */
import { ROUTE_A, RUNTIME_SHA256, RUNTIME_URL, SPACE_SHA } from './config'

export interface RuntimeModule {
  default?: unknown
  Lfm3ForCausalLM?: RouteAModelClass
  BusyError?: unknown
  ContextOverflowError?: unknown
  DeviceLostError?: unknown
  [key: string]: unknown
}

export interface RouteAModelClass {
  checkAvailability(repo: string, options?: Record<string, unknown>): Promise<{ ok: boolean; reason?: string }>
  from_pretrained(repo: string, options?: Record<string, unknown>): Promise<RouteAModel>
  prototype: object
}

export interface RouteATensor {
  shape?: number[]
  dtype?: string
  byteLength?: number
  destroy?(): void
}

export interface RouteARuntime {
  tensorFromTypedArray?(dtype: string, shape: number[], data: Uint32Array): RouteATensor
  readTensor?(tensor: RouteATensor): Promise<ArrayLike<number>>
}

export interface RouteAModel {
  create_session?(options?: Record<string, unknown>): unknown
  deviceInfo?(): unknown
  memoryStats?(): unknown
  renderedShaders?(): unknown
  contextLength?: number
  forward?(input: Record<string, unknown>): Promise<Record<string, unknown>>
  generate?(input: { input_ids: Uint32Array | number[]; max_new_tokens: number }): Promise<RouteATensor>
  streamTokenIds?(input: { input_ids: Uint32Array | number[]; max_new_tokens: number }): AsyncGenerator<number>
  canSample?(): boolean
  runtime?: unknown
  dispose?(): Promise<void>
  [key: string]: unknown
}

export interface RouteAStaticProbe {
  runtimeUrl: string
  spaceSha: string
  importMode: 'module-url' | 'blob'
  contentType: string
  bytes: number
  sha256: string
  exports: string[]
  prototypeMembers: string[]
  staticMembers: string[]
  hasForward: boolean
  hasRuntime: boolean
}

export interface RouteALoadProbe extends RouteAStaticProbe {
  loadMs: number
  deviceInfo: unknown
  instanceMembers: string[]
  runtimeType: string
  contextLength: number | null
}

export interface RouteAForwardAttempt {
  path: 'forward-batched' | 'forward-incremental' | 'parent-forward'
  ok: boolean
  detail: string
}

const PROTOTYPE_MEMBERS = (value: object | undefined): string[] => {
  if (!value) return []
  const proto = Object.getPrototypeOf(value) as object | null
  const names = new Set<string>()
  for (let p = proto; p && p !== Object.prototype; p = Object.getPrototypeOf(p) as object | null) {
    for (const name of Object.getOwnPropertyNames(p)) {
      if (name !== 'constructor' && !name.startsWith('#')) names.add(name)
    }
  }
  return [...names].sort()
}

/** Hex sha256 of a UTF-8 string, for provenance of the fetched bundle. */
async function sha256Hex(text: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('')
}

/**
 * Import the pinned bundle and list its surface. The Hugging Face resolve endpoint serves the file as
 * text/plain, which browsers refuse for a module script, so the source is fetched from the pinned URL
 * and imported from a blob: URL (nothing is vendored; the sha256 is recorded and checked).
 */
export async function importRouteA(): Promise<{ module: RuntimeModule; probe: RouteAStaticProbe }> {
  let importMode: RouteAStaticProbe['importMode'] = 'module-url'
  let module: RuntimeModule
  let contentType = ''
  let bytes = 0
  let sha256 = ''
  let source: string | null = null
  try {
    module = (await import(/* @vite-ignore */ RUNTIME_URL)) as RuntimeModule
  } catch (directError) {
    const response = await fetch(RUNTIME_URL)
    if (!response.ok) throw new Error(`route A runtime fetch failed: ${response.status} ${response.statusText} (${RUNTIME_URL})`)
    contentType = response.headers.get('content-type') ?? ''
    source = await response.text()
    bytes = new TextEncoder().encode(source).length
    sha256 = await sha256Hex(source)
    if (RUNTIME_SHA256 && sha256 !== RUNTIME_SHA256) {
      throw new Error(`route A runtime sha256 ${sha256} does not match the pinned ${RUNTIME_SHA256}`)
    }
    const blobUrl = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }))
    try {
      module = (await import(/* @vite-ignore */ blobUrl)) as RuntimeModule
    } catch (blobError) {
      throw new Error(
        `route A runtime could not be imported (module URL: ${(directError as Error).message}; blob: ${(blobError as Error).message})`,
      )
    } finally {
      URL.revokeObjectURL(blobUrl)
    }
    importMode = 'blob'
  }
  const Model = module.Lfm3ForCausalLM
  if (!Model) throw new Error(`route A bundle ${RUNTIME_URL} has no named export Lfm3ForCausalLM`)
  const probe: RouteAStaticProbe = {
    runtimeUrl: RUNTIME_URL,
    spaceSha: SPACE_SHA,
    importMode,
    contentType,
    bytes,
    sha256,
    exports: Object.keys(module).sort(),
    prototypeMembers: PROTOTYPE_MEMBERS(Model.prototype),
    staticMembers: Object.getOwnPropertyNames(Model).filter((n) => !['length', 'name', 'prototype'].includes(n)).sort(),
    hasForward: 'forward' in Model.prototype,
    hasRuntime: PROTOTYPE_MEMBERS(Model.prototype).includes('runtime'),
  }
  return { module, probe }
}

/** Load LFM3-1.7B-Q4_K_M.gguf through route A and list what the loaded model exposes. */
export async function loadRouteA(onProgress?: (event: unknown) => void): Promise<{ model: RouteAModel; probe: RouteALoadProbe }> {
  const { module, probe } = await importRouteA()
  const Model = module.Lfm3ForCausalLM!
  const started = performance.now()
  const support = await Model.checkAvailability(ROUTE_A.repo, {})
  if (!support.ok) throw new Error(`route A checkAvailability refused the device: ${support.reason ?? 'no reason given'}`)
  const model = await Model.from_pretrained(ROUTE_A.repo, {
    maxLength: 4096,
    ...(onProgress ? { onProgress } : {}),
  })
  const loadMs = Math.round(performance.now() - started)
  const loadProbe: RouteALoadProbe = {
    ...probe,
    loadMs,
    deviceInfo: typeof model.deviceInfo === 'function' ? model.deviceInfo() : null,
    instanceMembers: PROTOTYPE_MEMBERS(model),
    runtimeType: typeof model.runtime,
    contextLength: typeof model.contextLength === 'number' ? model.contextLength : null,
  }
  return { model, probe: loadProbe }
}

const errorText = (error: unknown): string => (error instanceof Error ? error.message : String(error))

/**
 * Try every logits path route A could offer over prompt + continuation. The pinned bundle is
 * minified; its Lfm3ForCausalLM.forward override and the base-class forward it replaces both throw
 * (the lm_head is fused with greedy picking), so each error is recorded as evidence.
 */
export async function probeRouteAForward(
  model: RouteAModel,
  promptIds: readonly number[],
  refTokens: readonly number[],
): Promise<RouteAForwardAttempt[]> {
  const attempts: RouteAForwardAttempt[] = []
  const runtime = model.runtime as RouteARuntime | undefined
  const record = async (path: RouteAForwardAttempt['path'], run: () => Promise<unknown>): Promise<void> => {
    try {
      const result = (await run()) as { logits?: RouteATensor } | undefined
      const logits = result?.logits
      if (!logits) {
        attempts.push({ path, ok: false, detail: 'returned without a logits tensor' })
      } else if (!runtime?.readTensor) {
        attempts.push({ path, ok: false, detail: 'returned logits but model.runtime.readTensor is unavailable' })
      } else {
        const data = await runtime.readTensor(logits)
        logits.destroy?.()
        attempts.push({ path, ok: true, detail: `logits shape [${logits.shape?.join(', ') ?? '?'}], ${data.length} values` })
      }
    } catch (error) {
      attempts.push({ path, ok: false, detail: errorText(error) })
    }
  }
  const makeTensor = (values: readonly number[]): RouteATensor => {
    if (!runtime?.tensorFromTypedArray) throw new Error('model.runtime.tensorFromTypedArray is unavailable')
    return runtime.tensorFromTypedArray('uint32', [1, values.length], Uint32Array.from(values))
  }
  const input = [...promptIds, ...refTokens]

  await record('forward-batched', async () => {
    if (typeof model.forward !== 'function') throw new Error(`model.forward is ${typeof model.forward}, not a function`)
    const tensor = makeTensor(input)
    try {
      return await model.forward({ input_ids: tensor, use_cache: false, logits_to_keep: refTokens.length })
    } finally {
      tensor.destroy?.()
    }
  })

  await record('forward-incremental', async () => {
    if (typeof model.forward !== 'function') throw new Error(`model.forward is ${typeof model.forward}, not a function`)
    const tensor = makeTensor(promptIds)
    try {
      const first = (await model.forward({ input_ids: tensor, past_key_values: null, use_cache: true, logits_to_keep: 1 })) as {
        past_key_values?: { dispose?(): void }
      }
      first.past_key_values?.dispose?.()
      return first
    } finally {
      tensor.destroy?.()
    }
  })

  await record('parent-forward', async () => {
    const parent = Object.getPrototypeOf(Object.getPrototypeOf(model)) as {
      forward?: (input: Record<string, unknown>) => Promise<unknown>
    } | null
    if (typeof parent?.forward !== 'function') throw new Error('the base class exposes no forward')
    const tensor = makeTensor(input)
    try {
      return await parent.forward.call(model, { input_ids: tensor, use_cache: false, logits_to_keep: refTokens.length })
    } finally {
      tensor.destroy?.()
    }
  })

  return attempts
}

/**
 * Route A top-1 path: the bundle decodes greedily with a fused lm_head, so run one greedy step over
 * `ids` (prompt + reference tokens before the position) and read the token it picked.
 */
export async function routeAGreedyPick(model: RouteAModel, ids: readonly number[]): Promise<number> {
  if (typeof model.generate !== 'function') throw new Error('route A model has no generate()')
  const runtime = model.runtime as RouteARuntime | undefined
  if (!runtime?.readTensor) throw new Error('route A model has no runtime.readTensor')
  const out = await model.generate({ input_ids: Uint32Array.from(ids), max_new_tokens: 1 })
  try {
    const data = await runtime.readTensor(out)
    const picked = data[ids.length]
    if (typeof picked !== 'number' || !Number.isInteger(picked)) {
      throw new Error(`route A generate returned no token at index ${ids.length} (got ${String(picked)})`)
    }
    return picked
  } finally {
    out.destroy?.()
  }
}

/**
 * Route A: the GGUF WebGPU runtime from the pinned Hugging Face Space, imported at run time from
 * its pinned URL (never vendored). This module inspects what the bundle exposes so the spike can
 * prove — in a real browser — whether a logits path exists.
 */
import { ROUTE_A, RUNTIME_URL, SPACE_SHA } from './config'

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

export interface RouteAModel {
  create_session?(options?: Record<string, unknown>): unknown
  deviceInfo?(): unknown
  memoryStats?(): unknown
  renderedShaders?(): unknown
  contextLength?: number
  forward?(input: unknown): Promise<unknown>
  runtime?: unknown
  dispose?(): Promise<void>
  [key: string]: unknown
}

export interface RouteAStaticProbe {
  runtimeUrl: string
  spaceSha: string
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
  forwardError: string | null
  runtimeError: string | null
  sessionMembers: string[]
  sessionError: string | null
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

/** Import the pinned bundle and list its surface. Nothing is loaded from the network but the module. */
export async function importRouteA(): Promise<{ module: RuntimeModule; probe: RouteAStaticProbe }> {
  const module = (await import(/* @vite-ignore */ RUNTIME_URL)) as RuntimeModule
  const Model = module.Lfm3ForCausalLM
  if (!Model) throw new Error(`route A bundle ${RUNTIME_URL} has no named export Lfm3ForCausalLM`)
  const probe: RouteAStaticProbe = {
    runtimeUrl: RUNTIME_URL,
    spaceSha: SPACE_SHA,
    exports: Object.keys(module).sort(),
    prototypeMembers: PROTOTYPE_MEMBERS(Model.prototype),
    staticMembers: Object.getOwnPropertyNames(Model).filter((n) => !['length', 'name', 'prototype'].includes(n)).sort(),
    hasForward: 'forward' in Model.prototype,
    hasRuntime: PROTOTYPE_MEMBERS(Model.prototype).includes('runtime'),
  }
  return { module, probe }
}

/** Load LFM3-1.7B-Q4_K_M.gguf through route A and try every logits path the bundle could offer. */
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

  let forwardError: string | null = null
  try {
    const forward = model.forward
    if (typeof forward !== 'function') throw new Error(`model.forward is ${typeof forward}, not a function`)
    await forward.call(model, { input_ids: [[1, 2, 3]], use_cache: false, logits_to_keep: 1 })
  } catch (error) {
    forwardError = error instanceof Error ? error.message : String(error)
  }

  let runtimeError: string | null = null
  try {
    if (model.runtime === undefined) throw new Error('model.runtime is undefined')
    throw new Error(`model.runtime is present (${typeof model.runtime})`)
  } catch (error) {
    runtimeError = error instanceof Error ? error.message : String(error)
  }

  let sessionError: string | null = null
  let sessionMembers: string[] = []
  try {
    if (typeof model.create_session !== 'function') throw new Error(`model.create_session is ${typeof model.create_session}`)
    const session = model.create_session({ max_checkpoints: 1 })
    sessionMembers = PROTOTYPE_MEMBERS(session as object)
    if (typeof (session as { dispose?: unknown }).dispose === 'function') await (session as { dispose(): Promise<void> }).dispose()
  } catch (error) {
    sessionError = error instanceof Error ? error.message : String(error)
  }

  const loadProbe: RouteALoadProbe = {
    ...probe,
    loadMs,
    deviceInfo: typeof model.deviceInfo === 'function' ? model.deviceInfo() : null,
    instanceMembers: PROTOTYPE_MEMBERS(model),
    forwardError,
    runtimeError,
    sessionMembers,
    sessionError,
  }
  return { model, probe: loadProbe }
}

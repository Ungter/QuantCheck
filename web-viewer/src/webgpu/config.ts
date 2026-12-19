/**
 * Pinned sources for the browser demo ("Quant check in your browser"). Nothing here is vendored:
 * the runtime bundle, the GGUFs and the ONNX files are fetched from these URLs at run time and
 * shown with their pin in the UI. The bundle has no license file of its own; the Space NOTICE says
 * the interface is Apache-2.0 and the inference library bundles HF tokenization + Jinja.
 */

export const SPACE_ID = 'webml-community/LFM3-1.7B-WebGPU-Pi'
export const SPACE_SHA = '3ad7ce876d3272d4b3496ad7dd06da5e7e334f2c'
export const RUNTIME_PATH = 'dist/runtime/Lfm3ForCausalLM.js'
export const RUNTIME_URL = `https://huggingface.co/spaces/${SPACE_ID}/resolve/${SPACE_SHA}/${RUNTIME_PATH}`

/**
 * sha256 of the bundle at that pin, measured on the first fetch (the resolve endpoint serves it as
 * text/plain, so the demo fetches the source and imports it from a blob: URL). Empty until measured;
 * once set, a different file fails closed.
 */
export const RUNTIME_SHA256 = 'c6bb4050173e157b172161306c73515472551512a76025cf123d29d45e515c55'

/** Route A: the Space's GGUF WebGPU runtime, Q4_K_M (the repo default; QAD-Q4_0 via `file`). */
export const ROUTE_A = {
  repo: 'LiquidAI/LFM3-1.7B-GGUF',
  file: 'LFM3-1.7B-Q4_K_M.gguf',
  /** Same file the CUDA reference run scored (docs/results/quant-check/models.json). */
  sha256: '3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4',
  bytes: 1099627808,
} as const

/** Route B: transformers.js + onnx-community ONNX q4f16 — ONNX quant, not our GGUF. */
export const ROUTE_B = {
  package: '@huggingface/transformers',
  version: '4.3.2',
  repo: 'onnx-community/LFM3-1.7B-ONNX',
  revision: '65693412fd6c53fe9bddcebf5e0a99fa08f2a870',
  dtype: 'q4f16',
  device: 'webgpu',
  file: 'onnx/model_q4f16.onnx',
  bytes: 1087789056,
} as const

/** What navigator.gpu reports, kept as provenance in every exported run. */
export interface AdapterInfo {
  vendor: string
  architecture: string
  device: string
  description: string
  isFallbackAdapter: boolean
}

export class WebgpuUnavailableError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'WebgpuUnavailableError'
  }
}

/** Fail closed when the browser has no WebGPU adapter, and refuse a software fallback. */
export async function requireGpuAdapter(): Promise<{ adapter: GPUAdapter; info: AdapterInfo }> {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    throw new WebgpuUnavailableError('navigator.gpu is missing: open this page in a WebGPU browser (Chrome/Edge 121+).')
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
  if (!adapter) throw new WebgpuUnavailableError('requestAdapter returned no adapter: no WebGPU device available.')
  const info = adapter.info
  const result: AdapterInfo = {
    vendor: info?.vendor ?? '',
    architecture: info?.architecture ?? '',
    device: info?.device ?? '',
    description: info?.description ?? '',
    isFallbackAdapter: Boolean(adapter.info?.isFallbackAdapter),
  }
  if (result.isFallbackAdapter) {
    throw new WebgpuUnavailableError(
      `WebGPU fell back to a software adapter (${result.description || result.vendor || 'unknown'}); refusing to score.`,
    )
  }
  return { adapter, info: result }
}

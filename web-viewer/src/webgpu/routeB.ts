/**
 * Route B (fallback): transformers.js 4.3.2 with onnx-community/LFM3-1.7B-ONNX q4f16 on 'webgpu'.
 * Its weights are an ONNX quant, not our GGUF, so a run from here is labelled as such.
 */
import { ROUTE_B } from './config'

export interface OnnxModel {
  (inputs: Record<string, unknown>): Promise<{ logits: { type?: string; data: ArrayLike<number>; dims: number[] } }>
  dispose?(): Promise<void>
}

export interface LoadedRouteB {
  model: OnnxModel
  loadMs: number
  vocabSize: number
}

export async function loadRouteB(onProgress?: (event: { status?: string; progress?: number; file?: string }) => void): Promise<LoadedRouteB> {
  const tf = (await import('@huggingface/transformers')) as unknown as TransformersModule
  tf.env.allowLocalModels = false
  const started = performance.now()
  const model = (await tf.AutoModelForCausalLM.from_pretrained(ROUTE_B.repo, {
    dtype: ROUTE_B.dtype,
    device: ROUTE_B.device,
    revision: ROUTE_B.revision,
    ...(onProgress ? { progress_callback: onProgress } : {}),
  })) as unknown as OnnxModel
  const loadMs = Math.round(performance.now() - started)
  const config = (model as unknown as { config?: { vocab_size?: number } }).config
  return { model, loadMs, vocabSize: config?.vocab_size ?? 128000 }
}

interface TransformersModule {
  env: { allowLocalModels: boolean }
  AutoModelForCausalLM: { from_pretrained(repo: string, options: Record<string, unknown>): Promise<unknown> }
}

const HALF = new Float32Array(1)
const HALF_BITS = new Uint16Array(HALF.buffer)

function halfToFloat(bits: number): number {
  HALF_BITS[0] = bits
  return HALF[0]!
}

/** logits tensor -> a fresh float32 copy of the [sequence, vocab] rows. */
export function toFloat32Logits(logits: { type?: string; data: ArrayLike<number>; dims: number[] }): {
  data: Float32Array
  rows: number
  vocab: number
} {
  if (logits.dims.length !== 3 || logits.dims[0] !== 1) {
    throw new Error(`expected logits dims [1, sequence, vocab], got [${logits.dims.join(', ')}]`)
  }
  const rows = logits.dims[1]!
  const vocab = logits.dims[2]!
  const data = logits.data
  const out = new Float32Array(rows * vocab)
  if (logits.type === 'float16' || data instanceof Uint16Array) {
    for (let i = 0; i < out.length; i++) out[i] = halfToFloat(data[i]!)
    return { data: out, rows, vocab }
  }
  for (let i = 0; i < out.length; i++) out[i] = data[i]!
  return { data: out, rows, vocab }
}

/**
 * Teacher-forced pass over prompt + continuation in ONE forward (the same shape as qc_logits
 * --mode force). The ONNX graph takes `attention_mask` as a required input, so ones are passed
 * alongside `input_ids`. Returns the logits rows for the continuation positions: row
 * `promptLength - 1 + j` predicts continuation token j.
 */
export async function forwardTeacherForced(
  model: OnnxModel,
  inputIds: readonly number[],
  promptLength: number,
): Promise<{ logits: Float32Array; rows: number; vocab: number; firstRow: number; sequence: number }> {
  const tf = (await import('@huggingface/transformers')) as unknown as {
    Tensor: new (type: string, data: unknown, dims: number[]) => unknown
  }
  const ids = new tf.Tensor('int64', BigInt64Array.from(inputIds, (id) => BigInt(id)), [1, inputIds.length])
  const mask = new tf.Tensor('int64', new BigInt64Array(inputIds.length).fill(1n), [1, inputIds.length])
  const output = (await model({ input_ids: ids, attention_mask: mask, use_cache: false })) as {
    logits: { type?: string; data: ArrayLike<number>; dims: number[]; dispose?: () => void }
    [key: string]: unknown
  }
  const { data, rows, vocab } = toFloat32Logits(output.logits)
  for (const tensor of Object.values(output)) {
    const dispose = (tensor as { dispose?: () => void } | null)?.dispose
    if (typeof dispose === 'function') dispose.call(tensor)
  }
  const firstRow = promptLength - 1
  if (firstRow < 0 || rows < firstRow + 1) {
    throw new Error(`model returned ${rows} logits rows for a ${promptLength}-token prompt`)
  }
  return { logits: data, rows, vocab, firstRow, sequence: inputIds.length }
}

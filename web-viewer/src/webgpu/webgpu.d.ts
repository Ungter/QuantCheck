/**
 * Minimal WebGPU surface used by the demo (TypeScript's DOM lib has no WebGPU types yet). Only the
 * adapter probe is needed here; the runtimes bring their own types.
 */
interface GPUAdapterInfo {
  vendor?: string
  architecture?: string
  device?: string
  description?: string
  isFallbackAdapter?: boolean
}

interface GPUAdapter {
  info?: GPUAdapterInfo
}

interface GPU {
  requestAdapter(options?: { powerPreference?: 'low-power' | 'high-performance' }): Promise<GPUAdapter | null>
}

interface Navigator {
  gpu?: GPU
}

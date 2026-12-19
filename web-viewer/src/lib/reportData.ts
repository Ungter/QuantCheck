/**
 * The bundled phase-4 report (docs/results/quant-check/lfm3-cuda/report.json) and the loader
 * for a dropped report file. Nothing here runs inference: the browser only recomputes the
 * report's numbers (see quantcheck.ts).
 */
import reportJson from '../../../docs/results/quant-check/lfm3-cuda/report.json'
import { errorMessage, parseReport, type Report } from './quantcheck.ts'

export const BUNDLED_NAME = 'docs/results/quant-check/lfm3-cuda/report.json'

export type BundledLoad =
  | { ok: true; name: string; report: Report }
  | { ok: false; name: string; error: string }

/** Parse the bundled LFM3 report once; a malformed file becomes an error message. */
export function loadBundled(): BundledLoad {
  try {
    return { ok: true, name: BUNDLED_NAME, report: parseReport(reportJson) }
  } catch (err) {
    return { ok: false, name: BUNDLED_NAME, error: errorMessage(err) }
  }
}

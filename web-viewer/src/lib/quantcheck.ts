/**
 * Quant check facts, recomputed from the quantcheck-report/1 JSON (phase 4 CLI output, e.g.
 * docs/results/quant-check/lfm3-cuda/report.json). Pure functions over parsed data: nothing here
 * runs a model. Mirrors the lib/gguf.ts pattern: every displayed number is re-derived from the
 * raw report and compared with the stored summary; a disagreement becomes a note, and a report
 * that does not parse fails closed with a clear error.
 *
 * Semantics mirror quantcheck/report.py:
 *   kldMean            = mean of kldByVariant
 *   confidentFlipRate  = mean of confidentFlipRateByVariant
 *   flipsTotal         = confidentFlips + nearTieFlips
 *   agree              = total - flipsTotal (top-1 agreement)
 *   flip class         = refMargin < marginThreshold ? near_tie : confident
 *   per-preset gate    = regression <= (presets[stem] ?? default)
 *   smallestQuant      = smallest passing GGUF by bytes (order breaks ties)
 *   measured floor     = gate kldMeanAboveFloor = max(0, kldMean - kldMeanMax) and
 *                        confidentFlipRateAboveFloor = flipsAboveFloor / positions
 *                        (metrics kld_above_floor, confident_flip_rate_above_floor)
 */

export class ReportError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ReportError'
  }
}

export type FlipClass = 'near_tie' | 'confident'
export const FLIP_CLASSES: readonly FlipClass[] = ['near_tie', 'confident']

export const REPORT_FORMAT = 'quantcheck-report/1'

// ---------------------------------------------------------------- types (post-parse)

export interface Failure {
  quant: string
  metric: string
  preset?: string
  value: number
  threshold: number
  /** strict gate only: why a check failed ('borderline' / 'clear fail') */
  confidence?: ConfidenceLabel
  ci?: Interval
  mcnemarPValue?: number
}

export type ConfidenceLabel = 'clear pass' | 'borderline' | 'clear fail'
export const CONFIDENCE_LABELS: readonly ConfidenceLabel[] = ['clear pass', 'borderline', 'clear fail']
export type GateMode = 'default' | 'strict'
export interface Interval {
  low: number
  high: number
}
/** prompt-bootstrap 95% intervals of the gated values (optional: older reports have none) */
export interface Uncertainty {
  kldCi: Interval | null
  confidentFlipRateCi: Interval | null
}

export interface EngineInfo {
  llamaCommit: string | null
  buildFlags: Record<string, string>
  backend: string | null
  n_gpu_layers: number | null
  threads: number | null
  threadsBatch: number | null
  device: string | null
  gpu: string | null
  driver: string | null
  tool: { name: string | null; mode: string | null } | null
}

export interface QuantFidelity {
  quant: string
  bytes: number | null
  sha256: string | null
  positions: number
  k: number
  kldMean: number
  kldByVariant: number[]
  confidentFlipRate: number
  confidentFlipRateByVariant: number[]
  top1Agreement: { agree: number; total: number; rate: number | null }
  confidentFlips: number
  nearTieFlips: number
  flipsTotal: number
  /** set when the report has a measured noise floor (report.build_report) */
  kldMeanAboveFloor: number | null
  flipsAboveFloor: number | null
  confidentFlipRateAboveFloor: number | null
  /** optional: 95% prompt-bootstrap intervals (report.build_report) */
  uncertainty: Uncertainty | null
  engine: EngineInfo | null
  failures: Failure[]
  passed: boolean
}

export interface Thresholds {
  source: string
  marginThreshold: number
  maxKld: number | null
  maxConfidentFlipRate: number | null
  maxOutcomeRegressions: { default: number | null; presets: Record<string, number> }
  /** optional gate mode (default 'default') */
  gate: GateMode
}

export interface OutcomeRow {
  quant: string
  cases: number
  unchangedPass: number
  unchangedFail: number
  regression: number
  improvement: number
  /** optional: regressions - improvements and the exact one-sided McNemar p-value */
  netRegression: number | null
  mcnemarPValue: number | null
  confidence: ConfidenceLabel | null
  identical: number
  medianFirstDivergence: number | null
  regressionThreshold: number | null
  passed: boolean
}

export interface PresetOutcomes {
  preset: string
  file: string
  caseCount: number | null
  sha256: string | null
  promptsSha256: string | null
  perQuant: OutcomeRow[]
}

export interface FlaggedFlip {
  quant: string
  variant: string
  prompt: number | null
  promptLabel: string
  pos: number | null
  refMargin: number
  class: string
  refToken: number | null
  quantToken: number | null
  refText: string | null
  quantText: string | null
  context: string | null
}

export interface FlaggedRegression {
  quant: string
  preset: string
  id: string
  refMargin: number | null
  firstDivergence: { position: number | null; kind: string | null; refToken: number | null; quantToken: number | null } | null
  refText: string | null
  quantText: string | null
  refReason: string | null
  quantReason: string | null
}

export interface RunInfo {
  backend: string | null
  threads: number | null
  n_gpu_layers: number | null
  device: string | null
  gpu: string | null
  driver: string | null
  llamaCommit: string | null
  buildFlags: Record<string, string>
  variants: string[]
}

export interface Verdict {
  passed: boolean
  gate?: GateMode
  smallestQuant: string | null
  smallestQuantBytes: number | null
  passingQuants: string[]
  failures: Failure[]
}

export interface NoiseFloor {
  /** 'measured' or 'not measured' */
  status: string
  note: string | null
  source: string | null
  /** measured floor only */
  kldMeanMax: number | null
  flipMaxMargin: number | null
}

export interface Report {
  format: string
  createdUtc: string
  model: string
  repo: string
  revision: string
  run: RunInfo
  thresholds: Thresholds
  fidelity: {
    positions: number
    k: number
    marginThreshold: number
    /** max(marginThreshold, noise floor flipMaxMargin); null in reports without it */
    effectiveMarginThreshold: number | null
    kldMethod: string
    perQuant: QuantFidelity[]
  }
  outcomes: { presets: PresetOutcomes[] }
  noiseFloor: NoiseFloor
  flagged: { confidentFlips: FlaggedFlip[]; regressions: FlaggedRegression[] }
  verdict: Verdict
  receipt: { file: string; sha256: string } | null
}

// ---------------------------------------------------------------- fail-closed parsing

type Obj = Record<string, unknown>

const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v)
const isFiniteNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

const obj = (v: unknown, what: string): Obj => {
  if (!isObj(v)) throw new ReportError(`${what}: expected an object`)
  return v
}
const str = (o: Obj, key: string, what: string): string => {
  const v = o[key]
  if (typeof v !== 'string') throw new ReportError(`${what}.${key}: expected a string`)
  return v
}
const num = (o: Obj, key: string, what: string): number => {
  const v = o[key]
  if (!isFiniteNum(v)) throw new ReportError(`${what}.${key}: expected a finite number`)
  return v
}
const int = (o: Obj, key: string, what: string, min = 0): number => {
  const v = o[key]
  if (typeof v !== 'number' || !Number.isInteger(v) || v < min) {
    throw new ReportError(`${what}.${key}: expected an integer >= ${min}`)
  }
  return v
}
const bool = (o: Obj, key: string, what: string): boolean => {
  const v = o[key]
  if (typeof v !== 'boolean') throw new ReportError(`${what}.${key}: expected a boolean`)
  return v
}
const strOrNull = (o: Obj, key: string, what: string): string | null => {
  const v = o[key]
  if (v === null || v === undefined) return null
  if (typeof v !== 'string') throw new ReportError(`${what}.${key}: expected a string or null`)
  return v
}
const numOrNull = (o: Obj, key: string, what: string): number | null => {
  const v = o[key]
  if (v === null || v === undefined) return null
  if (!isFiniteNum(v)) throw new ReportError(`${what}.${key}: expected a finite number or null`)
  return v
}
const intOrNull = (o: Obj, key: string, what: string, min = 0): number | null => {
  const v = o[key]
  if (v === null || v === undefined) return null
  if (typeof v !== 'number' || !Number.isInteger(v) || v < min) {
    throw new ReportError(`${what}.${key}: expected an integer >= ${min} or null`)
  }
  return v
}
const signedIntOrNull = (o: Obj, key: string, what: string): number | null => {
  const v = o[key]
  if (v === null || v === undefined) return null
  if (typeof v !== 'number' || !Number.isInteger(v)) {
    throw new ReportError(`${what}.${key}: expected an integer or null`)
  }
  return v
}
const arr = (v: unknown, what: string): unknown[] => {
  if (!Array.isArray(v)) throw new ReportError(`${what}: expected an array`)
  return v
}
const numArray = (o: Obj, key: string, what: string): number[] =>
  arr(o[key], `${what}.${key}`).map((x, i) => {
    if (!isFiniteNum(x)) throw new ReportError(`${what}.${key}[${i}]: expected a finite number`)
    return x
  })
const strArray = (o: Obj, key: string, what: string): string[] =>
  arr(o[key], `${what}.${key}`).map((x, i) => {
    if (typeof x !== 'string') throw new ReportError(`${what}.${key}[${i}]: expected a string`)
    return x
  })
const strRecord = (v: unknown, what: string): Record<string, string> => {
  if (v === null || v === undefined) return {}
  const o = obj(v, what)
  const out: Record<string, string> = {}
  for (const [k, x] of Object.entries(o)) {
    if (typeof x !== 'string') throw new ReportError(`${what}.${k}: expected a string`)
    out[k] = x
  }
  return out
}
const intRecord = (v: unknown, what: string): Record<string, number> => {
  if (v === null || v === undefined) return {}
  const o = obj(v, what)
  const out: Record<string, number> = {}
  for (const [k, x] of Object.entries(o)) {
    if (typeof x !== 'number' || !Number.isInteger(x) || x < 0) {
      throw new ReportError(`${what}.${k}: expected an integer >= 0`)
    }
    out[k] = x
  }
  return out
}

function parseFailure(v: unknown, what: string): Failure {
  const o = obj(v, what)
  const failure: Failure = {
    quant: str(o, 'quant', what),
    metric: str(o, 'metric', what),
    value: num(o, 'value', what),
    threshold: num(o, 'threshold', what),
  }
  const preset = strOrNull(o, 'preset', what)
  if (preset !== null) failure.preset = preset
  if (o['confidence'] !== undefined && o['confidence'] !== null) {
    const label = str(o, 'confidence', what)
    if (!CONFIDENCE_LABELS.includes(label as ConfidenceLabel)) {
      throw new ReportError(`${what}.confidence: unknown label ${JSON.stringify(label)}`)
    }
    failure.confidence = label as ConfidenceLabel
  }
  if (o['ci'] !== undefined && o['ci'] !== null) failure.ci = parseInterval(o['ci'], `${what}.ci`)
  const p = probOrNull(o, 'mcnemarPValue', what)
  if (p !== null) failure.mcnemarPValue = p
  return failure
}

const probOrNull = (o: Obj, key: string, what: string): number | null => {
  const v = numOrNull(o, key, what)
  if (v !== null && (v < 0 || v > 1)) {
    throw new ReportError(`${what}.${key}: expected a probability in [0, 1]`)
  }
  return v
}

function parseInterval(v: unknown, what: string): Interval {
  const o = obj(v, what)
  const low = num(o, 'low', what)
  const high = num(o, 'high', what)
  if (low > high) throw new ReportError(`${what}: low ${low} > high ${high}`)
  return { low, high }
}

function parseOptionalInterval(v: unknown, what: string): Interval | null {
  if (v === null || v === undefined) return null
  return parseInterval(v, what)
}

function parseUncertainty(v: unknown, what: string): Uncertainty | null {
  if (v === null || v === undefined) return null
  const o = obj(v, what)
  return {
    kldCi: parseOptionalInterval(o['kldCi'], `${what}.kldCi`),
    confidentFlipRateCi: parseOptionalInterval(o['confidentFlipRateCi'], `${what}.confidentFlipRateCi`),
  }
}

function parseConfidenceLabel(v: unknown, what: string): ConfidenceLabel | null {
  if (v === null || v === undefined) return null
  if (typeof v !== 'string' || !CONFIDENCE_LABELS.includes(v as ConfidenceLabel)) {
    throw new ReportError(`${what}: expected one of ${CONFIDENCE_LABELS.join(', ')}, got ${JSON.stringify(v)}`)
  }
  return v as ConfidenceLabel
}

function parseEngine(v: unknown, what: string): EngineInfo | null {
  if (v === null || v === undefined) return null
  const o = obj(v, what)
  let tool: EngineInfo['tool'] = null
  if (o['tool'] !== null && o['tool'] !== undefined) {
    const t = obj(o['tool'], `${what}.tool`)
    tool = { name: strOrNull(t, 'name', `${what}.tool`), mode: strOrNull(t, 'mode', `${what}.tool`) }
  }
  return {
    llamaCommit: strOrNull(o, 'llamaCommit', what),
    buildFlags: strRecord(o['buildFlags'], `${what}.buildFlags`),
    backend: strOrNull(o, 'backend', what),
    n_gpu_layers: intOrNull(o, 'n_gpu_layers', what),
    threads: intOrNull(o, 'threads', what),
    threadsBatch: intOrNull(o, 'threadsBatch', what),
    device: strOrNull(o, 'device', what),
    gpu: strOrNull(o, 'gpu', what),
    driver: strOrNull(o, 'driver', what),
    tool,
  }
}

function parseQuantFidelity(v: unknown, what: string): QuantFidelity {
  const o = obj(v, what)
  const top1 = obj(o['top1Agreement'], `${what}.top1Agreement`)
  return {
    quant: str(o, 'quant', what),
    bytes: intOrNull(o, 'bytes', what, 1),
    sha256: strOrNull(o, 'sha256', what),
    positions: int(o, 'positions', what, 1),
    k: int(o, 'k', what, 1),
    kldMean: num(o, 'kldMean', what),
    kldByVariant: numArray(o, 'kldByVariant', what),
    confidentFlipRate: num(o, 'confidentFlipRate', what),
    confidentFlipRateByVariant: numArray(o, 'confidentFlipRateByVariant', what),
    top1Agreement: {
      agree: int(top1, 'agree', `${what}.top1Agreement`),
      total: int(top1, 'total', `${what}.top1Agreement`, 1),
      rate: numOrNull(top1, 'rate', `${what}.top1Agreement`),
    },
    confidentFlips: int(o, 'confidentFlips', what),
    nearTieFlips: int(o, 'nearTieFlips', what),
    flipsTotal: int(o, 'flipsTotal', what),
    kldMeanAboveFloor: numOrNull(o, 'kldMeanAboveFloor', what),
    flipsAboveFloor: intOrNull(o, 'flipsAboveFloor', what),
    confidentFlipRateAboveFloor: numOrNull(o, 'confidentFlipRateAboveFloor', what),
    uncertainty: parseUncertainty(o['uncertainty'], `${what}.uncertainty`),
    engine: parseEngine(o['engine'], `${what}.engine`),
    failures: arr(o['failures'], `${what}.failures`).map((f, i) => parseFailure(f, `${what}.failures[${i}]`)),
    passed: bool(o, 'passed', what),
  }
}

function parseOutcomeRow(v: unknown, what: string): OutcomeRow {
  const o = obj(v, what)
  return {
    quant: str(o, 'quant', what),
    cases: int(o, 'cases', what, 1),
    unchangedPass: int(o, 'unchangedPass', what),
    unchangedFail: int(o, 'unchangedFail', what),
    regression: int(o, 'regression', what),
    improvement: int(o, 'improvement', what),
    netRegression: signedIntOrNull(o, 'netRegression', what),
    mcnemarPValue: probOrNull(o, 'mcnemarPValue', what),
    confidence: parseConfidenceLabel(o['confidence'], `${what}.confidence`),
    identical: int(o, 'identical', what),
    medianFirstDivergence: numOrNull(o, 'medianFirstDivergence', what),
    regressionThreshold: intOrNull(o, 'regressionThreshold', what),
    passed: bool(o, 'passed', what),
  }
}

function parsePreset(v: unknown, what: string): PresetOutcomes {
  const o = obj(v, what)
  return {
    preset: str(o, 'preset', what),
    file: str(o, 'file', what),
    caseCount: intOrNull(o, 'caseCount', what, 1),
    sha256: strOrNull(o, 'sha256', what),
    promptsSha256: strOrNull(o, 'promptsSha256', what),
    perQuant: arr(o['perQuant'], `${what}.perQuant`).map((r, i) => parseOutcomeRow(r, `${what}.perQuant[${i}]`)),
  }
}

function parseFlaggedFlip(v: unknown, what: string): FlaggedFlip {
  const o = obj(v, what)
  const refMargin = num(o, 'refMargin', what)
  if (refMargin < 0) throw new ReportError(`${what}.refMargin: expected >= 0 (reference top-1 margin in nats)`)
  return {
    quant: str(o, 'quant', what),
    variant: str(o, 'variant', what),
    prompt: intOrNull(o, 'prompt', what),
    promptLabel: str(o, 'promptLabel', what),
    pos: intOrNull(o, 'pos', what),
    refMargin,
    class: str(o, 'class', what),
    refToken: intOrNull(o, 'refToken', what),
    quantToken: intOrNull(o, 'quantToken', what),
    refText: strOrNull(o, 'refText', what),
    quantText: strOrNull(o, 'quantText', what),
    context: strOrNull(o, 'context', what),
  }
}

function parseFlaggedRegression(v: unknown, what: string): FlaggedRegression {
  const o = obj(v, what)
  let firstDivergence: FlaggedRegression['firstDivergence'] = null
  if (o['firstDivergence'] !== null && o['firstDivergence'] !== undefined) {
    const d = obj(o['firstDivergence'], `${what}.firstDivergence`)
    firstDivergence = {
      position: numOrNull(d, 'position', `${what}.firstDivergence`),
      kind: strOrNull(d, 'kind', `${what}.firstDivergence`),
      refToken: intOrNull(d, 'refToken', `${what}.firstDivergence`),
      quantToken: intOrNull(d, 'quantToken', `${what}.firstDivergence`),
    }
  }
  return {
    quant: str(o, 'quant', what),
    preset: str(o, 'preset', what),
    id: str(o, 'id', what),
    refMargin: numOrNull(o, 'refMargin', what),
    firstDivergence,
    refText: strOrNull(o, 'refText', what),
    quantText: strOrNull(o, 'quantText', what),
    refReason: strOrNull(o, 'refReason', what),
    quantReason: strOrNull(o, 'quantReason', what),
  }
}

function parseVerdict(v: unknown, what: string): Verdict {
  const o = obj(v, what)
  const verdict: Verdict = {
    passed: bool(o, 'passed', what),
    smallestQuant: strOrNull(o, 'smallestQuant', what),
    smallestQuantBytes: intOrNull(o, 'smallestQuantBytes', what, 1),
    passingQuants: strArray(o, 'passingQuants', what),
    failures: arr(o['failures'], `${what}.failures`).map((f, i) => parseFailure(f, `${what}.failures[${i}]`)),
  }
  if (o['gate'] !== undefined && o['gate'] !== null) {
    const gate = str(o, 'gate', what)
    if (gate !== 'default' && gate !== 'strict') throw new ReportError(`${what}.gate: unknown gate ${JSON.stringify(gate)}`)
    verdict.gate = gate
  }
  return verdict
}

/** Parse and validate a quantcheck-report/1 JSON. Anything malformed throws ReportError. */
export function parseReport(json: unknown): Report {
  const o = obj(json, 'report')
  const format = str(o, 'format', 'report')
  if (format !== REPORT_FORMAT) {
    throw new ReportError(`report.format: expected ${REPORT_FORMAT}, got ${JSON.stringify(format)}`)
  }
  const runO = obj(o['run'], 'report.run')
  const run: RunInfo = {
    backend: strOrNull(runO, 'backend', 'report.run'),
    threads: intOrNull(runO, 'threads', 'report.run'),
    n_gpu_layers: intOrNull(runO, 'n_gpu_layers', 'report.run'),
    device: strOrNull(runO, 'device', 'report.run'),
    gpu: strOrNull(runO, 'gpu', 'report.run'),
    driver: strOrNull(runO, 'driver', 'report.run'),
    llamaCommit: strOrNull(runO, 'llamaCommit', 'report.run'),
    buildFlags: strRecord(runO['buildFlags'], 'report.run.buildFlags'),
    variants: strArray(runO, 'variants', 'report.run'),
  }
  const thrO = obj(o['thresholds'], 'report.thresholds')
  const regO = obj(thrO['maxOutcomeRegressions'], 'report.thresholds.maxOutcomeRegressions')
  const thresholds: Thresholds = {
    source: str(thrO, 'source', 'report.thresholds'),
    marginThreshold: num(thrO, 'marginThreshold', 'report.thresholds'),
    maxKld: numOrNull(thrO, 'maxKld', 'report.thresholds'),
    maxConfidentFlipRate: numOrNull(thrO, 'maxConfidentFlipRate', 'report.thresholds'),
    maxOutcomeRegressions: {
      default: intOrNull(regO, 'default', 'report.thresholds.maxOutcomeRegressions'),
      presets: intRecord(regO['presets'], 'report.thresholds.maxOutcomeRegressions.presets'),
    },
    gate: 'default',
  }
  if (thrO['gate'] !== undefined && thrO['gate'] !== null) {
    const gate = str(thrO, 'gate', 'report.thresholds')
    if (gate !== 'default' && gate !== 'strict') {
      throw new ReportError(`report.thresholds.gate: expected 'default' or 'strict', got ${JSON.stringify(gate)}`)
    }
    thresholds.gate = gate
  }
  if (thresholds.maxKld === null && thresholds.maxConfidentFlipRate === null && thresholds.maxOutcomeRegressions.default === null && Object.keys(thresholds.maxOutcomeRegressions.presets).length === 0) {
    throw new ReportError('report.thresholds: no max_* threshold configured')
  }
  const fidO = obj(o['fidelity'], 'report.fidelity')
  const perQuant = arr(fidO['perQuant'], 'report.fidelity.perQuant').map((q, i) => parseQuantFidelity(q, `report.fidelity.perQuant[${i}]`))
  if (perQuant.length === 0) throw new ReportError('report.fidelity.perQuant: no quants')
  const outO = obj(o['outcomes'], 'report.outcomes')
  const noiseO = obj(o['noiseFloor'], 'report.noiseFloor')
  const noiseStatus = str(noiseO, 'status', 'report.noiseFloor')
  if (noiseStatus !== 'measured' && noiseStatus !== 'not measured') {
    throw new ReportError(`report.noiseFloor.status: expected 'measured' or 'not measured', got ${JSON.stringify(noiseStatus)}`)
  }
  const measured = noiseStatus === 'measured'
  const noiseFloor: NoiseFloor = {
    status: noiseStatus,
    note: strOrNull(noiseO, 'note', 'report.noiseFloor'),
    source: strOrNull(noiseO, 'source', 'report.noiseFloor'),
    kldMeanMax: measured ? num(noiseO, 'kldMeanMax', 'report.noiseFloor') : null,
    flipMaxMargin: measured ? num(noiseO, 'flipMaxMargin', 'report.noiseFloor') : null,
  }
  perQuant.forEach((q, i) => {
    const above = [q.kldMeanAboveFloor, q.flipsAboveFloor, q.confidentFlipRateAboveFloor]
    if (measured && above.some((v) => v === null)) {
      throw new ReportError(`report.fidelity.perQuant[${i}]: measured noise floor but no above-floor values`)
    }
    if (!measured && above.some((v) => v !== null)) {
      throw new ReportError(`report.fidelity.perQuant[${i}]: above-floor values without a measured noise floor`)
    }
  })
  const flaggedO = obj(o['flagged'], 'report.flagged')
  let receipt: Report['receipt'] = null
  if (o['receipt'] !== null && o['receipt'] !== undefined) {
    const r = obj(o['receipt'], 'report.receipt')
    receipt = { file: str(r, 'file', 'report.receipt'), sha256: str(r, 'sha256', 'report.receipt') }
  }
  return {
    format,
    createdUtc: str(o, 'createdUtc', 'report'),
    model: str(o, 'model', 'report'),
    repo: str(o, 'repo', 'report'),
    revision: str(o, 'revision', 'report'),
    run,
    thresholds,
    fidelity: {
      positions: int(fidO, 'positions', 'report.fidelity', 1),
      k: int(fidO, 'k', 'report.fidelity', 1),
      marginThreshold: num(fidO, 'marginThreshold', 'report.fidelity'),
      effectiveMarginThreshold: numOrNull(fidO, 'effectiveMarginThreshold', 'report.fidelity'),
      kldMethod: str(fidO, 'kldMethod', 'report.fidelity'),
      perQuant,
    },
    outcomes: {
      presets: arr(outO['presets'], 'report.outcomes.presets').map((p, i) => parsePreset(p, `report.outcomes.presets[${i}]`)),
    },
    noiseFloor,
    flagged: {
      confidentFlips: arr(flaggedO['confidentFlips'], 'report.flagged.confidentFlips').map((f, i) => parseFlaggedFlip(f, `report.flagged.confidentFlips[${i}]`)),
      regressions: arr(flaggedO['regressions'], 'report.flagged.regressions').map((r, i) => parseFlaggedRegression(r, `report.flagged.regressions[${i}]`)),
    },
    verdict: parseVerdict(o['verdict'], 'report.verdict'),
    receipt,
  }
}

/** Parse report text (a dropped file): invalid JSON or a bad shape is a ReportError. */
export function parseReportText(text: string): Report {
  let json: unknown
  try {
    json = JSON.parse(text)
  } catch (err) {
    throw new ReportError(`not valid JSON: ${err instanceof Error ? err.message : String(err)}`)
  }
  return parseReport(json)
}

export const errorMessage = (err: unknown): string => (err instanceof Error ? err.message : String(err))

// ---------------------------------------------------------------- recomputation

const close = (a: number, b: number): boolean => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b))

/** Mean of a non-empty list; NaN for an empty one (it can never match a stored finite value). */
export function mean(xs: readonly number[]): number {
  return xs.length === 0 ? NaN : xs.reduce((a, b) => a + b, 0) / xs.length
}

/** quantcheck.metrics.flip_class: near_tie below the threshold, confident at or above it. */
export function flipClassFor(refMargin: number, marginThreshold: number): FlipClass {
  return refMargin < marginThreshold ? 'near_tie' : 'confident'
}

/** quantcheck.metrics.check_confidence: CI upper bound under the threshold = clear pass. */
export function checkConfidence(value: number | null, threshold: number, ci: Interval | null): ConfidenceLabel {
  if (ci === null || value === null) return 'borderline'
  if (ci.high < threshold) return 'clear pass'
  if (ci.low > threshold) return 'clear fail'
  return 'borderline'
}

/** quantcheck.metrics.outcome_confidence. */
export function outcomeConfidence(value: number | null, threshold: number | null, pValue: number | null): ConfidenceLabel {
  if (value === null || threshold === null) return 'borderline'
  if (value > threshold) return 'clear fail'
  if (pValue !== null && pValue <= MCNEMAR_ALPHA) return 'borderline'
  return 'clear pass'
}

export const MCNEMAR_ALPHA = 0.05

const CONFIDENCE_ORDER: Record<ConfidenceLabel, number> = { 'clear pass': 0, borderline: 1, 'clear fail': 2 }

/** Most severe confidence label ('clear pass' < 'borderline' < 'clear fail'). */
export function worstConfidence(labels: readonly (ConfidenceLabel | null | undefined)[]): ConfidenceLabel | null {
  let worst: ConfidenceLabel | null = null
  for (const label of labels) {
    if (label === null || label === undefined) continue
    if (worst === null || CONFIDENCE_ORDER[label] > CONFIDENCE_ORDER[worst]) worst = label
  }
  return worst
}

/** Lanczos log-gamma (g = 7), enough for the exact binomial tail below. */
function lgamma(x: number): number {
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lgamma(1 - x)
  x -= 1
  let a = c[0]!
  const t = x + 7.5
  for (let i = 1; i < 9; i++) a += c[i]! / (x + i)
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a)
}

/** quantcheck.metrics.mcnemar_exact_p: P(Binomial(b + c, 1/2) >= b). */
export function mcnemarExactP(regressions: number, improvements: number): number {
  if (regressions < 0 || improvements < 0 || !Number.isInteger(regressions) || !Number.isInteger(improvements)) {
    throw new ReportError('mcnemarExactP: counts must be non-negative integers')
  }
  const n = regressions + improvements
  if (regressions === 0) return 1
  if (improvements === 0) return 2 ** -n
  const logs: number[] = []
  let maxLog = -Infinity
  for (let k = regressions; k <= n; k++) {
    const lt = lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) - n * Math.LN2
    logs.push(lt)
    if (lt > maxLog) maxLog = lt
  }
  let sum = 0
  for (const lt of logs) sum += Math.exp(lt - maxLog)
  return Math.min(1, Math.exp(maxLog) * sum)
}

export interface FidelityRow {
  quant: string
  bytes: number | null
  sha256: string | null
  positions: number
  k: number
  /** mean of kldByVariant */
  kldMean: number
  kldByVariant: number[]
  /** mean of confidentFlipRateByVariant */
  confidentFlipRate: number
  confidentFlipRateByVariant: number[]
  confidentFlips: number
  nearTieFlips: number
  flipsTotal: number
  nearTieRate: number
  /** total - flipsTotal */
  agree: number
  total: number
  top1Rate: number
  /** measured noise floor only: max(0, kldMean - floor.kldMeanMax) */
  kldMeanAboveFloor: number | null
  /** measured noise floor only: stored flips with a reference margin above the effective threshold */
  flipsAboveFloor: number | null
  /** flipsAboveFloor / positions */
  confidentFlipRateAboveFloor: number | null
  /** optional: 95% prompt-bootstrap intervals of the gated values */
  uncertainty: Uncertainty | null
  /** worst confidence label over the gated checks, filled by verdictFacts */
  confidence: ConfidenceLabel | null
  /** the values the thresholds gate: above-floor ones when the floor is measured */
  gatedKld: number
  gatedConfidentFlipRate: number
  passed: boolean
  engine: EngineInfo | null
  notes: string[]
}

/** Per-quant fidelity recomputed from the variant arrays and cross-checked with the summary. */
export function fidelityRows(report: Report): FidelityRow[] {
  return report.fidelity.perQuant.map((q): FidelityRow => {
    const notes: string[] = []
    const note = (what: string, stored: number | null, recomputed: number) => {
      if (stored === null || !close(recomputed, stored)) {
        notes.push(`${q.quant}.${what}: stored ${stored}, recomputed ${recomputed}`)
      }
    }
    const kldMean = mean(q.kldByVariant)
    const confidentFlipRate = mean(q.confidentFlipRateByVariant)
    note('kldMean', q.kldMean, kldMean)
    note('confidentFlipRate', q.confidentFlipRate, confidentFlipRate)
    if (q.kldByVariant.length !== report.run.variants.length || q.confidentFlipRateByVariant.length !== report.run.variants.length) {
      notes.push(`${q.quant}.variant arrays: expected ${report.run.variants.length} entries (run.variants)`)
    }
    if (report.run.variants.length === 1) {
      // single variant: the per-variant rate is confidentFlips / positions
      note('confidentFlipRate (confidentFlips / positions)', q.confidentFlipRate, q.confidentFlips / q.positions)
    }
    const flipsTotal = q.confidentFlips + q.nearTieFlips
    if (flipsTotal !== q.flipsTotal) {
      notes.push(`${q.quant}.flipsTotal: stored ${q.flipsTotal}, recomputed ${flipsTotal}`)
    }
    const total = q.top1Agreement.total
    const agree = total - flipsTotal
    if (agree !== q.top1Agreement.agree) {
      notes.push(`${q.quant}.top1Agreement.agree: stored ${q.top1Agreement.agree}, recomputed ${agree}`)
    }
    if (total !== q.positions || total !== report.fidelity.positions) {
      notes.push(`${q.quant}.positions: stored ${q.positions}, top-1 total ${total}, report ${report.fidelity.positions}`)
    }
    const top1Rate = total === 0 ? NaN : agree / total
    note('top1Agreement.rate', q.top1Agreement.rate, top1Rate)
    if (q.k !== report.fidelity.k) notes.push(`${q.quant}.k: stored ${q.k}, report ${report.fidelity.k}`)
    // measured noise floor (report.build_report): KLD above the floor's mean, flips above max(threshold, flipMaxMargin)
    const floorKld = report.noiseFloor.kldMeanMax
    const kldMeanAboveFloor = floorKld === null ? null : Math.max(0, kldMean - floorKld)
    if (kldMeanAboveFloor !== null) note('kldMeanAboveFloor', q.kldMeanAboveFloor, kldMeanAboveFloor)
    const flipsAboveFloor = q.flipsAboveFloor
    const confidentFlipRateAboveFloor = flipsAboveFloor === null ? null : flipsAboveFloor / q.positions
    if (flipsAboveFloor !== null && confidentFlipRateAboveFloor !== null) {
      note('confidentFlipRateAboveFloor', q.confidentFlipRateAboveFloor, confidentFlipRateAboveFloor)
      // the effective threshold is never below marginThreshold, so these flips are a subset of the confident ones
      if (flipsAboveFloor > q.confidentFlips) {
        notes.push(`${q.quant}.flipsAboveFloor: ${flipsAboveFloor} > confident flips ${q.confidentFlips}`)
      }
    }
    return {
      quant: q.quant,
      bytes: q.bytes,
      sha256: q.sha256,
      positions: q.positions,
      k: q.k,
      kldMean,
      kldByVariant: q.kldByVariant,
      confidentFlipRate,
      confidentFlipRateByVariant: q.confidentFlipRateByVariant,
      confidentFlips: q.confidentFlips,
      nearTieFlips: q.nearTieFlips,
      flipsTotal,
      nearTieRate: q.nearTieFlips / q.positions,
      agree,
      total,
      top1Rate,
      kldMeanAboveFloor,
      flipsAboveFloor,
      confidentFlipRateAboveFloor,
      uncertainty: q.uncertainty,
      confidence: null,
      gatedKld: kldMeanAboveFloor ?? kldMean,
      gatedConfidentFlipRate: confidentFlipRateAboveFloor ?? confidentFlipRate,
      passed: true, // filled by verdictFacts
      engine: q.engine,
      notes,
    }
  })
}

export interface VerdictFacts {
  passed: boolean
  smallestQuant: string | null
  smallestQuantBytes: number | null
  passingQuants: string[]
  failures: Failure[]
  perQuantPassed: Map<string, boolean>
  notes: string[]
}

/** Threshold verdict recomputed from thresholds + fidelity + outcomes (report.build_report). */
export function verdictFacts(report: Report, rows: FidelityRow[], outcomes = outcomeRows(report)): VerdictFacts {
  const notes: string[] = []
  const failures: Failure[] = []
  const perQuantPassed = new Map<string, boolean>()
  const perQuantFailures = new Map<string, Failure[]>()
  const measured = report.noiseFloor.status === 'measured'
  const floor = report.noiseFloor.flipMaxMargin
  const effective = floor === null ? report.thresholds.marginThreshold : Math.max(report.thresholds.marginThreshold, floor)
  const storedEffective = report.fidelity.effectiveMarginThreshold
  if (storedEffective !== null && !close(effective, storedEffective)) {
    notes.push(`fidelity.effectiveMarginThreshold: stored ${storedEffective}, recomputed ${effective}`)
  }
  const suffix = measured ? '_above_floor' : ''
  const strict = report.thresholds.gate === 'strict'
  for (const row of rows) {
    const qf: Failure[] = []
    const labels: (ConfidenceLabel | null)[] = []
    // report.build_report gate_check: a default failure is recorded as before; under the
    // strict gate a check that is not a clear pass (borderline) is a failure too.
    const gateCheck = (metric: string, value: number, threshold: number, ci: Interval | null) => {
      const label = checkConfidence(value, threshold, ci)
      labels.push(label)
      const failedDefault = value > threshold
      if (failedDefault) {
        qf.push({ quant: row.quant, metric, value, threshold })
      } else if (strict && label !== 'clear pass') {
        const failure: Failure = { quant: row.quant, metric, value, threshold, confidence: label }
        if (ci !== null) failure.ci = ci
        qf.push(failure)
      }
    }
    if (report.thresholds.maxKld !== null) {
      gateCheck(`kld${suffix}`, row.gatedKld, report.thresholds.maxKld, row.uncertainty?.kldCi ?? null)
    }
    if (report.thresholds.maxConfidentFlipRate !== null) {
      gateCheck(`confident_flip_rate${suffix}`, row.gatedConfidentFlipRate, report.thresholds.maxConfidentFlipRate, row.uncertainty?.confidentFlipRateCi ?? null)
    }
    row.confidence = worstConfidence(labels)
    perQuantFailures.set(row.quant, qf)
    failures.push(...qf)
  }
  const byQuant = new Map(rows.map((r) => [r.quant, r]))
  for (const outcome of outcomes) {
    const threshold = outcome.regressionThresholdRecomputed
    if (threshold === null) continue
    const { quant, preset, confidenceRecomputed: label } = outcome
    const row = byQuant.get(quant)
    if (row) row.confidence = worstConfidence([row.confidence, label])
    if (outcome.passed) continue
    const value = strict ? outcome.netRegressionRecomputed : outcome.regression
    const failure: Failure = { quant, metric: 'outcome_regressions', preset, value, threshold }
    if (strict) {
      failure.confidence = label ?? 'borderline'
      failure.mcnemarPValue = outcome.mcnemarPValueRecomputed
    }
    failures.push(failure)
    perQuantFailures.get(quant)?.push(failure)
  }
  const passingQuants: string[] = []
  for (const row of rows) {
    const passed = (perQuantFailures.get(row.quant) ?? []).length === 0
    perQuantPassed.set(row.quant, passed)
    if (passed) passingQuants.push(row.quant)
  }
  const passingRows = rows.filter((r) => perQuantPassed.get(r.quant))
  // report.build_report: with any unknown size there is no smallest quant to label
  const anyUnknownSize = rows.some((r) => r.bytes === null)
  let smallest: FidelityRow | null = null
  if (passingRows.length > 0 && !anyUnknownSize) {
    smallest = passingRows.reduce((a, b) => ((b.bytes ?? Infinity) < (a.bytes ?? Infinity) ? b : a))
  }
  // compare with the stored verdict
  const stored = report.verdict
  if (stored.passed !== (passingQuants.length > 0)) {
    notes.push(`verdict.passed: stored ${stored.passed}, recomputed ${passingQuants.length > 0}`)
  }
  if ((stored.smallestQuant ?? null) !== (smallest?.quant ?? null)) {
    notes.push(`verdict.smallestQuant: stored ${stored.smallestQuant}, recomputed ${smallest?.quant ?? null}`)
  }
  if ((stored.smallestQuantBytes ?? null) !== (smallest?.bytes ?? null)) {
    notes.push(`verdict.smallestQuantBytes: stored ${stored.smallestQuantBytes}, recomputed ${smallest?.bytes ?? null}`)
  }
  if (stored.passingQuants.length !== passingQuants.length || stored.passingQuants.some((q, i) => q !== passingQuants[i])) {
    notes.push(`verdict.passingQuants: stored [${stored.passingQuants.join(', ')}], recomputed [${passingQuants.join(', ')}]`)
  }
  const failureKey = (f: Failure) => `${f.quant}|${f.metric}|${f.preset ?? ''}`
  const byKey = new Map<string, Failure[]>()
  for (const f of failures) byKey.set(failureKey(f), [...(byKey.get(failureKey(f)) ?? []), f])
  for (const f of stored.failures) {
    const recomputed = byKey.get(failureKey(f))
    if (recomputed === undefined || !recomputed.some((r) => close(r.value, f.value) && close(r.threshold, f.threshold))) {
      notes.push(`verdict.failures: stored ${failureKey(f)} value ${f.value} threshold ${f.threshold} not recomputed`)
    }
  }
  if (stored.failures.length !== failures.length) {
    notes.push(`verdict.failures: stored ${stored.failures.length}, recomputed ${failures.length}`)
  }
  for (const q of report.fidelity.perQuant) {
    if (q.passed !== (perQuantPassed.get(q.quant) ?? false)) {
      notes.push(`fidelity.${q.quant}.passed: stored ${q.passed}, recomputed ${perQuantPassed.get(q.quant)}`)
    }
  }
  return {
    passed: passingQuants.length > 0,
    smallestQuant: smallest?.quant ?? null,
    smallestQuantBytes: smallest?.bytes ?? null,
    passingQuants,
    failures,
    perQuantPassed,
    notes,
  }
}

export interface OutcomeFacts extends OutcomeRow {
  preset: string
  file: string
  caseCount: number | null
  sha256: string | null
  promptsSha256: string | null
  /** regression / cases */
  regressionRate: number
  identicalRate: number
  /** pass-count delta vs the reference (improvement - regression) */
  passDelta: number
  regressionThresholdRecomputed: number | null
  /** recomputed uncertainty fields: net regressions, exact McNemar p, confidence label */
  netRegressionRecomputed: number
  mcnemarPValueRecomputed: number
  confidenceRecomputed: ConfidenceLabel | null
  notes: string[]
}

/** Per preset/quant outcome rows recomputed and cross-checked with the stored summary. */
export function outcomeRows(report: Report): OutcomeFacts[] {
  const out: OutcomeFacts[] = []
  for (const preset of report.outcomes.presets) {
    const thr = report.thresholds.maxOutcomeRegressions.presets[preset.preset] ?? report.thresholds.maxOutcomeRegressions.default
    for (const row of preset.perQuant) {
      const notes: string[] = []
      const classes = row.unchangedPass + row.unchangedFail + row.regression + row.improvement
      if (classes !== row.cases) {
        notes.push(`${preset.preset}/${row.quant}.outcome classes: sum ${classes} != cases ${row.cases}`)
      }
      if (row.identical > row.cases) {
        notes.push(`${preset.preset}/${row.quant}.identical: ${row.identical} > cases ${row.cases}`)
      }
      if ((row.medianFirstDivergence === null) !== (row.identical === row.cases)) {
        notes.push(`${preset.preset}/${row.quant}.medianFirstDivergence: ${row.medianFirstDivergence === null ? 'null' : row.medianFirstDivergence} but identical ${row.identical} / cases ${row.cases}`)
      }
      if (row.regressionThreshold !== thr) {
        notes.push(`${preset.preset}/${row.quant}.regressionThreshold: stored ${row.regressionThreshold}, recomputed ${thr}`)
      }
      const strict = report.thresholds.gate === 'strict'
      const net = row.regression - row.improvement
      const pValue = mcnemarExactP(row.regression, row.improvement)
      const value = strict ? net : row.regression
      const label = thr === null ? null : outcomeConfidence(value, thr, pValue)
      const passed = thr === null || (strict ? label === 'clear pass' : row.regression <= thr)
      if (row.passed !== passed) {
        notes.push(`${preset.preset}/${row.quant}.passed: stored ${row.passed}, recomputed ${passed}`)
      }
      if (row.netRegression !== null && row.netRegression !== net) {
        notes.push(`${preset.preset}/${row.quant}.netRegression: stored ${row.netRegression}, recomputed ${net}`)
      }
      if (row.mcnemarPValue !== null && !close(row.mcnemarPValue, pValue)) {
        notes.push(`${preset.preset}/${row.quant}.mcnemarPValue: stored ${row.mcnemarPValue}, recomputed ${pValue}`)
      }
      if (row.confidence !== null && row.confidence !== label) {
        notes.push(`${preset.preset}/${row.quant}.confidence: stored ${row.confidence}, recomputed ${label}`)
      }
      if (preset.caseCount !== null && preset.caseCount !== row.cases) {
        notes.push(`${preset.preset}.caseCount: ${preset.caseCount} != ${row.quant} cases ${row.cases}`)
      }
      if (report.fidelity.perQuant.every((q) => q.quant !== row.quant)) {
        notes.push(`${preset.preset}/${row.quant}: not in fidelity.perQuant`)
      }
      out.push({
        ...row,
        // display the recomputed values, never the stored derived fields
        netRegression: net,
        mcnemarPValue: pValue,
        confidence: label,
        passed,
        preset: preset.preset,
        file: preset.file,
        caseCount: preset.caseCount,
        sha256: preset.sha256,
        promptsSha256: preset.promptsSha256,
        regressionRate: row.regression / row.cases,
        identicalRate: row.identical / row.cases,
        passDelta: row.improvement - row.regression,
        regressionThresholdRecomputed: thr,
        netRegressionRecomputed: net,
        mcnemarPValueRecomputed: pValue,
        confidenceRecomputed: label,
        notes,
      })
    }
  }
  return out
}

export interface FlipFact extends FlaggedFlip {
  /** class recomputed from refMargin vs the margin threshold */
  recomputedClass: FlipClass
  classMatches: boolean
  marginThreshold: number
}

export interface FlipFacts {
  flips: FlipFact[]
  /** flagged-sample counts by quant and recomputed class */
  counts: Map<string, Record<FlipClass, number>>
  totals: Map<string, { confident: number; nearTie: number; positions: number }>
  notes: string[]
}

/**
 * Classify the flagged flips (the report's sample: at most 10 confident per run, near-tie
 * examples are dropped by the report builder) from the raw margins, and cross-check the
 * stored class, quants and sample caps against the fidelity totals.
 */
export function flipFacts(report: Report): FlipFacts {
  const notes: string[] = []
  const marginThreshold = report.fidelity.marginThreshold
  if (!close(marginThreshold, report.thresholds.marginThreshold)) {
    notes.push(`fidelity.marginThreshold ${marginThreshold} != thresholds.marginThreshold ${report.thresholds.marginThreshold}`)
  }
  const totals = new Map(report.fidelity.perQuant.map((q) => [q.quant, { confident: q.confidentFlips, nearTie: q.nearTieFlips, positions: q.positions }]))
  const flips: FlipFact[] = report.flagged.confidentFlips.map((f): FlipFact => {
    const recomputedClass = flipClassFor(f.refMargin, marginThreshold)
    const classMatches = f.class === recomputedClass
    if (!classMatches) {
      notes.push(`flagged flip ${f.quant} ${f.promptLabel}@${f.pos}: stored class ${f.class}, recomputed ${recomputedClass} (margin ${f.refMargin} vs threshold ${marginThreshold})`)
    }
    if (!FLIP_CLASSES.includes(f.class as FlipClass)) {
      notes.push(`flagged flip ${f.quant} ${f.promptLabel}@${f.pos}: unknown class ${f.class}`)
    }
    if (!totals.has(f.quant)) notes.push(`flagged flip ${f.quant} ${f.promptLabel}@${f.pos}: quant not in fidelity.perQuant`)
    return { ...f, recomputedClass, classMatches, marginThreshold }
  })
  const counts = new Map<string, Record<FlipClass, number>>()
  for (const quant of report.fidelity.perQuant.map((q) => q.quant)) {
    counts.set(quant, { near_tie: 0, confident: 0 })
  }
  for (const f of flips) {
    const c = counts.get(f.quant)
    if (c) c[f.recomputedClass] += 1
    const t = totals.get(f.quant)
    if (t) {
      if (f.recomputedClass === 'confident' && c && c.confident > t.confident) {
        notes.push(`flagged confident flips for ${f.quant} (${c.confident}) exceed the recorded total ${t.confident}`)
      }
      if (f.recomputedClass === 'near_tie' && c && c.near_tie > t.nearTie) {
        notes.push(`flagged near-tie flips for ${f.quant} (${c.near_tie}) exceed the recorded total ${t.nearTie}`)
      }
    }
  }
  return { flips, counts, totals, notes }
}

export interface QuantCheckFacts {
  report: Report
  rows: FidelityRow[]
  verdict: VerdictFacts
  outcomes: OutcomeFacts[]
  flips: FlipFact[]
  flipCounts: Map<string, Record<FlipClass, number>>
  /** every disagreement between the recomputed numbers and the stored summary */
  notes: string[]
  /** true when the stored summary fully agrees with the recomputation */
  agrees: boolean
}

/** Recompute everything the viewer displays from one report. */
export function recompute(report: Report): QuantCheckFacts {
  const rows = fidelityRows(report)
  const outcomes = outcomeRows(report)
  const verdict = verdictFacts(report, rows, outcomes)
  for (const row of rows) row.passed = verdict.perQuantPassed.get(row.quant) ?? false
  const outcomeNotes = outcomes.flatMap((o) => o.notes)
  const flips = flipFacts(report)
  const notes = [
    ...rows.flatMap((r) => r.notes),
    ...verdict.notes,
    ...outcomeNotes,
    ...flips.notes,
  ]
  return {
    report,
    rows,
    verdict,
    outcomes,
    flips: flips.flips,
    flipCounts: flips.counts,
    notes,
    agrees: notes.length === 0,
  }
}

// ---------------------------------------------------------------- formatting helpers

export const fmtKld = (x: number): string => (Number.isFinite(x) ? (x < 0.001 ? x.toExponential(3) : x.toFixed(5)) : '—')
export const fmtPct = (x: number, digits = 2): string => (Number.isFinite(x) ? `${(100 * x).toFixed(digits)}%` : '—')
export const fmtBytes = (bytes: number | null): string =>
  bytes === null ? '—' : bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${(bytes / 1e6).toFixed(1)} MB`
export const shortSha = (sha: string | null): string => (sha === null ? '—' : `${sha.slice(0, 8)}…`)

import { describe, expect, it } from 'vitest'
import reportJson from '../../../docs/results/quant-check/lfm3-cuda/report.json'
import strictFixture from '../../../test/fixtures/verdict/strict.json'
import {
  ReportError,
  checkConfidence,
  fidelityRows,
  flipClassFor,
  flipFacts,
  fmtBytes,
  fmtKld,
  fmtPct,
  mcnemarExactP,
  mean,
  outcomeConfidence,
  outcomeRows,
  parseReport,
  parseReportText,
  recompute,
  verdictFacts,
  worstConfidence,
  type Report,
} from './quantcheck.ts'

const clone = (): any => structuredClone(reportJson)
const parse = (raw: unknown): Report => parseReport(raw)
const bundled = (): Report => parse(clone())
const noteHas = (notes: readonly string[], needle: string) => notes.some((n) => n.includes(needle))

describe('bundled LFM3 report', () => {
  it('parses and every recomputed number agrees with the stored summary', () => {
    const facts = recompute(bundled())
    expect(facts.notes).toEqual([])
    expect(facts.agrees).toBe(true)
    expect(facts.rows.map((r) => r.quant)).toEqual(['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M'])
    expect(facts.report.fidelity.positions).toBe(1024)
  })

  it('recomputes agreement, KLD and flips per quant', () => {
    const rows = recompute(bundled()).rows
    const q8 = rows[0]!
    expect(q8.kldMean).toBeCloseTo(0.0013161925853908973, 12)
    expect(q8.agree).toBe(1010)
    expect(q8.total).toBe(1024)
    expect(q8.top1Rate).toBeCloseTo(1010 / 1024, 12)
    expect(q8.confidentFlips).toBe(0)
    expect(q8.nearTieFlips).toBe(14)
    expect(q8.flipsTotal).toBe(14)
    const q3 = rows[4]!
    expect(q3.kldMean).toBeCloseTo(0.11255175559454339, 12)
    expect(q3.agree).toBe(908)
    expect(q3.confidentFlips + q3.nearTieFlips).toBe(q3.flipsTotal)
    expect(q3.confidentFlipRate).toBeCloseTo(42 / 1024, 12)
    expect(q3.passed).toBe(false)
  })

  it('recomputes the above-floor values the measured noise floor gates', () => {
    const facts = recompute(bundled())
    const floor = facts.report.noiseFloor
    expect(floor.status).toBe('measured')
    expect(floor.kldMeanMax).toBeCloseTo(5.063035165919415e-5, 15)
    expect(floor.flipMaxMargin).toBeCloseTo(0.01528358459, 12)
    for (const r of facts.rows) {
      expect(r.kldMeanAboveFloor).toBeCloseTo(Math.max(0, r.kldMean - floor.kldMeanMax!), 15)
      expect(r.confidentFlipRateAboveFloor).toBeCloseTo(r.flipsAboveFloor! / r.positions, 15)
      expect(r.gatedKld).toBe(r.kldMeanAboveFloor)
      expect(r.gatedConfidentFlipRate).toBe(r.confidentFlipRateAboveFloor)
    }
    expect(facts.rows.map((r) => r.flipsAboveFloor)).toEqual([0, 2, 3, 7, 42])
    expect(facts.rows[3]!.kldMeanAboveFloor).toBeCloseTo(0.03503191495782005, 15)
  })

  it('recomputes the threshold verdict and the smallest passing quant', () => {
    const facts = recompute(bundled())
    expect(facts.verdict.passed).toBe(true)
    expect(facts.verdict.passingQuants).toEqual(['Q8_0', 'Q6_K', 'Q5_K_M'])
    expect(facts.verdict.smallestQuant).toBe('Q5_K_M')
    expect(facts.verdict.smallestQuantBytes).toBe(1258663200)
    expect(facts.verdict.failures).toHaveLength(6)
    const keys = facts.verdict.failures.map((f) => `${f.quant}:${f.metric}:${f.preset ?? ''}`)
    expect(keys).toContain('Q4_K_M:kld_above_floor:')
    expect(keys).toContain('Q4_K_M:confident_flip_rate_above_floor:')
    expect(keys).toContain('Q4_K_M:outcome_regressions:qa-exact')
    expect(keys).toContain('Q3_K_M:kld_above_floor:')
    expect(keys).toContain('Q3_K_M:confident_flip_rate_above_floor:')
    expect(keys).toContain('Q3_K_M:outcome_regressions:tool-calls')
  })

  it('recomputes outcome deltas and threshold verdicts per preset', () => {
    const outcomes = outcomeRows(bundled())
    expect(outcomes).toHaveLength(15)
    for (const o of outcomes) {
      expect(o.notes).toEqual([])
      expect(o.unchangedPass + o.unchangedFail + o.regression + o.improvement).toBe(o.cases)
      expect(o.medianFirstDivergence === null).toBe(o.identical === o.cases)
      expect(o.regressionThresholdRecomputed).toBe(o.regressionThreshold)
      expect(o.passDelta).toBe(o.improvement - o.regression)
    }
    const qa = outcomes.filter((o) => o.preset === 'qa-exact')
    expect(qa.find((o) => o.quant === 'Q4_K_M')!.regressionThreshold).toBe(8)
    expect(qa.find((o) => o.quant === 'Q4_K_M')!.passed).toBe(false)
    expect(outcomes.filter((o) => o.preset === 'json-extract').every((o) => o.regression === 0 && o.passed)).toBe(true)
  })

  it('classifies the flagged flips from the raw margins', () => {
    const facts = recompute(bundled())
    expect(facts.flips.length).toBe(10)
    expect(facts.flips.every((f) => f.classMatches)).toBe(true)
    expect(facts.flips.every((f) => f.recomputedClass === 'confident')).toBe(true)
    expect(facts.flips.every((f) => f.refMargin >= facts.report.fidelity.marginThreshold)).toBe(true)
    expect(facts.flips.every((f) => (f.refText ?? '').length > 0 && (f.quantText ?? '').length > 0)).toBe(true)
    expect(facts.flipCounts.get('Q3_K_M')!.confident).toBe(7)
    expect(facts.flips.every((f) => f.refMargin > facts.report.fidelity.effectiveMarginThreshold!)).toBe(true)
    expect(facts.flipCounts.get('Q8_0')).toEqual({ near_tie: 0, confident: 0 })
  })
})

describe('mismatch detection', () => {
  it('flags a changed stored kldMean', () => {
    const raw = clone()
    raw.fidelity.perQuant[0].kldMean += 0.001
    const facts = recompute(parse(raw))
    expect(facts.agrees).toBe(false)
    expect(noteHas(facts.rows[0]!.notes, 'kldMean')).toBe(true)
  })

  it('recomputes kldMean from kldByVariant, not from the stored mean', () => {
    const raw = clone()
    raw.fidelity.perQuant[1].kldByVariant = [0.01, 0.03]
    raw.run.variants = ['plain', 'chat']
    raw.fidelity.perQuant[1].confidentFlipRateByVariant = [0.001, 0.003]
    raw.fidelity.perQuant[0].kldByVariant = [0.001, 0.001]
    raw.fidelity.perQuant[0].confidentFlipRateByVariant = [0, 0]
    const rows = fidelityRows(parse(raw))
    expect(rows[1]!.kldMean).toBeCloseTo(0.02, 12)
    expect(rows[1]!.confidentFlipRate).toBeCloseTo(0.002, 12)
  })

  it('flags a broken flip total and a broken agreement count', () => {
    const raw = clone()
    raw.fidelity.perQuant[2].flipsTotal = 1
    raw.fidelity.perQuant[2].top1Agreement.agree = 1
    const facts = recompute(parse(raw))
    expect(noteHas(facts.notes, 'flipsTotal')).toBe(true)
    expect(noteHas(facts.notes, 'top1Agreement.agree')).toBe(true)
  })

  it('flags a changed stored verdict and a changed passing list', () => {
    const raw = clone()
    raw.verdict.smallestQuant = 'Q3_K_M'
    raw.verdict.passingQuants = ['Q8_0']
    raw.verdict.passed = false
    const facts = recompute(parse(raw))
    expect(noteHas(facts.verdict.notes, 'smallestQuant')).toBe(true)
    expect(noteHas(facts.verdict.notes, 'passingQuants')).toBe(true)
    expect(noteHas(facts.verdict.notes, 'verdict.passed')).toBe(true)
    // the recomputed verdict still passes
    expect(facts.verdict.passed).toBe(true)
  })

  it('recomputes the verdict when a quant outcome regresses past its limit', () => {
    const raw = clone()
    raw.outcomes.presets[1].perQuant[0].regression = 1 // json-extract, limit 0
    const report = parse(raw)
    const facts = recompute(report)
    expect(facts.verdict.perQuantPassed.get('Q8_0')).toBe(false)
    expect(facts.verdict.passingQuants).toEqual(['Q6_K', 'Q5_K_M'])
    expect(facts.verdict.smallestQuant).toBe('Q5_K_M')
    expect(noteHas(facts.notes, 'Q8_0.passed')).toBe(true)
    expect(noteHas(facts.notes, 'json-extract/Q8_0.passed')).toBe(true)
    expect(noteHas(facts.notes, 'outcome classes')).toBe(true)
    expect(noteHas(facts.verdict.notes, 'verdict.failures: stored 6, recomputed 7')).toBe(true)
  })

  it('flags a stored flip class that disagrees with its margin', () => {
    const raw = clone()
    raw.flagged.confidentFlips[0].class = 'near_tie'
    raw.flagged.confidentFlips[1].refMargin = 0.5
    const facts = recompute(parse(raw))
    expect(facts.flips[0]!.classMatches).toBe(false)
    expect(facts.flips[1]!.recomputedClass).toBe('near_tie')
    expect(facts.flips[1]!.classMatches).toBe(false)
    expect(noteHas(facts.notes, 'stored class')).toBe(true)
  })

  it('flags flagged flips that exceed the recorded per-quant totals', () => {
    const raw = clone()
    raw.fidelity.perQuant[4].confidentFlips = 2
    const facts = flipFacts(parse(raw))
    expect(noteHas(facts.notes, 'exceed the recorded total')).toBe(true)
  })

  it('flags changed above-floor values and an above-floor count beyond the confident flips', () => {
    const raw = clone()
    raw.fidelity.perQuant[3].kldMeanAboveFloor += 0.001
    raw.fidelity.perQuant[4].flipsAboveFloor = 43
    raw.fidelity.effectiveMarginThreshold = 0.5
    const facts = recompute(parse(raw))
    expect(noteHas(facts.notes, 'Q4_K_M.kldMeanAboveFloor')).toBe(true)
    expect(noteHas(facts.notes, 'Q3_K_M.confidentFlipRateAboveFloor')).toBe(true)
    expect(noteHas(facts.notes, 'Q3_K_M.flipsAboveFloor: 43 > confident flips 42')).toBe(true)
    expect(noteHas(facts.notes, 'effectiveMarginThreshold')).toBe(true)
  })

  it('gates the raw values when the floor is not measured', () => {
    const raw = clone()
    raw.noiseFloor = { status: 'not measured', note: null }
    for (const q of raw.fidelity.perQuant) {
      delete q.kldMeanAboveFloor
      delete q.flipsAboveFloor
      delete q.confidentFlipRateAboveFloor
    }
    raw.fidelity.effectiveMarginThreshold = raw.thresholds.marginThreshold
    const facts = recompute(parse(raw))
    expect(facts.rows.every((r) => r.gatedKld === r.kldMean && r.kldMeanAboveFloor === null)).toBe(true)
    expect(facts.verdict.failures.map((f) => f.metric)).toContain('kld')
    expect(noteHas(facts.notes, 'kld_above_floor| value')).toBe(true) // stored above-floor failures differ
  })

  it('flags a stored outcome row that disagrees with its classes', () => {
    const raw = clone()
    raw.outcomes.presets[0].perQuant[0].unchangedPass = 1
    raw.outcomes.presets[0].perQuant[0].medianFirstDivergence = null
    raw.outcomes.presets[0].perQuant[0].passed = false
    const facts = recompute(parse(raw))
    expect(noteHas(facts.notes, 'outcome classes')).toBe(true)
    expect(noteHas(facts.notes, 'medianFirstDivergence')).toBe(true)
    expect(noteHas(facts.notes, 'Q8_0.passed')).toBe(true)
  })
})

describe('fail closed', () => {
  it('rejects a wrong format', () => {
    const raw = clone()
    raw.format = 'quantcheck-report/2'
    expect(() => parse(raw)).toThrow(ReportError)
    expect(() => parse(raw)).toThrow(/quantcheck-report\/1/)
  })

  it('rejects a missing field, a bad type and a non-finite number', () => {
    const missing = clone()
    delete missing.fidelity.perQuant
    expect(() => parse(missing)).toThrow(/perQuant/)
    const badType = clone()
    badType.verdict.passed = 'yes'
    expect(() => parse(badType)).toThrow(/verdict.passed/)
    const nan = clone()
    nan.fidelity.perQuant[0].kldMean = null
    expect(() => parse(nan)).toThrow(/kldMean/)
  })

  it('rejects a negative reference margin and a report without thresholds', () => {
    const negative = clone()
    negative.flagged.confidentFlips[0].refMargin = -1
    expect(() => parse(negative)).toThrow(/refMargin/)
    const noThr = clone()
    noThr.thresholds.maxKld = null
    noThr.thresholds.maxConfidentFlipRate = null
    noThr.thresholds.maxOutcomeRegressions = { default: null, presets: {} }
    expect(() => parse(noThr)).toThrow(/no max_\* threshold/)
  })

  it('rejects a measured floor without above-floor values and an unknown floor status', () => {
    const missing = clone()
    delete missing.fidelity.perQuant[2].flipsAboveFloor
    expect(() => parse(missing)).toThrow(/perQuant\[2\]: measured noise floor but no above-floor values/)
    const noMax = clone()
    delete noMax.noiseFloor.kldMeanMax
    expect(() => parse(noMax)).toThrow(/noiseFloor.kldMeanMax/)
    const status = clone()
    status.noiseFloor.status = 'guessed'
    expect(() => parse(status)).toThrow(/noiseFloor.status/)
    const stray = clone()
    stray.noiseFloor = { status: 'not measured', note: null }
    expect(() => parse(stray)).toThrow(/above-floor values without a measured noise floor/)
  })

  it('rejects invalid JSON text', () => {
    expect(() => parseReportText('{not json')).toThrow(ReportError)
    expect(() => parseReportText('{"format":"other"}')).toThrow(/quantcheck-report\/1/)
  })
})

describe('verdict rules on a small synthetic report', () => {
  const base = (): any => ({
    format: 'quantcheck-report/1',
    createdUtc: '2026-01-01T00:00:00Z',
    model: 'M',
    repo: 'R',
    revision: 'rev',
    run: { backend: 'CPU', threads: 4, n_gpu_layers: 0, device: 'cpu', gpu: null, driver: null, llamaCommit: 'abc', buildFlags: {}, variants: ['plain'] },
    thresholds: { source: 't', marginThreshold: Math.LN2, maxKld: 0.05, maxConfidentFlipRate: 0.01, maxOutcomeRegressions: { default: 0, presets: { 'qa-exact': 2 } } },
    fidelity: {
      positions: 100,
      k: 8,
      marginThreshold: Math.LN2,
      kldMethod: 'm',
      perQuant: [
        quant('BIG', 300, 0.04, 0.01, 1, 0, 99),
        quant('SMALL', 100, 0.05, 0.0, 0, 0, 100),
        quant('BAD', 50, 0.06, 0.02, 2, 0, 98),
      ],
    },
    outcomes: {
      presets: [
        {
          preset: 'qa-exact',
          file: 'workloads/qa-exact.jsonl',
          caseCount: 10,
          sha256: 's',
          promptsSha256: 'p',
          perQuant: [
            { quant: 'BIG', cases: 10, unchangedPass: 8, unchangedFail: 0, regression: 2, improvement: 0, identical: 8, medianFirstDivergence: 1, regressionThreshold: 2, passed: true },
            { quant: 'SMALL', cases: 10, unchangedPass: 10, unchangedFail: 0, regression: 0, improvement: 0, identical: 10, medianFirstDivergence: null, regressionThreshold: 2, passed: true },
            { quant: 'BAD', cases: 10, unchangedPass: 7, unchangedFail: 0, regression: 3, improvement: 0, identical: 7, medianFirstDivergence: 0, regressionThreshold: 2, passed: false },
          ],
        },
      ],
    },
    noiseFloor: { status: 'not measured', note: null },
    flagged: { confidentFlips: [], regressions: [] },
    verdict: {
      passed: true,
      smallestQuant: 'SMALL',
      smallestQuantBytes: 100,
      passingQuants: ['BIG', 'SMALL'],
      failures: [{ quant: 'BAD', metric: 'kld', value: 0.06, threshold: 0.05 }],
    },
  })
  const quant = (name: string, bytes: number, kld: number, rate: number, conf: number, near: number, agree: number): any => ({
    quant: name,
    bytes,
    sha256: null,
    positions: 100,
    k: 8,
    kldMean: kld,
    kldByVariant: [kld],
    confidentFlipRate: rate,
    confidentFlipRateByVariant: [rate],
    top1Agreement: { agree, total: 100, rate: agree / 100 },
    confidentFlips: conf,
    nearTieFlips: near,
    flipsTotal: conf + near,
    engine: null,
    failures: [],
    passed: true,
  })

  it('passes at the threshold boundary and picks the smallest passing quant by bytes', () => {
    const report = parse(base())
    const facts = recompute(report)
    // BAD is actually missing its flip-rate failure in the stored verdict
    expect(facts.verdict.passingQuants).toEqual(['BIG', 'SMALL'])
    expect(facts.verdict.smallestQuant).toBe('SMALL')
    expect(facts.verdict.failures.map((f) => f.metric)).toEqual(['kld', 'confident_flip_rate', 'outcome_regressions'])
    expect(noteHas(facts.notes, 'verdict.failures: stored 1, recomputed 3')).toBe(true)
    // SMALL sits exactly on maxKld and still passes
    expect(facts.verdict.perQuantPassed.get('SMALL')).toBe(true)
  })

  it('fails the gate when nothing passes and breaks byte ties by quant order', () => {
    const raw = base()
    raw.thresholds.maxKld = 0.001
    const report = parse(raw)
    const rows = fidelityRows(report)
    const v = verdictFacts(report, rows)
    expect(v.passed).toBe(false)
    expect(v.smallestQuant).toBeNull()
    expect(v.passingQuants).toEqual([])

    const tied = base()
    tied.fidelity.perQuant[0].bytes = 100
    const rows2 = fidelityRows(parse(tied))
    const v2 = verdictFacts(parse(tied), rows2)
    expect(v2.smallestQuant).toBe('BIG')
  })

  it('does not label a smallest quant when any size is unknown', () => {
    const raw = base()
    raw.fidelity.perQuant[0].bytes = null          // BIG: passing but unsized
    const report = parse(raw)
    const v = verdictFacts(report, fidelityRows(report))
    expect(v.passingQuants).toEqual(['BIG', 'SMALL'])
    expect(v.smallestQuant).toBeNull()
    expect(v.smallestQuantBytes).toBeNull()
    expect(noteHas(v.notes, 'verdict.smallestQuant')).toBe(true)
  })
})

describe('helpers', () => {
  it('classifies margins at the boundary like quantcheck.metrics', () => {
    expect(flipClassFor(Math.LN2 - 1e-9, Math.LN2)).toBe('near_tie')
    expect(flipClassFor(Math.LN2, Math.LN2)).toBe('confident')
    expect(flipClassFor(4.65, Math.LN2)).toBe('confident')
    expect(flipClassFor(0, Math.LN2)).toBe('near_tie')
  })

  it('formats numbers and bytes', () => {
    expect(mean([1, 2, 3])).toBe(2)
    expect(Number.isNaN(mean([]))).toBe(true)
    expect(fmtKld(0.112558)).toBe('0.11256')
    expect(fmtKld(0.0001234)).toBe('1.234e-4')
    expect(fmtPct(0.0068359375)).toBe('0.68%')
    expect(fmtBytes(1258663200)).toBe('1.26 GB')
    expect(fmtBytes(null)).toBe('—')
  })
})

describe('uncertainty and strict gate', () => {
  it('agrees with quantcheck.report on the shared strict fixture', () => {
    const report = parseReport(structuredClone(strictFixture.report))
    expect(report.thresholds.gate).toBe('strict')
    expect(report.verdict.gate).toBe('strict')
    const facts = recompute(report)
    expect(facts.notes).toEqual([])
    expect(facts.verdict.passed).toBe(strictFixture.report.verdict.passed)
    expect(facts.verdict.passingQuants).toEqual(strictFixture.report.verdict.passingQuants)
    expect(facts.verdict.smallestQuant).toBe(strictFixture.report.verdict.smallestQuant)
    expect(facts.verdict.failures).toEqual(strictFixture.report.verdict.failures)
    const q4 = facts.rows.find((r) => r.quant === 'Q4_K_M')!
    expect(q4.confidence).toBe('borderline')
    expect(q4.uncertainty?.kldCi?.high).toBeGreaterThan(0.02)
    expect(q4.uncertainty?.kldCi?.low).toBeLessThan(0.02)
    expect(facts.rows.find((r) => r.quant === 'Q8_0')!.confidence).toBe('clear pass')
  })

  it('keeps the default gate: point values decide, outcomes use regressions', () => {
    const raw: any = structuredClone(strictFixture.report)
    raw.thresholds.gate = 'default'
    raw.verdict.gate = 'default'
    const report = parseReport(raw)
    const rows = fidelityRows(report)
    const v = verdictFacts(report, rows)
    expect(v.passingQuants).toEqual(['Q8_0', 'Q4_K_M'])
    expect(v.smallestQuant).toBe('Q4_K_M')
    const q3 = v.failures.filter((f) => f.quant === 'Q3_K_M')
    expect(q3.map((f) => `${f.metric}:${f.preset ?? ''}:${f.value}`)).toEqual([
      'kld::0.03',
      'outcome_regressions:qa:5',
    ])
  })

  it('recomputes exact one-sided McNemar p-values', () => {
    expect(mcnemarExactP(0, 0)).toBe(1)
    expect(mcnemarExactP(0, 5)).toBe(1)
    expect(mcnemarExactP(5, 0)).toBeCloseTo(1 / 32, 14)
    expect(mcnemarExactP(3, 3)).toBeCloseTo(42 / 64, 14)
    expect(mcnemarExactP(8, 1)).toBeCloseTo(10 / 512, 14)
    expect(mcnemarExactP(1, 3)).toBeCloseTo(15 / 16, 14)
    expect(mcnemarExactP(30, 10)).toBeCloseTo(0.0011107168866, 8)
  })

  it('labels checks from the interval bounds like quantcheck.metrics', () => {
    expect(checkConfidence(0.002, 0.005, { low: 0.001, high: 0.004 })).toBe('clear pass')
    expect(checkConfidence(0.035, 0.005, { low: 0.03, high: 0.04 })).toBe('clear fail')
    expect(checkConfidence(0.02, 0.02, { low: 0.015, high: 0.025 })).toBe('borderline')
    expect(checkConfidence(0.001, 0.005, null)).toBe('borderline')
    expect(checkConfidence(0.005, 0.005, { low: 0.004, high: 0.005 })).toBe('borderline')
    expect(worstConfidence(['clear pass', 'borderline'])).toBe('borderline')
    expect(worstConfidence(['borderline', 'clear fail', 'clear pass'])).toBe('clear fail')
    expect(worstConfidence([])).toBeNull()
    expect(outcomeConfidence(5, 2, 1)).toBe('clear fail')
    expect(outcomeConfidence(0, 2, 1)).toBe('clear pass')
    expect(outcomeConfidence(7, 7, 0.0195)).toBe('borderline')
    expect(outcomeConfidence(7, 7, 0.109)).toBe('clear pass')
  })

  it('accepts old reports without the new optional fields', () => {
    const raw = clone()
    expect(raw.fidelity.perQuant[0].uncertainty).toBeUndefined()
    const report = parse(raw)
    expect(report.thresholds.gate).toBe('default')
    expect(report.fidelity.perQuant.every((q) => q.uncertainty === null)).toBe(true)
    const facts = recompute(report)
    expect(facts.notes).toEqual([])
    expect(facts.rows.every((r) => r.confidence === 'clear pass' || r.confidence === 'borderline' || r.confidence === 'clear fail')).toBe(true)
  })

  it('parses strict outcome failures with their McNemar p-value', () => {
    const raw: any = structuredClone(strictFixture.report)
    const q3 = raw.outcomes.presets[0].perQuant.find((r: any) => r.quant === 'Q3_K_M')
    Object.assign(q3, {
      unchangedFail: 5,
      improvement: 0,
      netRegression: 5,
      mcnemarPValue: 1 / 32,
      confidence: 'clear fail',
      passed: false,
    })
    raw.verdict.failures.push({
      quant: 'Q3_K_M',
      metric: 'outcome_regressions',
      preset: 'qa',
      value: 5,
      threshold: 2,
      confidence: 'clear fail',
      mcnemarPValue: 1 / 32,
    })
    const report = parseReport(raw)
    const stored = report.verdict.failures.find((f) => f.metric === 'outcome_regressions')
    expect(stored?.mcnemarPValue).toBeCloseTo(1 / 32, 14)
    const facts = recompute(report)
    expect(facts.notes).toEqual([])
    expect(facts.verdict.failures).toEqual(report.verdict.failures)
    const bad = structuredClone(raw)
    bad.verdict.failures[bad.verdict.failures.length - 1].mcnemarPValue = 2
    expect(() => parseReport(bad)).toThrow(/probability/)
  })

  it('fails closed on a malformed interval or gate mode', () => {
    const badInterval = structuredClone(strictFixture.report) as any
    badInterval.fidelity.perQuant[0].uncertainty.kldCi = { low: 0.03, high: 0.01 }
    expect(() => parse(badInterval)).toThrow(/low/)
    const badGate = structuredClone(strictFixture.report) as any
    badGate.thresholds.gate = 'loose'
    expect(() => parse(badGate)).toThrow(/gate/)
  })
})

describe('outcome rows recomputed from raw counts', () => {
  const strictRaw = (): any => structuredClone(strictFixture.report)

  it('ignores stale net/p: 5 regressions, 0 improvements fails strict with limit 2', () => {
    const raw = strictRaw()
    const q4 = raw.outcomes.presets[0].perQuant.find((r: any) => r.quant === 'Q4_K_M')
    Object.assign(q4, {
      unchangedPass: 5,
      unchangedFail: 0,
      regression: 5,
      improvement: 0,
      netRegression: 0, // stale
      mcnemarPValue: 1, // stale
      confidence: 'clear pass',
      passed: true,
    })
    const report = parse(raw)
    const rows = fidelityRows(report)
    const v = verdictFacts(report, rows)
    expect(v.perQuantPassed.get('Q4_K_M')).toBe(false)
    const f = v.failures.find((x) => x.quant === 'Q4_K_M' && x.metric === 'outcome_regressions')
    expect(f).toBeDefined()
    expect(f!.value).toBe(5)
    expect(f!.threshold).toBe(2)
    expect(f!.confidence).toBe('clear fail')
    expect(f!.mcnemarPValue).toBeCloseTo(1 / 32, 14)
    const row = outcomeRows(report).find((o) => o.preset === 'qa' && o.quant === 'Q4_K_M')!
    expect(row.netRegressionRecomputed).toBe(5)
    expect(row.mcnemarPValueRecomputed).toBeCloseTo(1 / 32, 14)
    expect(row.netRegression).toBe(5) // displayed recomputed, not stored 0
    expect(row.mcnemarPValue).toBeCloseTo(1 / 32, 14)
    expect(row.passed).toBe(false) // displayed recomputed, not stored true
    expect(noteHas(row.notes, 'netRegression')).toBe(true)
    expect(noteHas(row.notes, 'mcnemarPValue')).toBe(true)
    expect(noteHas(row.notes, 'Q4_K_M.passed')).toBe(true)
    expect(rows.find((r) => r.quant === 'Q4_K_M')!.confidence).toBe('clear fail')
  })

  it('ignores a stale p-value when net passes (p-only stale)', () => {
    const raw = strictRaw()
    const q4 = raw.outcomes.presets[0].perQuant.find((r: any) => r.quant === 'Q4_K_M')
    Object.assign(q4, { netRegression: 0, mcnemarPValue: 0.01, confidence: 'borderline', passed: false })
    const report = parse(raw)
    const v = verdictFacts(report, fidelityRows(report))
    expect(v.failures.some((f) => f.quant === 'Q4_K_M' && f.metric === 'outcome_regressions')).toBe(false)
    const row = outcomeRows(report).find((o) => o.preset === 'qa' && o.quant === 'Q4_K_M')!
    expect(row.mcnemarPValueRecomputed).toBe(1)
    expect(row.confidenceRecomputed).toBe('clear pass')
    expect(row.passed).toBe(true)
    expect(row.confidence).toBe('clear pass')
    expect(noteHas(row.notes, 'mcnemarPValue')).toBe(true)
    expect(noteHas(row.notes, 'confidence')).toBe(true)
    expect(noteHas(row.notes, 'passed')).toBe(true)
  })

  it('reflects a borderline outcome in overall confidence under the strict gate', () => {
    const raw = strictRaw()
    raw.thresholds.maxOutcomeRegressions.default = 5
    const q4 = raw.outcomes.presets[0].perQuant.find((r: any) => r.quant === 'Q4_K_M')
    Object.assign(q4, {
      unchangedPass: 5,
      regression: 5,
      improvement: 0,
      netRegression: 5,
      mcnemarPValue: 1 / 32,
      regressionThreshold: 5,
      confidence: 'borderline',
      passed: false,
    })
    const report = parse(raw)
    const rows = fidelityRows(report)
    const v = verdictFacts(report, rows)
    expect(v.perQuantPassed.get('Q4_K_M')).toBe(false)
    const f = v.failures.find((x) => x.quant === 'Q4_K_M' && x.metric === 'outcome_regressions')!
    expect(f.value).toBe(5)
    expect(f.confidence).toBe('borderline')
    expect(rows.find((r) => r.quant === 'Q4_K_M')!.confidence).toBe('borderline')
  })
})

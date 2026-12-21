import { FidelityCurve } from './FidelityCurve.tsx'
import {
  MCNEMAR_ALPHA,
  fmtBytes,
  fmtKld,
  fmtPct,
  type Failure,
  type FidelityRow,
  type Interval,
  type QuantCheckFacts,
} from '../lib/quantcheck.ts'

const fmtCi = (ci: Interval | null | undefined, format = fmtKld): string =>
  ci ? `[${format(ci.low)}, ${format(ci.high)}]` : '—'

/** Why a recomputed failure failed: a point value over the limit, or a strict borderline check. */
function failureReason(f: Failure): string {
  if (f.value > f.threshold) {
    return `value ${f.value} > threshold ${f.threshold}${f.confidence ? ` (${f.confidence})` : ''}`
  }
  if (f.mcnemarPValue !== undefined) {
    return `value ${f.value} ≤ threshold ${f.threshold}, ${f.confidence ?? 'borderline'} (McNemar p = ${f.mcnemarPValue.toFixed(4)} ≤ ${MCNEMAR_ALPHA})`
  }
  if (f.ci) {
    return `value ${f.value} ≤ threshold ${f.threshold}, ${f.confidence ?? 'borderline'} (95% CI [${fmtKld(f.ci.low)}, ${fmtKld(f.ci.high)}] must be strictly below ${f.threshold})`
  }
  return `value ${f.value} ≤ threshold ${f.threshold}, ${f.confidence ?? 'borderline'} (missing CI)`
}

const Mismatch = ({ notes }: { notes: readonly string[] }) =>
  notes.length === 0 ? null : (
    <ul className="qc-checks">
      {notes.map((n) => (
        <li key={n} className="bad">
          <span className="gg-mark" aria-hidden="true">✗</span> {n}
        </li>
      ))}
    </ul>
  )

const agrees = (row: FidelityRow) => row.notes.length === 0

/** Fidelity curve + threshold verdict per quant, recomputed from the report. */
export function FidelityTab({ facts }: { facts: QuantCheckFacts }) {
  const { report, rows, verdict } = facts
  const thr = report.thresholds
  const floor = report.noiseFloor
  return (
    <div className="gg">
      <div className="stat-grid gg-stats">
        <div className="stat">
          <div className="k">verdict (recomputed)</div>
          <div className={`v ${verdict.passed ? 'ok' : 'bad'}`}>{verdict.passed ? 'PASS' : 'FAIL'}</div>
          <div className="sub">{verdict.passingQuants.length} of {rows.length} quants pass</div>
        </div>
        <div className="stat">
          <div className="k">smallest passing quant</div>
          <div className="v accent">{verdict.smallestQuant ?? '—'}</div>
          <div className="sub">{fmtBytes(verdict.smallestQuantBytes)}</div>
        </div>
        <div className="stat">
          <div className="k">positions × top-k</div>
          <div className="v">{report.fidelity.positions}</div>
          <div className="sub">k = {report.fidelity.k}, variants: {report.run.variants.join(', ')}</div>
        </div>
        <div className="stat">
          <div className="k">thresholds</div>
          <div className="v" style={{ fontSize: 15 }}>
            KLD ≤ {fmtKld(thr.maxKld ?? NaN)}
          </div>
          <div className="sub">
            gate: <b>{thr.gate}</b> · conf. flips ≤ {fmtPct(thr.maxConfidentFlipRate ?? NaN)}, {thr.gate === 'strict' ? 'net regressions' : 'regressions'} ≤ preset limits
            {floor.kldMeanMax !== null ? ', gated above the measured noise floor' : ''}
          </div>
        </div>
      </div>

      <div className="card">
        <h3>Fidelity curve per quant</h3>
        <div className="table-scroll">
          <FidelityCurve rows={rows} thresholds={thr} />
        </div>
        <p className="hint">
          Bars are the recomputed mean KLD (lower bound from top-{report.fidelity.k}, log scale) and the confident
          flip rate per quant; red bars fail a threshold. Hover a bar for the raw counts.
        </p>
      </div>

      <div className="card">
        <h3>Threshold verdict per quant</h3>
        <div className="table-scroll">
          <table className="t">
            <thead>
              <tr>
                <th>quant</th>
                <th className="num">GGUF</th>
                <th className="num">mean KLD</th>
                <th className="num">KLD 95% CI</th>
                <th className="num">conf. flip rate</th>
                <th className="num">flip rate 95% CI</th>
                <th className="num">near-tie rate</th>
                <th className="num">top-1 agreement</th>
                <th className="num">flips conf / near</th>
                <th>verdict</th>
                <th>confidence</th>
                <th>summary agrees</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.quant} className={r.passed ? 'hl-ok' : 'hl-bad'}>
                  <td className="mono">{r.quant}</td>
                  <td className="num">{fmtBytes(r.bytes)}</td>
                  <td className="num" style={{ color: thr.maxKld !== null && r.gatedKld > thr.maxKld ? 'var(--bad)' : undefined }}>
                    {fmtKld(r.kldMean)}
                    {r.kldMeanAboveFloor !== null && <div className="sub">above floor {fmtKld(r.kldMeanAboveFloor)}</div>}
                  </td>
                  <td className="num">{fmtCi(r.uncertainty?.kldCi)}</td>
                  <td className="num" style={{ color: thr.maxConfidentFlipRate !== null && r.gatedConfidentFlipRate > thr.maxConfidentFlipRate ? 'var(--bad)' : undefined }}>
                    {fmtPct(r.confidentFlipRate)}
                    {r.confidentFlipRateAboveFloor !== null && (
                      <div className="sub">above floor {fmtPct(r.confidentFlipRateAboveFloor)}</div>
                    )}
                  </td>
                  <td className="num">{fmtCi(r.uncertainty?.confidentFlipRateCi, fmtPct)}</td>
                  <td className="num">{fmtPct(r.nearTieRate)}</td>
                  <td className="num">
                    {r.agree}/{r.total} ({fmtPct(r.top1Rate, 1)})
                  </td>
                  <td className="num">
                    {r.confidentFlips} / {r.nearTieFlips}
                  </td>
                  <td>
                    <span className={`chip ${r.passed ? 'ok' : 'bad'}`}>{r.passed ? 'pass' : 'fail'}</span>
                  </td>
                  <td>
                    <span className={`chip ${r.confidence === 'clear pass' ? 'ok' : r.confidence === 'clear fail' ? 'bad' : ''}`}>
                      {r.confidence ?? '—'}
                    </span>
                  </td>
                  <td>
                    <span className={`chip ${agrees(r) ? 'ok' : 'bad'}`}>
                      {agrees(r) ? '✓ recomputed = stored' : `${r.notes.length} mismatch`}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {verdict.failures.length > 0 && <div className="qc-sub">recomputed failures</div>}
        <Mismatch notes={verdict.notes} />
        <ul className="qc-checks plain">
          {verdict.failures.map((f) => (
            <li key={`${f.quant}|${f.metric}|${f.preset ?? ''}`}>
              <b>{f.quant}</b> fails {f.metric}
              {f.preset ? ` on ${f.preset}` : ''}: {failureReason(f)}
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

import { fmtKld, fmtPct, type FidelityRow, type Thresholds } from '../lib/quantcheck.ts'

interface Props {
  rows: FidelityRow[]
  thresholds: Thresholds
}

/** Inline SVG fidelity curve: mean KLD per quant on a log scale (left) and the confident
 * flip rate (right), with the configured threshold lines. Recomputed in the browser. */
export function FidelityCurve({ rows, thresholds }: Props) {
  const n = rows.length
  if (n === 0) return null
  const left = 52
  const right = 12
  const top = 16
  const bottom = 34
  const plotW = 296
  const plotH = 150
  const panelW = left + plotW + right
  const panelH = top + plotH + bottom

  const x = (i: number) => left + ((i + 0.5) * plotW) / n
  const barW = Math.min(38, (plotW / n) * 0.55)

  const klds = rows.map((r) => r.kldMean).filter((v) => Number.isFinite(v) && v > 0)
  const kldLo = Math.max(1e-7, Math.min(...klds, thresholds.maxKld ?? Number.POSITIVE_INFINITY) / 2)
  const kldHi = Math.max(...klds, thresholds.maxKld ?? 0) * 2 || 1
  const kldY = (v: number) => {
    const t = (Math.log10(v) - Math.log10(kldLo)) / (Math.log10(kldHi) - Math.log10(kldLo))
    return top + plotH * (1 - Math.min(1, Math.max(0, t)))
  }

  const rates = rows.map((r) => r.confidentFlipRate).filter(Number.isFinite)
  const rateHi = Math.max(0.05, ...rates, thresholds.maxConfidentFlipRate ?? 0) * 1.25
  const rateY = (v: number) => top + plotH * (1 - Math.min(1, v / rateHi))

  const barColor = (passed: boolean) => (passed ? 'var(--accent)' : 'var(--bad)')

  return (
    <svg viewBox={`0 0 ${panelW * 2 + 24} ${panelH}`} role="img" className="qc-curve">
      {/* panel 1: mean KLD (log scale) */}
      <g transform={`translate(0,0)`}>
        <rect x={left} y={top} width={plotW} height={plotH} className="qc-plot" />
        {thresholds.maxKld !== null && (
          <>
            <line x1={left} x2={left + plotW} y1={kldY(thresholds.maxKld)} y2={kldY(thresholds.maxKld)} className="qc-thr" />
            <text x={left + plotW - 2} y={kldY(thresholds.maxKld) - 4} className="qc-thr-label" textAnchor="end">
              max KLD {fmtKld(thresholds.maxKld)}
            </text>
          </>
        )}
        {rows.map((r, i) => (
          <g key={r.quant}>
            <rect
              x={x(i) - barW / 2}
              y={kldY(Math.max(r.kldMean, kldLo))}
              width={barW}
              height={Math.max(1, top + plotH - kldY(Math.max(r.kldMean, kldLo)))}
              fill={barColor(r.passed)}
              opacity={0.85}
            >
              <title>{`${r.quant}: KLD ${fmtKld(r.kldMean)} (mean of ${r.kldByVariant.length} variant(s))`}</title>
            </rect>
            <text x={x(i)} y={kldY(Math.max(r.kldMean, kldLo)) - 5} className="qc-val" textAnchor="middle">
              {fmtKld(r.kldMean)}
            </text>
            <text x={x(i)} y={top + plotH + 14} className="qc-cat" textAnchor="middle">
              {r.quant}
            </text>
          </g>
        ))}
        <text x={4} y={top + 10} className="qc-axis">
          {fmtKld(kldHi)}
        </text>
        <text x={4} y={top + plotH} className="qc-axis">
          {fmtKld(kldLo)}
        </text>
        <text x={left} y={12} className="qc-title">
          mean KLD vs BF16 (log scale, lower is better)
        </text>
      </g>
      {/* panel 2: confident flip rate */}
      <g transform={`translate(${panelW + 24},0)`}>
        <rect x={left} y={top} width={plotW} height={plotH} className="qc-plot" />
        {thresholds.maxConfidentFlipRate !== null && (
          <>
            <line
              x1={left}
              x2={left + plotW}
              y1={rateY(thresholds.maxConfidentFlipRate)}
              y2={rateY(thresholds.maxConfidentFlipRate)}
              className="qc-thr"
            />
            <text
              x={left + plotW - 2}
              y={rateY(thresholds.maxConfidentFlipRate) - 4}
              className="qc-thr-label"
              textAnchor="end"
            >
              max rate {fmtPct(thresholds.maxConfidentFlipRate)}
            </text>
          </>
        )}
        {rows.map((r, i) => (
          <g key={r.quant}>
            <rect
              x={x(i) - barW / 2}
              y={rateY(r.confidentFlipRate)}
              width={barW}
              height={Math.max(1, top + plotH - rateY(r.confidentFlipRate))}
              fill={barColor(r.passed)}
              opacity={0.85}
            >
              <title>{`${r.quant}: confident flips ${r.confidentFlips}/${r.positions} (${fmtPct(r.confidentFlipRate)})`}</title>
            </rect>
            <text x={x(i)} y={rateY(r.confidentFlipRate) - 5} className="qc-val" textAnchor="middle">
              {fmtPct(r.confidentFlipRate, 2)}
            </text>
            <text x={x(i)} y={top + plotH + 14} className="qc-cat" textAnchor="middle">
              {r.quant}
            </text>
          </g>
        ))}
        <text x={4} y={top + 10} className="qc-axis">
          {fmtPct(rateHi, 1)}
        </text>
        <text x={4} y={top + plotH} className="qc-axis">
          0%
        </text>
        <text x={left} y={12} className="qc-title">
          confident flip rate (reference margin ≥ ln 2)
        </text>
      </g>
    </svg>
  )
}

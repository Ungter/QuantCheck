import { fmtPct, type OutcomeFacts, type QuantCheckFacts } from '../lib/quantcheck.ts'

/** Outcome regressions per preset (free generation, checks vs the BF16 reference). */
export function OutcomesTab({ facts }: { facts: QuantCheckFacts }) {
  const presets = [...new Set(facts.outcomes.map((o) => o.preset))]
  const regressions = facts.report.flagged.regressions
  const strict = facts.report.thresholds.gate === 'strict'
  if (presets.length === 0) return <p className="note">No outcome presets in this report.</p>
  return (
    <div className="gg">
      {presets.map((preset) => {
        const rows = facts.outcomes.filter((o) => o.preset === preset)
        const first = rows[0] as OutcomeFacts | undefined
        if (!first) return null
        const flagged = regressions.filter((r) => r.preset === preset)
        return (
          <div className="card" key={preset}>
            <h3>
              {preset} <span className="muted">· {first.file} · {first.caseCount ?? rows[0]?.cases} cases</span>
            </h3>
            <div className="table-scroll">
              <table className="t">
                <thead>
                  <tr>
                    <th>quant</th>
                    <th className="num">cases</th>
                    <th className="num">unchanged pass</th>
                    <th className="num">unchanged fail</th>
                    <th className="num">regressions</th>
                    <th className="num">improvements</th>
                    <th className="num">net</th>
                    <th className="num">McNemar p</th>
                    <th className="num">identical</th>
                    <th className="num">median 1st divergence</th>
                    <th className="num">{strict ? 'net limit' : 'regression limit'}</th>
                    <th>confidence</th>
                    <th>verdict</th>
                    <th>summary agrees</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.quant} className={r.passed ? 'hl-ok' : 'hl-bad'}>
                      <td className="mono">{r.quant}</td>
                      <td className="num">{r.cases}</td>
                      <td className="num">{r.unchangedPass}</td>
                      <td className="num">{r.unchangedFail}</td>
                      <td className="num" style={{ color: !strict && !r.passed ? 'var(--bad)' : undefined }}>
                        {r.regression} ({fmtPct(r.regressionRate, 1)})
                      </td>
                      <td className="num">{r.improvement}</td>
                      <td className="num" style={{ color: strict && !r.passed ? 'var(--bad)' : undefined }}>
                        {r.netRegressionRecomputed}
                      </td>
                      <td className="num">{r.mcnemarPValueRecomputed.toFixed(4)}</td>
                      <td className="num">{r.identical} ({fmtPct(r.identicalRate, 0)})</td>
                      <td className="num">{r.medianFirstDivergence === null ? '—' : r.medianFirstDivergence}</td>
                      <td className="num">{r.regressionThresholdRecomputed ?? '—'}</td>
                      <td>
                        <span className={`chip ${r.confidenceRecomputed === 'clear pass' ? 'ok' : r.confidenceRecomputed === 'clear fail' ? 'bad' : ''}`}>
                          {r.confidenceRecomputed ?? '—'}
                        </span>
                      </td>
                      <td>
                        <span className={`chip ${r.passed ? 'ok' : 'bad'}`}>{r.passed ? 'pass' : 'fail'}</span>
                      </td>
                      <td>
                        <span className={`chip ${r.notes.length === 0 ? 'ok' : 'bad'}`}>
                          {r.notes.length === 0 ? '✓' : `${r.notes.length} mismatch`}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {rows.some((r) => r.notes.length > 0) && (
              <ul className="qc-checks">
                {rows.flatMap((r) =>
                  r.notes.map((n) => (
                    <li key={n} className="bad">
                      <span className="gg-mark" aria-hidden="true">✗</span> {n}
                    </li>
                  )),
                )}
              </ul>
            )}
            <div className="qc-sub">flagged regressions ({flagged.length} of {regressions.filter((r) => r.preset === preset).length} shown)</div>
            {flagged.length === 0 ? (
              <p className="hint">No flagged regressions for this preset.</p>
            ) : (
              <ul className="qc-flips">
                {flagged.map((r, i) => (
                  <li key={`${r.quant}-${r.id}-${i}`}>
                    <div className="qc-flip-head">
                      <span className="chip accent">{r.quant}</span>
                      <span className="chip">{r.id}</span>
                      <span className="chip">ref margin {r.refMargin === null ? '—' : r.refMargin.toFixed(3)} nats</span>
                      {r.firstDivergence && (
                        <span className="chip">
                          diverges at {r.firstDivergence.position ?? '—'} ({r.firstDivergence.kind ?? '?'})
                        </span>
                      )}
                    </div>
                    <div className="qc-flip-text">
                      <div>
                        <div className="gg-label">reference (BF16) · {r.refReason ?? '—'}</div>
                        <pre className="qc-pre">{r.refText ?? '—'}</pre>
                      </div>
                      <div>
                        <div className="gg-label">{r.quant} · {r.quantReason ?? '—'}</div>
                        <pre className="qc-pre bad">{r.quantText ?? '—'}</pre>
                      </div>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )
      })}
    </div>
  )
}

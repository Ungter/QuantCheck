import { useState } from 'react'
import { fmtPct, type FlipClass, type QuantCheckFacts } from '../lib/quantcheck.ts'

type ClassFilter = 'all' | FlipClass

/** Flagged flips, filterable by quant and near-tie/confident, with the decoded text.
 * The class shown is recomputed from the reference margin vs the threshold. */
export function FlipsTab({ facts }: { facts: QuantCheckFacts }) {
  const quants = facts.rows.map((r) => r.quant)
  const [quant, setQuant] = useState<string>('all')
  const [cls, setCls] = useState<ClassFilter>('all')

  const filtered = facts.flips.filter(
    (f) => (quant === 'all' || f.quant === quant) && (cls === 'all' || f.recomputedClass === cls),
  )
  const nearTieCount = facts.flips.filter((f) => f.recomputedClass === 'near_tie').length
  const threshold = facts.flips[0]?.marginThreshold ?? facts.report.fidelity.marginThreshold

  return (
    <div className="gg">
      <div className="card">
        <h3>Flagged flips (teacher-forced)</h3>
        <div className="ctl-row">
          <label htmlFor="qc-flip-quant">quant</label>
          <select id="qc-flip-quant" value={quant} onChange={(e) => setQuant(e.target.value)}>
            <option value="all">all</option>
            {quants.map((q) => (
              <option key={q} value={q}>{q}</option>
            ))}
          </select>
          <div className="seg seg-small" role="group" aria-label="flip class">
            {(['all', 'confident', 'near_tie'] as const).map((c) => (
              <button key={c} type="button" className={`seg-btn ${cls === c ? 'active' : ''}`} onClick={() => setCls(c)}>
                {c === 'all' ? 'all' : c === 'confident' ? 'confident' : 'near-tie'}
              </button>
            ))}
          </div>
          <span className="chip">{filtered.length} shown of {facts.flips.length} flagged</span>
        </div>
        <p className="hint">
          Class recomputed here as refMargin &lt; ln 2 → near-tie, else confident (threshold {threshold.toFixed(4)} nats).
          The report flags at most 10 confident flips per run and drops near-tie examples — this report flags
          {nearTieCount === 0 ? ' no near-tie flips; the per-quant totals are in the fidelity table' : ` ${nearTieCount} near-tie flips`}.
        </p>
        {filtered.length === 0 && (
          <p className="note">No flagged flips in this filter.</p>
        )}
        <ul className="qc-flips">
          {filtered.map((f, i) => (
            <li key={`${f.quant}-${f.promptLabel}-${f.pos}-${i}`}>
              <div className="qc-flip-head">
                <span className="chip accent">{f.quant}</span>
                <span className="chip">{f.promptLabel} · pos {f.pos ?? '—'}</span>
                <span className="chip">margin {f.refMargin.toFixed(3)} nats</span>
                <span className={`chip ${f.recomputedClass === 'confident' ? 'bad' : 'warn'}`}>{f.recomputedClass}</span>
                <span className="chip">tokens {f.refToken ?? '—'} → {f.quantToken ?? '—'}</span>
                {f.variant !== 'plain' && <span className="chip">{f.variant}</span>}
                {!f.classMatches && <span className="chip bad">stored class {f.class} ✗</span>}
              </div>
              <div className="qc-flip-text">
                <div>
                  <div className="gg-label">reference (BF16)</div>
                  <pre className="qc-pre">{f.refText ?? '—'}</pre>
                </div>
                <div>
                  <div className="gg-label">{f.quant}</div>
                  <pre className="qc-pre bad">{f.quantText ?? '—'}</pre>
                </div>
              </div>
              {f.context && (
                <>
                  <div className="gg-label">reference continuation (context)</div>
                  <pre className="qc-pre gg-pre-prompt">{f.context}</pre>
                </>
              )}
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

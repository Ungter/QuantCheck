import { fmtBytes, type QuantCheckFacts } from '../lib/quantcheck.ts'

function Provenance({ facts }: { facts: QuantCheckFacts }) {
  const { report } = facts
  const run = report.run
  const flags = Object.entries(run.buildFlags)
  const presetLimits = Object.entries(report.thresholds.maxOutcomeRegressions.presets)
    .map(([k, v]) => `${k}=${v}`)
    .join(', ')
  return (
    <div className="card">
      <h3>Provenance</h3>
      <dl className="qc-prov">
        <dt>report</dt>
        <dd className="mono">
          {report.format} · created {report.createdUtc}
        </dd>
        <dt>model</dt>
        <dd className="mono">
          {report.model} · {report.repo} @ {report.revision}
        </dd>
        <dt>llama.cpp</dt>
        <dd className="mono">
          {run.llamaCommit ?? '—'}
          {flags.length > 0 ? ` · ${flags.map(([k, v]) => `${k}=${v}`).join(' ')}` : ''}
        </dd>
        <dt>backend</dt>
        <dd className="mono">
          {run.backend ?? '—'} · threads {run.threads ?? '—'} · n_gpu_layers {run.n_gpu_layers ?? '—'} · variants{' '}
          {run.variants.join(', ')}
        </dd>
        <dt>device</dt>
        <dd className="mono">
          {run.device ?? run.gpu ?? '—'} · driver {run.driver ?? '—'}
        </dd>
        <dt>fidelity</dt>
        <dd className="mono">
          {report.fidelity.positions} positions · top-k {report.fidelity.k} · {report.fidelity.kldMethod}
        </dd>
        <dt>noise floor</dt>
        <dd className="mono">
          {report.noiseFloor.status}
          {report.noiseFloor.kldMeanMax !== null && report.noiseFloor.flipMaxMargin !== null
            ? ` · mean KLD ≤ ${report.noiseFloor.kldMeanMax.toExponential(3)} · flip margin ≤ ${report.noiseFloor.flipMaxMargin.toFixed(4)} nats`
            : ''}
          {report.noiseFloor.source ? ` · ${report.noiseFloor.source}` : ''}
          {report.noiseFloor.note ? ` — ${report.noiseFloor.note}` : ''}
        </dd>
        <dt>thresholds</dt>
        <dd className="mono">
          {report.thresholds.source} · margin threshold {report.thresholds.marginThreshold.toFixed(6)} nats · max KLD{' '}
          {report.thresholds.maxKld ?? '—'} · max conf. flip rate {report.thresholds.maxConfidentFlipRate ?? '—'} ·
          regressions ≤ {presetLimits || `default ${report.thresholds.maxOutcomeRegressions.default ?? '—'}`}
        </dd>
      </dl>
    </div>
  )
}

/** Receipt panel: hashes, environment and threshold configuration carried by the report. */
export function ReceiptTab({ facts }: { facts: QuantCheckFacts }) {
  const { report, rows } = facts
  const presets = [...new Set(facts.outcomes.map((o) => o.preset))]
  return (
    <div className="gg">
      <Provenance facts={facts} />
      <div className="card">
        <h3>Models (weights sha256)</h3>
        <div className="table-scroll">
          <table className="t">
            <thead>
              <tr>
                <th>quant</th>
                <th className="num">bytes</th>
                <th>sha256</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.quant}>
                  <td className="mono">{r.quant}</td>
                  <td className="num">{fmtBytes(r.bytes)}</td>
                  <td className="mono qc-sha">
                    <span title={r.sha256 ?? ''}>{r.sha256 ?? '—'}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <div className="card">
        <h3>Workloads</h3>
        <div className="table-scroll">
          <table className="t">
            <thead>
              <tr>
                <th>preset</th>
                <th>file</th>
                <th className="num">cases</th>
                <th>sha256</th>
                <th>prompts sha256</th>
              </tr>
            </thead>
            <tbody>
              {presets.map((p) => {
                const row = facts.outcomes.find((o) => o.preset === p)
                if (!row) return null
                return (
                  <tr key={p}>
                    <td className="mono">{p}</td>
                    <td className="mono">{row.file}</td>
                    <td className="num">{row.caseCount ?? row.cases}</td>
                    <td className="mono qc-sha">
                      <span title={row.sha256 ?? ''}>{row.sha256 ?? '—'}</span>
                    </td>
                    <td className="mono qc-sha">
                      <span title={row.promptsSha256 ?? ''}>{row.promptsSha256 ?? '—'}</span>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
      <div className="card">
        <h3>Receipt</h3>
        {report.receipt ? (
          <dl className="qc-prov">
            <dt>file</dt>
            <dd className="mono">{report.receipt.file}</dd>
            <dt>sha256</dt>
            <dd className="mono">{report.receipt.sha256}</dd>
          </dl>
        ) : (
          <p className="hint">This report carries no receipt reference (build it with --receipt).</p>
        )}
        <p className="hint">
          The full receipt (every model, workload and refpack hash, the binary hash, environment and the exact
          commands) is written next to the report by{' '}
          <span className="mono">python -m quantcheck report --receipt …</span>; re-verify with{' '}
          <span className="mono">python -m quantcheck verify-receipt --receipt …</span> from the repo root.
        </p>
      </div>
    </div>
  )
}

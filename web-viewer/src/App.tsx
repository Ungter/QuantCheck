import { useMemo, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import { FidelityTab } from './components/FidelityTab.tsx'
import { FlipsTab } from './components/FlipsTab.tsx'
import { OutcomesTab } from './components/OutcomesTab.tsx'
import { ReceiptTab } from './components/ReceiptTab.tsx'
import { errorMessage, parseReportText, recompute, type Report } from './lib/quantcheck.ts'
import { loadBundled } from './lib/reportData.ts'

type Tab = 'fidelity' | 'flips' | 'outcomes' | 'receipt'

const TABS: readonly { id: Tab; label: string }[] = [
  { id: 'fidelity', label: 'Fidelity & verdict' },
  { id: 'flips', label: 'Flips' },
  { id: 'outcomes', label: 'Outcomes' },
  { id: 'receipt', label: 'Receipt' },
]

interface Loaded {
  name: string
  report: Report
}

export function App() {
  const bundled = useMemo(loadBundled, [])
  const [loaded, setLoaded] = useState<Loaded | null>(
    bundled.ok ? { name: bundled.name, report: bundled.report } : null,
  )
  const [loadError, setLoadError] = useState<string | null>(
    bundled.ok ? null : `${bundled.name}: ${bundled.error}`,
  )
  const [tab, setTab] = useState<Tab>('fidelity')
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const facts = useMemo(() => (loaded ? recompute(loaded.report) : null), [loaded])

  const loadFile = async (file: File) => {
    try {
      const report = parseReportText(await file.text())
      setLoaded({ name: file.name, report })
      setLoadError(null)
      setTab('fidelity')
    } catch (err) {
      setLoadError(`${file.name}: ${errorMessage(err)}`)
    }
  }

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files[0]
    if (file) void loadFile(file)
  }

  const onPick = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) void loadFile(file)
    e.target.value = ''
  }

  return (
    <div
      className={`app ${dragging ? 'qc-dragging' : ''}`}
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
    >
      <header className="app-header">
        <div className="logo">
          quant<span>check</span>
        </div>
        <div className="sub">evidence viewer · every number recomputed from the report JSON in your browser</div>
      </header>
      <p className="lead">
        Fidelity, flip classes, threshold verdicts, smallest passing quant and outcome regressions are re-derived from
        the raw report fields and compared with its stored summary. A disagreement is flagged in red.
      </p>

      <div className="ctl-row">
        <button type="button" className="btn" onClick={() => inputRef.current?.click()}>
          Open report JSON…
        </button>
        <input
          ref={inputRef}
          className="sr-only"
          type="file"
          accept=".json,application/json"
          aria-label="Open a quantcheck report JSON"
          onChange={onPick}
        />
        <span className="chip">report: {loaded?.name ?? '—'}</span>
        {facts && (
          <span className={`chip ${facts.verdict.passed ? 'ok' : 'bad'}`}>
            {facts.verdict.passed ? 'PASS' : 'FAIL'}
          </span>
        )}
        {facts && <span className="chip accent">smallest: {facts.verdict.smallestQuant ?? '—'}</span>}
        {facts && (
          <span className={`chip ${facts.agrees ? 'ok' : 'bad'}`}>
            {facts.agrees ? '✓ summary agrees' : `${facts.notes.length} mismatch${facts.notes.length === 1 ? '' : 'es'}`}
          </span>
        )}
        <span className="chip">drop a report.json anywhere</span>
      </div>

      {loadError && (
        <div className="note warn" role="alert">
          <b>Report rejected</b> — {loadError}
        </div>
      )}

      {facts && facts.notes.length > 0 && (
        <div className="card">
          <h3>
            Summary mismatches <span className="chip bad">{facts.notes.length}</span>
          </h3>
          <ul className="qc-checks">
            {facts.notes.map((n) => (
              <li key={n} className="bad">
                <span className="gg-mark" aria-hidden="true">
                  ✗
                </span>{' '}
                {n}
              </li>
            ))}
          </ul>
        </div>
      )}

      {loaded && facts ? (
        <>
          <nav className="tabs" role="tablist">
            {TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                role="tab"
                aria-selected={tab === t.id}
                className={`tab ${tab === t.id ? 'active' : ''}`}
                onClick={() => setTab(t.id)}
              >
                {t.label}
              </button>
            ))}
          </nav>
          {tab === 'fidelity' && <FidelityTab facts={facts} />}
          {tab === 'flips' && <FlipsTab facts={facts} />}
          {tab === 'outcomes' && <OutcomesTab facts={facts} />}
          {tab === 'receipt' && <ReceiptTab facts={facts} />}
        </>
      ) : (
        <p className="note">No report loaded. Drop a quantcheck-report/1 JSON or open one.</p>
      )}

      <footer className="footer">
        Input: quantcheck-report/1 JSON (phase 4 CLI report). Nothing here runs a model; numbers are recomputed from
        the report's raw per-quant arrays and flagged examples. {facts ? `${facts.rows.length} quants, ${facts.outcomes.length} outcome rows.` : ''}
      </footer>
    </div>
  )
}

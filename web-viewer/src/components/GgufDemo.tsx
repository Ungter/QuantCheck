import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { showPiece, type PromptPair } from '../lib/gguf.ts'
import { loadGguf, RESULT_FILES, type GgufEvidence } from '../lib/ggufData.ts'

const n0 = (x: number) => x.toLocaleString('en-US')
const signed = (x: number, digits = 1) => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(digits)}%`
const mb = (bytes: number) => `${(bytes / 1e6).toFixed(1)} MB`
const gbKib = (kib: number) => `${((kib * 1024) / 1e9).toFixed(3)} GB`
const mbKib = (kib: number) => mb(kib * 1024)
const short = (sha: string) => sha.slice(0, 8)
const oneLine = (s: string, max = 44) => {
  const t = s.replace(/\n/g, '⏎')
  return t.length > max ? `${t.slice(0, max - 1)}…` : t
}

/** ggml block_q6_K: 256 weights in 210 bytes (ql 128 + qh 64 + scales 16 + fp16 d). */
const Q6K_BYTES_PER_256 = 210

function Check({ ok, children }: { ok: boolean; children: ReactNode }) {
  return (
    <li className={ok ? 'ok' : 'bad'}>
      <span className="gg-mark" aria-hidden="true">
        {ok ? '✓' : '✗'}
      </span>
      <span className="sr-only">{ok ? 'Check passes: ' : 'Check fails: '}</span>
      <span>{children}</span>
    </li>
  )
}

function Tag({ kind }: { kind: 'recorded' | 'computed' | 'arithmetic' | 'live' }) {
  const text = {
    recorded: 'RECORDED · llama.cpp on CPU',
    computed: 'computed in your browser from recorded files',
    arithmetic: 'arithmetic, not measured',
    live: 'LIVE · TypeScript in your browser',
  }[kind]
  return <span className={`chip ${kind === 'recorded' ? 'rec' : kind === 'live' ? 'accent' : ''}`}>{text}</span>
}

const VIEWS = [
  { id: 'ids', label: 'Step-by-step IDs' },
  { id: 'text', label: 'Recorded text pair' },
  { id: 'timing', label: 'Paired timing' },
  { id: 'ram', label: 'RAM & bytes' },
] as const
type View = (typeof VIEWS)[number]['id']

function ViewTabs({ view, onChange }: { view: View; onChange: (v: View) => void }) {
  const refs = useRef<(HTMLButtonElement | null)[]>([])
  const onKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    const last = VIEWS.length - 1
    const j =
      e.key === 'ArrowRight' ? (i === last ? 0 : i + 1)
      : e.key === 'ArrowLeft' ? (i === 0 ? last : i - 1)
      : e.key === 'Home' ? 0
      : e.key === 'End' ? last
      : -1
    if (j < 0) return
    e.preventDefault()
    onChange(VIEWS[j]!.id)
    refs.current[j]?.focus()
  }
  return (
    <div className="seg" role="tablist" aria-label="LFM3 GGUF evidence views">
      {VIEWS.map((v, i) => (
        <button
          key={v.id}
          ref={(el) => {
            refs.current[i] = el
          }}
          type="button"
          role="tab"
          id={`gg-tab-${v.id}`}
          aria-selected={view === v.id}
          aria-controls={`gg-panel-${v.id}`}
          tabIndex={view === v.id ? 0 : -1}
          className={`seg-btn${view === v.id ? ' active' : ''}`}
          onClick={() => onChange(v.id)}
          onKeyDown={(e) => onKey(e, i)}
        >
          {v.label}
        </button>
      ))}
    </div>
  )
}

/* ---------- step-by-step IDs ---------- */

function Matrix({
  prompts,
  prompt,
  step,
  onSelect,
}: {
  prompts: PromptPair[]
  prompt: number
  step: number
  onSelect: (prompt: number, step: number) => void
}) {
  const ref = useRef<HTMLDivElement>(null)
  const steps = prompts[0]?.steps.length ?? 0
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    let p = prompt
    let s = step
    if (e.key === 'ArrowRight') s = Math.min(steps, s + 1)
    else if (e.key === 'ArrowLeft') s = Math.max(1, s - 1)
    else if (e.key === 'ArrowDown') p = Math.min(prompts.length - 1, p + 1)
    else if (e.key === 'ArrowUp') p = Math.max(0, p - 1)
    else if (e.key === 'Home') s = 1
    else if (e.key === 'End') s = steps
    else return
    e.preventDefault()
    onSelect(p, s)
    ref.current?.querySelector<HTMLButtonElement>(`[data-cell="${p}-${s}"]`)?.focus()
  }
  return (
    <div className="gg-matrix-wrap">
      <div
        ref={ref}
        className="gg-matrix"
        role="grid"
        aria-label={`Stock vs screened token IDs, ${prompts.length} prompts by ${steps} steps. Arrow keys move.`}
        onKeyDown={onKey}
        style={{ gridTemplateColumns: `2.6em repeat(${steps}, minmax(0, 1fr))` }}
      >
        {prompts.map((p) => (
          <div role="row" key={p.index} className="gg-matrix-row" aria-label={`Prompt ${p.index + 1}`}>
            <span role="rowheader" className={`gg-rowhead${p.index === prompt ? ' sel' : ''}`}>
              P{p.index + 1}
            </span>
            {p.steps.map((s) => {
              const active = p.index === prompt && s.step === step
              return (
                <button
                  key={s.step}
                  type="button"
                  role="gridcell"
                  data-cell={`${p.index}-${s.step}`}
                  tabIndex={active ? 0 : -1}
                  aria-selected={active}
                  aria-label={`Prompt ${p.index + 1}, step ${s.step}: stock ${s.dense}, screened ${s.screen}, ${s.same ? 'equal' : 'different'}`}
                  className={`gg-cell ${s.same ? 'ok' : 'bad'}${active ? ' sel' : ''}${p.index === prompt ? ' row' : ''}`}
                  onClick={() => onSelect(p.index, s.step)}
                />
              )
            })}
          </div>
        ))}
      </div>
      <div className="gg-matrix-axis" aria-hidden="true">
        <span>step 1</span>
        <span>{steps}</span>
      </div>
    </div>
  )
}

function PickCard({
  title,
  sub,
  id,
  piece,
  step0,
}: {
  title: string
  sub: string
  id: number
  piece: string | null
  step0?: { finite: number; score: number; best: number }
}) {
  return (
    <div className="gg-pick">
      <div className="gg-pick-head">
        <b>{title}</b>
        <span className="mono">{sub}</span>
      </div>
      <div className="gg-id mono">{id}</div>
      <div className="gg-piece mono">{piece === null ? 'piece not bundled' : `“${showPiece(piece)}”`}</div>
      {step0 && (
        <div className="gg-step0 mono">
          logits row: {n0(step0.finite)} finite · best {step0.best} · score {step0.score}
        </div>
      )}
    </div>
  )
}

function RolloutView({ g }: { g: GgufEvidence }) {
  const { facts } = g
  const steps = facts.stepsPerPrompt
  const [prompt, setPrompt] = useState(0)
  const [step, setStep] = useState(1)
  const [playing, setPlaying] = useState(false)
  const p = facts.prompts[prompt]!
  const pos = p.steps[step - 1]!

  useEffect(() => {
    if (!playing) return
    if (step >= steps) {
      setPlaying(false)
      return
    }
    const t = setTimeout(() => setStep(step + 1), 420)
    return () => clearTimeout(t)
  }, [playing, step, steps])

  const select = (pi: number, si: number) => {
    setPlaying(false)
    setPrompt(pi)
    setStep(si)
  }
  const piece = (id: number) => g.piece(id)

  return (
    <>
      <div className="ctl-row gg-controls">
        <label>
          Prompt{' '}
          <select value={prompt} onChange={(e) => select(Number(e.target.value), step)}>
            {facts.prompts.map((q) => (
              <option key={q.index} value={q.index}>
                {`${q.index + 1}. ${oneLine(g.text(q.promptIds))}`}
              </option>
            ))}
          </select>
        </label>
        <span className="gg-stepper">
          <button
            type="button"
            className="btn small"
            aria-label="Previous step"
            disabled={step <= 1}
            onClick={() => select(prompt, step - 1)}
          >
            ‹
          </button>
          <input
            type="range"
            min={1}
            max={steps}
            value={step}
            aria-label="Greedy step"
            aria-valuetext={`step ${step} of ${steps}`}
            onChange={(e) => select(prompt, Number(e.target.value))}
          />
          <button
            type="button"
            className="btn small"
            aria-label="Next step"
            disabled={step >= steps}
            onClick={() => select(prompt, step + 1)}
          >
            ›
          </button>
          <span className="mono gg-stepnum">
            step {step}/{steps}
          </span>
        </span>
        <button
          type="button"
          className="btn small"
          aria-pressed={playing}
          onClick={() => {
            if (playing) setPlaying(false)
            else {
              if (step >= steps) setStep(1)
              setPlaying(true)
            }
          }}
        >
          {playing ? 'Pause' : 'Replay rollout'}
        </button>
      </div>

      <div className="gg-ids-layout">
        <div>
          <Matrix prompts={facts.prompts} prompt={prompt} step={step} onSelect={select} />
          <div className="legend">
            <span>
              <span className="sw" style={{ background: 'var(--ok)' }} />
              same ID ({facts.matched}/{facts.positions})
            </span>
            <span>
              <span className="sw" style={{ background: 'var(--bad)' }} />
              different ({facts.positions - facts.matched})
            </span>
          </div>
        </div>

        <div className="gg-detail">
          <div className="gg-pair">
            <PickCard
              title="Stock llama.cpp"
              sub="CERTHEAD_SCREEN unset"
              id={pos.dense}
              piece={piece(pos.dense)}
              step0={step === 1 ? p.step0.dense : undefined}
            />
            <PickCard
              title="Screened"
              sub={g.transcript.env}
              id={pos.screen}
              piece={piece(pos.screen)}
              step0={step === 1 ? p.step0.screen : undefined}
            />
          </div>
          <div className={`gg-verdict ${pos.same ? 'ok' : 'bad'}`}>
            {pos.same ? '= same token ID' : '≠ different token IDs'} · prompt {prompt + 1}, step {step} · context{' '}
            {p.promptIds.length} prompt + {step - 1} generated tokens
          </div>
          <p className="hint">
            {step === 1
              ? 'Step 1 is the only step whose logits row was recorded: stock keeps all scores, the screened row keeps only the chosen token’s kernel score (−inf elsewhere).'
              : 'Only token IDs were recorded after step 1; the step-1 logits row is shown on step 1.'}
          </p>
        </div>
      </div>

      <div className="token-stream gg-roll" aria-label={`Prompt ${prompt + 1} rollout up to step ${step}`}>
        <span className="gg-prompt">{g.text(p.promptIds)}</span>
        {p.steps.map((s) => (
          <button
            key={s.step}
            type="button"
            tabIndex={-1}
            className={`tok gen${s.step === step ? ' cur' : ''}${s.step > step ? ' future' : ''}${s.same ? '' : ' diff'}`}
            onClick={() => select(prompt, s.step)}
            title={`step ${s.step}: stock ${s.dense} / screened ${s.screen}`}
          >
            {showPiece(piece(s.dense) ?? `#${s.dense}`)}
            {!s.same && ` | ${showPiece(piece(s.screen) ?? `#${s.screen}`)}`}
            <span className="idx">{s.step}</span>
          </button>
        ))}
      </div>

      <div className="gg-strip" role="region" aria-label={`All token IDs for prompt ${prompt + 1}`} tabIndex={0}>
        <table className="t gg-idtable">
          <tbody>
            <tr>
              <th scope="row">step</th>
              {p.steps.map((s) => (
                <td key={s.step} className={s.step === step ? 'sel' : ''}>
                  <button type="button" tabIndex={-1} className="gg-stepbtn" onClick={() => select(prompt, s.step)}>
                    {s.step}
                  </button>
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">stock</th>
              {p.steps.map((s) => (
                <td key={s.step} className={s.step === step ? 'sel' : ''}>
                  {s.dense}
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">screened</th>
              {p.steps.map((s) => (
                <td key={s.step} className={`${s.step === step ? 'sel' : ''}${s.same ? '' : ' bad'}`}>
                  {s.screen}
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">equal</th>
              {p.steps.map((s) => (
                <td key={s.step} className={`${s.step === step ? 'sel' : ''} ${s.same ? 'ok' : 'bad'}`}>
                  {s.same ? '=' : '≠'}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      <p className="hint">
        Prompt IDs ({p.promptIds.length}): <span className="mono">{p.promptIds.join(' ')}</span> —{' '}
        {p.promptSame ? 'identical in both runs' : 'DIFFER between runs'}. Source:{' '}
        <code>{RESULT_FILES.screen}</code>, prompt {prompt + 1}. Token text decoded here with the LFM3 tokenizer.
      </p>
    </>
  )
}

/* ---------- recorded text pair ---------- */

function TextPairView({ g }: { g: GgufEvidence }) {
  const { transcript, textChecks } = g
  const [i, setI] = useState(0)
  const [ws, setWs] = useState(false)
  const e = transcript.entries[i]
  const c = textChecks[i]
  if (!e || !c) return <p className="hint">The transcript has no prompt sections.</p>
  const show = (s: string) => (ws ? s.replace(/ /g, '·').replace(/\n/g, '⏎\n') : s)
  return (
    <>
      <div className="ctl-row">
        <div className="seg seg-small" role="group" aria-label="Transcript prompt">
          {transcript.entries.map((_, k) => (
            <button
              key={k}
              type="button"
              aria-pressed={k === i}
              className={`seg-btn${k === i ? ' active' : ''}`}
              onClick={() => setI(k)}
            >
              Prompt {k + 1}
            </button>
          ))}
        </div>
        <label className="gg-check-label">
          <input type="checkbox" checked={ws} onChange={(ev) => setWs(ev.target.checked)} /> show whitespace
        </label>
      </div>
      <div className="gg-label">Prompt</div>
      <pre className="gg-pre gg-pre-prompt">{show(e.prompt)}</pre>
      <div className="gg-pair">
        <div>
          <div className="gg-label">Stock llama.cpp · {e.tokens} greedy tokens</div>
          <pre className="gg-pre">{show(e.dense)}</pre>
        </div>
        <div>
          <div className="gg-label">Screened ({transcript.env})</div>
          <pre className="gg-pre">{show(e.screened)}</pre>
        </div>
      </div>
      <ul className="gg-checks">
        <Check ok={e.dense === e.screened}>Stock and screened texts are equal (string comparison in your browser)</Check>
        <Check ok={e.identical}>
          Transcript line: identical token IDs {e.identical ? 'True' : 'False'} ({e.tokens} tokens)
        </Check>
        <Check ok={c.prompt && c.dense && c.screened}>
          Decoding the recorded IDs of prompt {i + 1} in <code>{RESULT_FILES.screen}</code> reproduces this prompt
          {c.prompt ? '' : ' (no)'}, stock text{c.dense ? '' : ' (no)'} and screened text{c.screened ? '' : ' (no)'}
        </Check>
      </ul>
      <p className="hint">
        Recorded by <code>tools/gguf_demo.py</code> → <code>{RESULT_FILES.transcript}</code> (separate process runs
        from the 16-prompt file; text decoded there with the HF tokenizer). {transcript.conclusion}
      </p>
    </>
  )
}

/* ---------- paired timing ---------- */

function TimingView({ g }: { g: GgufEvidence }) {
  const f = g.pairedFacts
  const s = g.screen
  const all = f.rounds.flatMap((r) => [r.denseTps, r.screenTps])
  const top = Math.max(...all)
  const lo = Math.min(-10, Math.floor(f.minGainPct - 2))
  const hi = Math.max(15, Math.ceil(f.maxGainPct + 2))
  const x = (v: number) => ((v - lo) / (hi - lo)) * 100
  const bar = (v: number) => ({ left: `${Math.min(x(0), x(v))}%`, width: `${Math.abs(x(v) - x(0))}%` })
  const stockAll = [...f.rounds.map((r) => r.denseTps), s.denseTokensPerSec]
  const guides = (
    <>
      <div className="gg-gain-zero" style={{ left: `${x(0)}%` }} />
      <div className="gg-gain-target" style={{ left: `${x(5)}%` }} />
    </>
  )
  return (
    <>
      <div className="note warn">
        <b>No speedup claim.</b> {f.negativeRounds} of {f.rounds.length} paired rounds were slower with screening;
        the median round gain {signed(f.medianGainPct)} is below the 5% ship bar and smaller than the round-to-round
        spread ({signed(f.minGainPct)} … {signed(f.maxGainPct)}).
      </div>

      <h4 className="gg-sub">
        Per-round tokens/s gain · {g.paired.prompts} prompts × {g.paired.steps} steps = {g.paired.positionsPerRun}{' '}
        tokens per run, alternating order
      </h4>
      <div className="gg-gain" role="img" aria-label={`Round gains ${f.rounds.map((r) => signed(r.gainPct)).join(', ')}; median ${signed(f.medianGainPct)}; target +5%`}>
        <div className="gg-gain-row gg-gain-head" aria-hidden="true">
          <span />
          <div className="gg-gain-scale">
            <span style={{ left: `${x(0)}%` }}>0</span>
            <span className="target" style={{ left: `${x(5)}%` }}>
              +5% bar
            </span>
          </div>
          <span />
        </div>
        {f.rounds.map((r) => (
          <div className="gg-gain-row" key={r.round}>
            <span className="gg-gain-label">
              R{r.round} <span className="muted">{r.order}</span>
            </span>
            <div className="gg-gain-track">
              {guides}
              <div className={`gg-gain-bar ${r.gainPct >= 0 ? 'ok' : 'bad'}`} style={bar(r.gainPct)} />
            </div>
            <span className={`gg-gain-val mono ${r.gainPct >= 0 ? 'ok' : 'bad'}`}>{signed(r.gainPct)}</span>
          </div>
        ))}
        <div className="gg-gain-row">
          <span className="gg-gain-label">median</span>
          <div className="gg-gain-track">
            {guides}
            <div className="gg-gain-bar med" style={bar(f.medianGainPct)} />
          </div>
          <span className="gg-gain-val mono">{signed(f.medianGainPct)}</span>
        </div>
      </div>

      <div className="table-scroll">
        <table className="t">
          <thead>
            <tr>
              <th>Round</th>
              <th>Order</th>
              <th className="num">Stock tok/s</th>
              <th className="num">Screened tok/s</th>
              <th className="num">Gain</th>
              <th className="num">Stock s</th>
              <th className="num">Screened s</th>
              <th className="num">Same IDs</th>
            </tr>
          </thead>
          <tbody>
            {f.rounds.map((r) => (
              <tr key={r.round}>
                <td className="mono">{r.round}</td>
                <td>{r.order}</td>
                <td className="num">
                  <span className="gg-mini" style={{ width: `${(r.denseTps / top) * 48}px` }} />
                  {r.denseTps.toFixed(3)}
                </td>
                <td className="num">
                  <span className="gg-mini scr" style={{ width: `${(r.screenTps / top) * 48}px` }} />
                  {r.screenTps.toFixed(3)}
                </td>
                <td className={`num ${r.gainPct >= 0 ? 'ok' : 'bad'}`}>{signed(r.gainPct)}</td>
                <td className="num">{r.denseSeconds.toFixed(1)}</td>
                <td className="num">{r.screenSeconds.toFixed(1)}</td>
                <td className={`num ${r.sameTokens ? 'ok' : 'bad'}`}>{r.sameTokens ? `yes · ${g.paired.positionsPerRun}` : 'no'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="hint">
        Ratio of median tokens/s {f.ratioOfMedians.toFixed(4)} ({signed((f.ratioOfMedians - 1) * 100)}). Wall time per
        llama.cpp process, model load included. Order per round from <code>tools/gguf_paired_llama.py</code>. Source:{' '}
        <code>{RESULT_FILES.paired}</code>.
      </p>

      <h4 className="gg-sub">Unpaired 16-prompt correctness run (one pass each)</h4>
      <div className="stat-grid">
        <div className="stat">
          <div className="k">stock</div>
          <div className="v">{s.denseTokensPerSec.toFixed(2)} tok/s</div>
          <div className="sub">{s.denseSeconds.toFixed(1)} s for {n0(s.positions)} tokens</div>
        </div>
        <div className="stat">
          <div className="k">screened</div>
          <div className="v warn">{s.screenTokensPerSec.toFixed(2)} tok/s</div>
          <div className="sub">
            {s.screenSeconds.toFixed(1)} s · {signed((s.screenTokensPerSec / s.denseTokensPerSec - 1) * 100, 0)} vs stock
          </div>
        </div>
        <div className="stat">
          <div className="k">stock tok/s across runs</div>
          <div className="v">
            {Math.min(...stockAll).toFixed(2)}–{Math.max(...stockAll).toFixed(2)}
          </div>
          <div className="sub">same binary and file, so wall times are not comparable across recordings</div>
        </div>
      </div>
      <p className="hint">
        Run back to back for correctness, not as a benchmark; process wall time includes model load and, when screened,
        building the screening proxy. Source: <code>{RESULT_FILES.screen}</code>.
      </p>
    </>
  )
}

/* ---------- RAM & bytes ---------- */

function RamView({ g }: { g: GgufEvidence }) {
  const f = g.pairedFacts
  const { v, d, bits } = g.head
  const top = f.maxScreenRssKb
  const deltaPct = (f.rssDeltaKb / f.maxDenseRssKb) * 100
  const scans = [
    {
      label: 'Q6_K head (stock scan)',
      bytes: (v * d * Q6K_BYTES_PER_256) / 256,
      note: 'read by the stock matmul every token',
      cls: '',
    },
    {
      label: `${bits}-bit codes as int8 (recorded runs)`,
      bytes: v * d,
      note: 'previous unpacked proxy, used by every screened run shown here',
      cls: 'warn',
    },
    {
      label: `${bits}-bit codes packed`,
      bytes: (v * d * bits) / 8,
      note: 'packed layout: no recorded GGUF run in these files',
      cls: 'muted',
    },
  ]
  const scanTop = Math.max(...scans.map((x) => x.bytes))
  return (
    <>
      <div className="stat-grid">
        <div className="stat">
          <div className="k">stock peak RSS</div>
          <div className="v">{gbKib(f.maxDenseRssKb)}</div>
          <div className="sub">max over {f.rounds.length} rounds</div>
        </div>
        <div className="stat">
          <div className="k">screened peak RSS</div>
          <div className="v warn">{gbKib(f.maxScreenRssKb)}</div>
          <div className="sub">max over {f.rounds.length} rounds</div>
        </div>
        <div className="stat">
          <div className="k">extra memory</div>
          <div className="v warn">+{mbKib(f.rssDeltaKb)}</div>
          <div className="sub">{signed(deltaPct)} · screening keeps the Q6_K head and adds the proxy</div>
        </div>
      </div>

      <h4 className="gg-sub">Peak RSS per round (VmHWM, sampled every 0.25 s)</h4>
      <div className="gg-bars">
        {f.rounds.map((r) => (
          <div key={r.round} className="gg-bar-group">
            <div className="gg-bar-row">
              <span className="gg-bar-label">R{r.round} stock</span>
              <div className="gg-bar-track">
                <div className="gg-bar-fill" style={{ width: `${(r.denseRssKb / top) * 100}%` }} />
              </div>
              <span className="mono gg-bar-val">{gbKib(r.denseRssKb)}</span>
            </div>
            <div className="gg-bar-row">
              <span className="gg-bar-label">R{r.round} screened</span>
              <div className="gg-bar-track">
                <div className="gg-bar-fill" style={{ width: `${(r.denseRssKb / top) * 100}%` }} />
                <div
                  className="gg-bar-fill extra"
                  style={{ width: `${(Math.max(0, r.screenRssKb - r.denseRssKb) / top) * 100}%` }}
                  title={`+${mbKib(r.screenRssKb - r.denseRssKb)}`}
                />
              </div>
              <span className="mono gg-bar-val">{gbKib(r.screenRssKb)}</span>
            </div>
          </div>
        ))}
      </div>
      <p className="hint">
        1 GB = 10⁹ bytes; KiB from <code>/proc/&lt;pid&gt;/status</code>. Source: <code>{RESULT_FILES.paired}</code>.
      </p>

      <h4 className="gg-sub">
        Bytes scanned per token over all {n0(v)} rows · width {n0(d)} <Tag kind="arithmetic" />
      </h4>
      <div className="gg-bars">
        {scans.map((x) => (
          <div key={x.label} className="gg-bar-row">
            <span className="gg-bar-label">{x.label}</span>
            <div className="gg-bar-track">
              <div className={`gg-bar-fill ${x.cls}`} style={{ width: `${(x.bytes / scanTop) * 100}%` }} />
            </div>
            <span className="mono gg-bar-val">{mb(x.bytes)}</span>
          </div>
        ))}
      </div>
      <ul className="gg-checks plain">
        {scans.map((x) => (
          <li key={x.label}>
            <b>{x.label}:</b> {x.note}
          </li>
        ))}
      </ul>
      <p className="hint">
        The recorded screened runs scan more proxy bytes ({mb(v * d)}) than the Q6_K head they avoid scanning (
        {mb((v * d * Q6K_BYTES_PER_256) / 256)}), plus rescoring of the survivors. Shape and bit width from{' '}
        <code>{RESULT_FILES.head}</code>; Q6_K stores 256 weights in {Q6K_BYTES_PER_256} bytes.
      </p>
    </>
  )
}

/* ---------- section ---------- */

function Provenance({ g }: { g: GgufEvidence }) {
  const { transcript: t, head, facts, pairedFacts: pf, vocabSource: vs } = g
  const textOk = g.textChecks.filter((c) => c.prompt && c.dense && c.screened).length
  return (
    <div className="grid2 gg-prov-grid">
      <div className="card">
        <h3>Run provenance</h3>
        <dl className="gg-prov">
          <dt>Model file</dt>
          <dd>
            <code>{t.ggufFile}</code> · revision <code>{short(t.ggufRevision)}</code>
          </dd>
          <dt>Engine</dt>
          <dd>
            llama.cpp <code>{short(t.llamaCommit)}</code> + CertHead patch; screened = <code>{t.env}</code>, stock = unset
          </dd>
          <dt>Head</dt>
          <dd>
            tied Q6_K, {n0(head.v)} × {n0(head.d)}; stock step-1 logits rows have {n0(facts.vocab)} finite entries
          </dd>
          <dt>Proxy</dt>
          <dd>
            <span className="chip warn">previous unpacked</span> {head.bits}-bit codes stored one per int8 byte (
            {mb(head.v * head.d)}) + row norms
          </dd>
          <dt>Host</dt>
          <dd>
            WSL2 Ubuntu 24.04, i7-13700K (per the report); 24 CPU threads fixed in <code>tools/llama_greedy.cpp</code>{' '}
            when recorded
          </dd>
          <dt>Token text</dt>
          <dd>
            {vs.model} tokenizer @ <code>{short(vs.revision)}</code> (the one tools/gguf_demo.py uses), bundled
            pieces only
          </dd>
        </dl>
      </div>
      <div className="card">
        <h3>Consistency checks</h3>
        <ul className="gg-checks">
          <Check ok={facts.matched === facts.positions}>
            {facts.matched}/{facts.positions} token IDs equal across {facts.prompts.length} prompts × {facts.stepsPerPrompt}{' '}
            steps
          </Check>
          <Check ok={facts.summaryAgrees}>
            Recorded summary (tokensIdentical, differingPositions) matches the raw ID arrays
          </Check>
          <Check ok={facts.step0ScoresSame && facts.screenedOneFinite}>
            Step 1: screened row has one finite logit equal to the stock score, {facts.prompts.length}/
            {facts.prompts.length} prompts
          </Check>
          <Check ok={pf.identicalRounds === pf.rounds.length && pf.summaryAgrees}>
            Paired trials: IDs equal in {pf.identicalRounds}/{pf.rounds.length} rounds; recorded medians recompute
          </Check>
          <Check ok={g.pairedMatchesScreenRun}>
            Paired runs reproduce the first {g.paired.prompts} prompts of the 16-prompt run
          </Check>
          <Check ok={textOk === g.textChecks.length && g.textChecks.length > 0}>
            Transcript text = recorded IDs decoded here, {textOk}/{g.textChecks.length} prompts
          </Check>
          <Check ok={g.audit.violations === 0 && g.audit.pickMismatches === 0}>
            Audit run: {g.audit.violations} bound violations, {g.audit.pickMismatches} pick mismatches in{' '}
            {g.audit.positions} positions
          </Check>
        </ul>
      </div>
    </div>
  )
}

function GgufBody({ g }: { g: GgufEvidence }) {
  const [view, setView] = useState<View>('ids')
  const { facts, pairedFacts: pf, audit } = g
  return (
    <section className="gg" aria-labelledby="gg-title">
      <h2 id="gg-title">LFM3-1.7B GGUF: stock vs screened greedy decoding</h2>
      <div className="ctl-row">
        <Tag kind="recorded" />
        <Tag kind="computed" />
        <span className="chip">no model runs in this section</span>
      </div>
      <p className="lead">
        Same GGUF file, same prompts. Stock llama.cpp scores all {n0(g.head.v)} rows of the tied Q6_K head per token;
        the patched build screens with a {g.head.bits}-bit proxy and rescores only the survivors with llama.cpp’s own
        Q6_K×Q8_K kernel. Measured, not proved: the Q6_K/Q8_K kernel bounds are tested here, not machine-checked.
      </p>

      <div className="stat-grid gg-stats">
        <div className="stat">
          <div className="k">token IDs identical</div>
          <div className={`v ${facts.matched === facts.positions ? 'ok' : 'bad'}`}>
            {facts.matched}/{facts.positions}
          </div>
          <div className="sub">
            {facts.prompts.length} prompts × {facts.stepsPerPrompt} greedy steps
          </div>
        </div>
        <div className="stat">
          <div className="k">audit</div>
          <div className={`v ${audit.violations + audit.pickMismatches === 0 ? 'ok' : 'bad'}`}>
            {audit.violations} · {audit.pickMismatches}
          </div>
          <div className="sub">
            violations · pick mismatches, {audit.positions} positions
          </div>
        </div>
        <div className="stat">
          <div className="k">rows rescored</div>
          <div className="v accent">{audit.meanSurvivors.toFixed(2)}</div>
          <div className="sub">
            mean of {n0(g.head.v)} · worst bound use {(100 * audit.maxBoundUse).toFixed(1)}%
          </div>
        </div>
        <div className="stat">
          <div className="k">peak RAM</div>
          <div className="v warn">+{mbKib(pf.rssDeltaKb)}</div>
          <div className="sub">
            {gbKib(pf.maxDenseRssKb)} → {gbKib(pf.maxScreenRssKb)}
          </div>
        </div>
        <div className="stat">
          <div className="k">throughput</div>
          <div className="v warn">not established</div>
          <div className="sub">
            paired rounds {signed(pf.minGainPct)} … {signed(pf.maxGainPct)}
          </div>
        </div>
      </div>

      <Provenance g={g} />

      <div className="card gg-explorer">
        <ViewTabs view={view} onChange={setView} />
        <div
          role="tabpanel"
          id={`gg-panel-${view}`}
          aria-labelledby={`gg-tab-${view}`}
          className="gg-panel"
        >
          {view === 'ids' && <RolloutView g={g} />}
          {view === 'text' && <TextPairView g={g} />}
          {view === 'timing' && <TimingView g={g} />}
          {view === 'ram' && <RamView g={g} />}
        </div>
      </div>

      <div className="card">
        <h3>Audit run ({audit.prompts} prompts × {audit.steps} steps, CERTHEAD_AUDIT=1)</h3>
        <div className="stat-grid">
          {(
            [
              ['positions', n0(audit.positions), ''],
              ['bound violations', String(audit.violations), audit.violations === 0 ? 'ok' : 'bad'],
              ['pick mismatches', String(audit.pickMismatches), audit.pickMismatches === 0 ? 'ok' : 'bad'],
              ['worst bound use', `${(100 * audit.maxBoundUse).toFixed(2)}%`, ''],
              ['mean survivors', audit.meanSurvivors.toFixed(2), 'accent'],
              ['fallbacks', String(audit.fallbacks), ''],
              ['seed changed', String(audit.seedChanged), ''],
            ] as const
          ).map(([k, val, cls]) => (
            <div className="stat" key={k}>
              <div className="k">{k}</div>
              <div className={`v ${cls}`}>{val}</div>
            </div>
          ))}
        </div>
        <p className="hint">
          Per decoded token the audit build scores every row with the kernel, checks each certified interval and compares
          the pick with the stock argmax; “seed changed” counts positions where rescoring replaced the proxy’s top row.
          Source: <code>{RESULT_FILES.audit}</code>.
        </p>
      </div>

      <div className="note gg-legend">
        <Tag kind="recorded" /> llama.cpp processes on CPU, saved under <code>docs/results/</code>; this page only
        re-derives comparisons from them. <Tag kind="live" /> the Selection lab, Generate and Replay tabs run a
        TypeScript port on small models (pythia-14m, SmolLM2-135M) — not LFM3.
      </div>
    </section>
  )
}

export function GgufDemo() {
  const loaded = loadGguf()
  if (!loaded.ok) {
    return (
      <div className="note warn" role="alert">
        <b>LFM3 GGUF evidence could not be read:</b> {loaded.error}
      </div>
    )
  }
  return <GgufBody g={loaded.data} />
}

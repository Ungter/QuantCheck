/**
 * Facts for the LFM3 GGUF evidence view, computed from the recorded llama.cpp result files
 * (docs/results/gguf-*.json, demo-transcript.md). Pure functions over parsed data: nothing here
 * runs a model. Recorded summary flags are re-derived from the raw token arrays and the view shows
 * whether the two agree.
 */

export interface Step0 {
  best: number
  score: number
  /** Finite entries in the step-0 logits row (stock: whole vocabulary; screened: 1). */
  finite: number
}

export interface GreedyRun {
  promptIds: number[]
  tokens: number[]
  step0: Step0
}

export interface ScreenFile {
  prompts: number
  steps: number
  positions: number
  denseSeconds: number
  screenSeconds: number
  denseTokensPerSec: number
  screenTokensPerSec: number
  tokensIdentical: boolean
  differingPositions: number
  screenFiniteLogits: number[]
  step0ScoreMatchesDense: boolean
  denseRuns: GreedyRun[]
  screenRuns: GreedyRun[]
}

export interface PairedMode {
  seconds: number[]
  tokensPerSec: number[]
  peakRssKb: number[]
  tokens: number[][]
}

export interface PairedFile {
  prompts: number
  steps: number
  rounds: number
  positionsPerRun: number
  roundsWithIdenticalTokens: number
  roundGainPercent: number[]
  dense: PairedMode
  screen: PairedMode
  medianTokensPerSec: { dense: number; screen: number; ratio: number }
  medianRoundGainPercent: number
  maxPeakRssKb: { dense: number; screen: number }
}

export interface AuditFile {
  positions: number
  prompts: number
  steps: number
  violations: number
  pickMismatches: number
  maxBoundUse: number
  meanSurvivors: number
  fallbacks: number
  seedChanged: number
}

export const sameIds = (a: readonly number[], b: readonly number[]): boolean =>
  a.length === b.length && a.every((x, i) => x === b[i])

export function median(xs: readonly number[]): number {
  if (xs.length === 0) return NaN
  const s = [...xs].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2
}

/** KiB (as reported by /proc VmHWM) to decimal megabytes. */
export const kibToMb = (kib: number): number => (kib * 1024) / 1e6

export interface StepPair {
  step: number
  dense: number
  screen: number
  same: boolean
}

export interface PromptPair {
  index: number
  promptIds: number[]
  promptSame: boolean
  steps: StepPair[]
  mismatches: number
  step0: { dense: Step0; screen: Step0; bestSame: boolean; scoreSame: boolean }
}

export interface ScreenFacts {
  prompts: PromptPair[]
  stepsPerPrompt: number
  positions: number
  matched: number
  /** Recorded summary flags agree with the arrays recomputed here. */
  summaryAgrees: boolean
  vocab: number
  step0ScoresSame: boolean
  screenedOneFinite: boolean
}

export function screenFacts(s: ScreenFile): ScreenFacts {
  if (s.denseRuns.length !== s.screenRuns.length) throw new Error('dense/screen run counts differ')
  const prompts = s.denseRuns.map((d, index): PromptPair => {
    const c = s.screenRuns[index]!
    const n = Math.max(d.tokens.length, c.tokens.length)
    const steps: StepPair[] = []
    for (let i = 0; i < n; i++) {
      const dense = d.tokens[i] ?? -1
      const screen = c.tokens[i] ?? -1
      steps.push({ step: i + 1, dense, screen, same: dense === screen && dense >= 0 })
    }
    return {
      index,
      promptIds: d.promptIds,
      promptSame: sameIds(d.promptIds, c.promptIds),
      steps,
      mismatches: steps.filter((p) => !p.same).length,
      step0: {
        dense: d.step0,
        screen: c.step0,
        bestSame: d.step0.best === c.step0.best,
        scoreSame: d.step0.score === c.step0.score,
      },
    }
  })
  const positions = prompts.reduce((a, p) => a + p.steps.length, 0)
  const matched = positions - prompts.reduce((a, p) => a + p.mismatches, 0)
  const stepsPerPrompt = prompts[0]?.steps.length ?? 0
  return {
    prompts,
    stepsPerPrompt,
    positions,
    matched,
    summaryAgrees:
      s.positions === positions &&
      s.prompts === prompts.length &&
      s.tokensIdentical === (matched === positions) &&
      s.differingPositions === positions - matched,
    vocab: Math.max(...s.denseRuns.map((r) => r.step0.finite)),
    step0ScoresSame: prompts.every((p) => p.step0.bestSame && p.step0.scoreSame),
    screenedOneFinite: s.screenRuns.every((r) => r.step0.finite === 1),
  }
}

export interface PairedRound {
  round: number
  /** Alternating order, as in tools/gguf_paired_llama.py (even rounds start with stock). */
  order: 'stock first' | 'screened first'
  denseTps: number
  screenTps: number
  gainPct: number
  denseSeconds: number
  screenSeconds: number
  denseRssKb: number
  screenRssKb: number
  sameTokens: boolean
}

export interface PairedFacts {
  rounds: PairedRound[]
  medianGainPct: number
  ratioOfMedians: number
  minGainPct: number
  maxGainPct: number
  negativeRounds: number
  identicalRounds: number
  sameAcrossRounds: boolean
  maxDenseRssKb: number
  maxScreenRssKb: number
  rssDeltaKb: number
  /** Recorded summary fields agree with values recomputed from the per-round arrays. */
  summaryAgrees: boolean
}

export function pairedFacts(p: PairedFile): PairedFacts {
  const rounds = p.dense.tokensPerSec.map((denseTps, round): PairedRound => {
    const screenTps = p.screen.tokensPerSec[round] ?? NaN
    return {
      round: round + 1,
      order: round % 2 === 0 ? 'stock first' : 'screened first',
      denseTps,
      screenTps,
      gainPct: (screenTps / denseTps - 1) * 100,
      denseSeconds: p.dense.seconds[round] ?? NaN,
      screenSeconds: p.screen.seconds[round] ?? NaN,
      denseRssKb: p.dense.peakRssKb[round] ?? NaN,
      screenRssKb: p.screen.peakRssKb[round] ?? NaN,
      sameTokens: sameIds(p.dense.tokens[round] ?? [], p.screen.tokens[round] ?? []),
    }
  })
  const gains = rounds.map((r) => r.gainPct)
  const medianGainPct = median(gains)
  const ratioOfMedians = median(rounds.map((r) => r.screenTps)) / median(rounds.map((r) => r.denseTps))
  const maxDenseRssKb = Math.max(...rounds.map((r) => r.denseRssKb))
  const maxScreenRssKb = Math.max(...rounds.map((r) => r.screenRssKb))
  const identicalRounds = rounds.filter((r) => r.sameTokens).length
  const first = p.dense.tokens[0] ?? []
  const close = (a: number, b: number) => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b))
  return {
    rounds,
    medianGainPct,
    ratioOfMedians,
    minGainPct: Math.min(...gains),
    maxGainPct: Math.max(...gains),
    negativeRounds: gains.filter((g) => g < 0).length,
    identicalRounds,
    sameAcrossRounds: [...p.dense.tokens, ...p.screen.tokens].every((t) => sameIds(t, first)),
    maxDenseRssKb,
    maxScreenRssKb,
    rssDeltaKb: maxScreenRssKb - maxDenseRssKb,
    summaryAgrees:
      p.roundsWithIdenticalTokens === identicalRounds &&
      close(p.medianRoundGainPercent, medianGainPct) &&
      close(p.medianTokensPerSec.ratio, ratioOfMedians) &&
      p.maxPeakRssKb.dense === maxDenseRssKb &&
      p.maxPeakRssKb.screen === maxScreenRssKb &&
      gains.every((g, i) => close(p.roundGainPercent[i] ?? NaN, g)),
  }
}

/** The paired runs replay the first `prompts` prompts of the 16-prompt run back to back. */
export function pairedMatchesScreenRun(p: PairedFile, s: ScreenFile): boolean {
  const expected = s.denseRuns.slice(0, p.prompts).flatMap((r) => r.tokens)
  return [...p.dense.tokens, ...p.screen.tokens].every((t) => sameIds(t, expected))
}

export interface TranscriptEntry {
  prompt: string
  dense: string
  screened: string
  /** The transcript's own "identical token IDs" line. */
  identical: boolean
  tokens: number
}

export interface Transcript {
  ggufFile: string
  ggufRevision: string
  llamaCommit: string
  env: string
  entries: TranscriptEntry[]
  conclusion: string
}

/** Parse a Python str repr ('…' or "…") as written by tools/gguf_demo.py. */
export function parsePyRepr(src: string): string {
  const s = src.trim()
  const q = s[0]
  if ((q !== "'" && q !== '"') || s[s.length - 1] !== q || s.length < 2) {
    throw new Error(`not a Python string literal: ${s.slice(0, 40)}`)
  }
  let out = ''
  for (let i = 1; i < s.length - 1; i++) {
    const c = s[i]!
    if (c !== '\\') {
      out += c
      continue
    }
    const e = s[++i]
    const hex = (n: number) => {
      const h = s.slice(i + 1, i + 1 + n)
      if (!/^[0-9a-fA-F]+$/.test(h) || h.length !== n) throw new Error(`bad escape \\${e}${h}`)
      i += n
      return String.fromCodePoint(parseInt(h, 16))
    }
    switch (e) {
      case 'n': out += '\n'; break
      case 'r': out += '\r'; break
      case 't': out += '\t'; break
      case '\\': out += '\\'; break
      case "'": out += "'"; break
      case '"': out += '"'; break
      case 'x': out += hex(2); break
      case 'u': out += hex(4); break
      case 'U': out += hex(8); break
      default: throw new Error(`unsupported escape \\${e ?? ''}`)
    }
  }
  return out
}

export function parseTranscript(md: string): Transcript {
  const text = md.replace(/\r\n/g, '\n')
  const pick = (re: RegExp, what: string) => {
    const m = re.exec(text)
    if (!m?.[1]) throw new Error(`transcript: missing ${what}`)
    return m[1]
  }
  const entries: TranscriptEntry[] = []
  const sections = text.split(/^## Prompt \d+\n/m).slice(1)
  for (const sec of sections) {
    const fence = /^```\n([\s\S]*?)\n```$/m.exec(sec)
    const dense = /^- dense: (.*)$/m.exec(sec)
    const screened = /^- screened: (.*)$/m.exec(sec)
    const same = /^- identical token IDs: (True|False) \((\d+) tokens\)$/m.exec(sec)
    if (!fence || !dense || !screened || !same) throw new Error('transcript: malformed prompt section')
    entries.push({
      prompt: fence[1]!,
      dense: parsePyRepr(dense[1]!),
      screened: parsePyRepr(screened[1]!),
      identical: same[1] === 'True',
      tokens: Number(same[2]),
    })
  }
  const last = text.trim().split('\n').pop() ?? ''
  return {
    ggufFile: pick(/`([^`]+\.gguf)`/, 'GGUF file'),
    ggufRevision: pick(/revision `([0-9a-f]{40})`/, 'GGUF revision'),
    llamaCommit: pick(/llama\.cpp `([0-9a-f]{40})`/, 'llama.cpp commit'),
    env: pick(/\(`(CERTHEAD_SCREEN=[^`]+)`\)/, 'screen switch'),
    entries,
    conclusion: last.startsWith('## ') || last.startsWith('- ') ? '' : last,
  }
}

export interface TextCheck {
  prompt: boolean
  dense: boolean
  screened: boolean
}

/**
 * Decode the recorded IDs of the matching 16-prompt run (same prompt order: both tools take the
 * first prompts of the fixture set) and compare with the transcript text.
 */
export function checkTranscript(t: Transcript, s: ScreenFile, decode: (ids: number[]) => string): TextCheck[] {
  // A piece missing from the vocabulary subset fails the check instead of throwing.
  const equals = (ids: number[], text: string) => {
    try {
      return decode(ids) === text
    } catch {
      return false
    }
  }
  return t.entries.map((e, i) => {
    const d = s.denseRuns[i]
    const c = s.screenRuns[i]
    if (!d || !c) return { prompt: false, dense: false, screened: false }
    return {
      prompt: equals(d.promptIds, e.prompt),
      dense: equals(d.tokens, e.dense),
      screened: equals(c.tokens, e.screened),
    }
  })
}

/** Make whitespace visible in a single decoded token piece. */
export function showPiece(piece: string): string {
  return piece.replace(/ /g, '·').replace(/\n/g, '⏎').replace(/\t/g, '⇥')
}

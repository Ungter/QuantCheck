/**
 * Recorded LFM3 GGUF evidence, bundled at build time from the checked-in result files.
 * Nothing here runs inference: the browser only re-derives comparisons from these files.
 */
import { BpeTokenizer } from '@core/model/tokenizer.ts'
import screenJson from '../../../docs/results/gguf-screen-llama.json'
import pairedJson from '../../../docs/results/gguf-paired-llama.json'
import auditJson from '../../../docs/results/gguf-audit-llama.json'
import headJson from '../../../docs/results/gguf-screen.json'
import transcriptMd from '../../../docs/results/demo-transcript.md?raw'
import vocabJson from '../data/lfm3-vocab.json'
import {
  checkTranscript,
  pairedFacts,
  pairedMatchesScreenRun,
  parseTranscript,
  screenFacts,
  type AuditFile,
  type PairedFacts,
  type PairedFile,
  type ScreenFacts,
  type ScreenFile,
  type TextCheck,
  type Transcript,
} from './gguf.ts'

export const RESULT_FILES = {
  screen: 'docs/results/gguf-screen-llama.json',
  paired: 'docs/results/gguf-paired-llama.json',
  audit: 'docs/results/gguf-audit-llama.json',
  transcript: 'docs/results/demo-transcript.md',
  head: 'docs/results/gguf-screen.json',
} as const

interface VocabFile {
  source: { model: string; revision: string; file: string; sha256: string; generator: string }
  pieces: Record<string, string>
  added: Record<string, string>
}

export interface GgufEvidence {
  screen: ScreenFile
  paired: PairedFile
  audit: AuditFile
  transcript: Transcript
  facts: ScreenFacts
  pairedFacts: PairedFacts
  pairedMatchesScreenRun: boolean
  textChecks: TextCheck[]
  head: { v: number; d: number; bits: number }
  vocabSource: VocabFile['source']
  /** Text for one token ID, or null when the ID is not in the bundled vocabulary subset. */
  piece: (id: number) => string | null
  /** Text for a token sequence; unknown IDs render as ⟨#id⟩. */
  text: (ids: readonly number[]) => string
}

function build(): GgufEvidence {
  const vocab = vocabJson as unknown as VocabFile
  const tokenizer = new BpeTokenizer(
    Object.entries(vocab.pieces).map(([id, piece]): [string, number] => [piece, Number(id)]),
    [],
    Object.entries(vocab.added).map(([id, content]) => ({ id: Number(id), content, special: true })),
  )
  const known = (id: number) => String(id) in vocab.pieces || String(id) in vocab.added
  const text = (ids: readonly number[]) => {
    let out = ''
    let run: number[] = []
    const flush = () => {
      if (run.length) out += tokenizer.decode(run)
      run = []
    }
    for (const id of ids) {
      if (known(id)) run.push(id)
      else {
        flush()
        out += `⟨#${id}⟩`
      }
    }
    flush()
    return out
  }
  const screen = screenJson as unknown as ScreenFile
  const paired = pairedJson as unknown as PairedFile
  const transcript = parseTranscript(transcriptMd)
  return {
    screen,
    paired,
    audit: auditJson as unknown as AuditFile,
    transcript,
    facts: screenFacts(screen),
    pairedFacts: pairedFacts(paired),
    pairedMatchesScreenRun: pairedMatchesScreenRun(paired, screen),
    textChecks: checkTranscript(transcript, screen, (ids) => tokenizer.decode(ids)),
    head: { v: headJson.v, d: headJson.d, bits: headJson.bits },
    vocabSource: vocab.source,
    piece: (id) => (known(id) ? tokenizer.decode([id]) : null),
    text,
  }
}

let cached: { ok: true; data: GgufEvidence } | { ok: false; error: string } | null = null

/** Parse once; a malformed result file becomes an error message instead of breaking the app. */
export function loadGguf() {
  if (!cached) {
    try {
      cached = { ok: true, data: build() }
    } catch (err) {
      cached = { ok: false, error: err instanceof Error ? err.message : String(err) }
    }
  }
  return cached
}

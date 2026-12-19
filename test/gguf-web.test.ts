import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { BpeTokenizer } from '../src/model/tokenizer.ts'
import {
  checkTranscript,
  kibToMb,
  median,
  pairedFacts,
  pairedMatchesScreenRun,
  parsePyRepr,
  parseTranscript,
  screenFacts,
  type AuditFile,
  type PairedFile,
  type ScreenFile,
} from '../web/src/lib/gguf.ts'

const json = <T>(p: string): T => JSON.parse(readFileSync(p, 'utf8')) as T
const screen = json<ScreenFile>('docs/results/gguf-screen-llama.json')
const paired = json<PairedFile>('docs/results/gguf-paired-llama.json')
const audit = json<AuditFile>('docs/results/gguf-audit-llama.json')
const transcriptMd = readFileSync('docs/results/demo-transcript.md', 'utf8')
const vocab = json<{ pieces: Record<string, string>; added: Record<string, string> }>('web/src/data/lfm3-vocab.json')
const tokenizer = new BpeTokenizer(
  Object.entries(vocab.pieces).map(([id, piece]) => [piece, Number(id)]),
  [],
  Object.entries(vocab.added).map(([id, content]) => ({ id: Number(id), content, special: true })),
)

test('gguf view: screen facts recomputed from the recorded arrays', () => {
  const f = screenFacts(screen)
  assert.equal(f.prompts.length, screen.prompts)
  assert.equal(f.positions, screen.prompts * screen.steps)
  assert.equal(f.stepsPerPrompt, screen.steps)
  assert.equal(f.summaryAgrees, true)
  assert.equal(f.vocab, 128000)
  assert.equal(f.screenedOneFinite, true)
  assert.ok(f.prompts.every((p) => p.promptSame))
})

test('gguf view: a changed token is counted and the summary no longer agrees', () => {
  const tampered: ScreenFile = structuredClone(screen)
  tampered.screenRuns[2]!.tokens[5]! += 1
  const f = screenFacts(tampered)
  assert.equal(f.positions - f.matched, 1)
  assert.equal(f.prompts[2]!.mismatches, 1)
  assert.equal(f.prompts[2]!.steps[5]!.same, false)
  assert.equal(f.summaryAgrees, false)
})

test('gguf view: paired facts match the recorded summary', () => {
  const f = pairedFacts(paired)
  assert.equal(f.rounds.length, paired.rounds)
  assert.equal(f.summaryAgrees, true)
  assert.equal(f.rounds[0]!.order, 'stock first')
  assert.equal(f.rounds[1]!.order, 'screened first')
  assert.equal(f.rssDeltaKb, paired.maxPeakRssKb.screen - paired.maxPeakRssKb.dense)
  assert.equal(pairedMatchesScreenRun(paired, screen), true)
  const tampered: PairedFile = structuredClone(paired)
  tampered.screen.tokens[1]![0]! += 1
  assert.equal(pairedFacts(tampered).identicalRounds, paired.rounds - 1)
  assert.equal(pairedMatchesScreenRun(tampered, screen), false)
})

test('gguf view: transcript parses and the recorded IDs decode to its text', () => {
  const t = parseTranscript(transcriptMd)
  assert.equal(t.ggufFile, 'LFM3-1.7B-Q4_K_M.gguf')
  assert.match(t.llamaCommit, /^e922afc6/)
  assert.equal(t.env, 'CERTHEAD_SCREEN=1')
  assert.equal(t.entries.length, 3)
  assert.ok(t.entries.every((e) => e.identical && e.tokens === screen.steps))
  const checks = checkTranscript(t, screen, (ids) => tokenizer.decode(ids))
  assert.deepEqual(checks, t.entries.map(() => ({ prompt: true, dense: true, screened: true })))
})

test('gguf view: helpers', () => {
  assert.equal(parsePyRepr(`' a\\n\\'b\\' \\xe9\\u00e9'`), " a\n'b' éé")
  assert.equal(parsePyRepr(`"it's"`), "it's")
  assert.throws(() => parsePyRepr('nope'))
  assert.equal(median([3, 1, 2]), 2)
  assert.equal(median([4, 1, 2, 3]), 2.5)
  assert.equal(kibToMb(1000), 1.024)
  assert.equal(audit.positions, audit.prompts * audit.steps)
})

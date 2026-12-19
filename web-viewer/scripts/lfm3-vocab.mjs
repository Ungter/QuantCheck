// Build web/src/data/lfm3-vocab.json: the LFM3 tokenizer pieces (byte-level BPE strings) for
// every token ID that appears in the recorded GGUF results, so the browser can turn the recorded
// IDs into text without shipping the full 128k-entry vocabulary. Read-only on its inputs.
//
// Usage (repo root): node web/scripts/lfm3-vocab.mjs [path/to/tokenizer.json]
// Default path is the HF snapshot that tools/gguf_demo.py decodes the transcript with (on
// Windows the snapshot entry is a WSL symlink: pass the blob path or run this under WSL).
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'

const META = 'cache/lfm3/meta.json'
const meta = existsSync(META) ? JSON.parse(readFileSync(META, 'utf8')) : null
const model = meta?.model ?? 'LiquidAI/LFM3-1.7B'
const revision = meta?.revision ?? 'f72dfe953f534820b0cbbbff63b003fd2d43ced5'
const tokenizerPath =
  process.argv[2] ?? `cache/hf/models--${model.replace('/', '--')}/snapshots/${revision}/tokenizer.json`

const raw = readFileSync(tokenizerPath)
const tok = JSON.parse(raw.toString('utf8'))
if (tok.model?.type !== 'BPE' || tok.decoder?.type !== 'ByteLevel') {
  throw new Error(`${tokenizerPath}: expected a byte-level BPE tokenizer`)
}

const pieceById = new Map(Object.entries(tok.model.vocab).map(([piece, id]) => [id, piece]))
const addedById = new Map((tok.added_tokens ?? []).map((a) => [a.id, a.content]))

const ids = new Set()
const add = (id) => {
  if (!Number.isInteger(id) || id < 0) throw new Error(`bad token id ${id}`)
  ids.add(id)
}
const screen = JSON.parse(readFileSync('docs/results/gguf-screen-llama.json', 'utf8'))
for (const run of [...screen.denseRuns, ...screen.screenRuns]) {
  run.promptIds.forEach(add)
  run.tokens.forEach(add)
  add(run.step0.best)
}
const paired = JSON.parse(readFileSync('docs/results/gguf-paired-llama.json', 'utf8'))
for (const mode of [paired.dense, paired.screen]) for (const round of mode.tokens) round.forEach(add)

const pieces = {}
const added = {}
for (const id of [...ids].sort((a, b) => a - b)) {
  if (addedById.has(id)) added[id] = addedById.get(id)
  else if (pieceById.has(id)) pieces[id] = pieceById.get(id)
  else throw new Error(`token id ${id} is not in ${tokenizerPath}`)
}

const out = {
  source: {
    model,
    revision,
    file: 'tokenizer.json',
    sha256: createHash('sha256').update(raw).digest('hex'),
    generator: 'web/scripts/lfm3-vocab.mjs',
    inputs: ['docs/results/gguf-screen-llama.json', 'docs/results/gguf-paired-llama.json'],
  },
  pieces,
  added,
}
writeFileSync('web/src/data/lfm3-vocab.json', JSON.stringify(out, null, 1) + '\n')
console.log(`wrote web/src/data/lfm3-vocab.json: ${Object.keys(pieces).length} pieces, ${Object.keys(added).length} added`)

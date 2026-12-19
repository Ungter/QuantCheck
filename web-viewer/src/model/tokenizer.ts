/**
 * Byte-level BPE tokenizer for GPT-NeoX (pythia): the GPT-2 pretokenizer
 * regex, GPT-2 byte-to-unicode table, and the model's own vocab + merge
 * ranks. Verified against tokenizer fixtures emitted by tools/extract.py.
 */

const PRETOKEN = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu

/** GPT-2 byte-to-unicode table, indexed BY BYTE VALUE. */
function bytesToUnicode(): string[] {
  const out = new Array<string>(256)
  let n = 0
  for (let b = 0; b < 256; b++) {
    const direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
    out[b] = String.fromCharCode(direct ? b : 256 + n++)
  }
  return out
}

const BYTE_ENC = bytesToUnicode()
const BYTE_DEC = new Map<string, number>(BYTE_ENC.map((c, b) => [c, b]))

export interface AddedToken {
  id: number
  content: string
  special: boolean
}

function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

export class BpeTokenizer {
  private readonly vocab: Map<string, number>
  private readonly inverse: Map<number, string>
  private readonly ranks: Map<string, number>
  private readonly added: AddedToken[]
  private readonly addedRe: RegExp | null
  private readonly cache = new Map<string, string[]>()

  private readonly addedById: Map<number, string>

  constructor(vocabEntries: [string, number][], merges: string[], added: AddedToken[] = []) {
    this.vocab = new Map(vocabEntries)
    this.inverse = new Map(vocabEntries.map(([t, i]) => [i, t]))
    this.addedById = new Map(added.map((a) => [a.id, a.content]))
    this.ranks = new Map(merges.map((m, i) => [m, i]))
    // longest literal first so '   ' wins over '  '
    this.added = [...added].sort((a, b) => b.content.length - a.content.length)
    this.addedRe = this.added.length
      ? new RegExp(this.added.map((a) => escapeRe(a.content)).join('|'), 'g')
      : null
  }

  static async fromUrls(vocabUrl: string, mergesUrl: string, added: AddedToken[] = []): Promise<BpeTokenizer> {
    const [vocab, mergesText] = await Promise.all([
      fetch(vocabUrl).then((r) => {
        if (!r.ok) throw new Error(`${vocabUrl}: HTTP ${r.status}`)
        return r.json() as Promise<Record<string, number>>
      }),
      fetch(mergesUrl).then((r) => {
        if (!r.ok) throw new Error(`${mergesUrl}: HTTP ${r.status}`)
        return r.text()
      }),
    ])
    const merges = mergesText
      .split('\n')
      .filter((l) => l.length > 0 && !l.startsWith('#version'))
      .map((l) => l.trimEnd())
    return new BpeTokenizer(Object.entries(vocab), merges, added)
  }

  private bpe(token: string): string[] {
    const hit = this.cache.get(token)
    if (hit) return hit
    const word = [...token]
    if (word.length < 2) {
      this.cache.set(token, word)
      return word
    }
    for (;;) {
      let bestRank = Infinity
      let bestPair = ''
      for (let i = 0; i + 1 < word.length; i++) {
        // rank keys are space-joined pairs ("h e"); symbols never contain a
        // literal space (byte 32 maps to 'Ġ' in the byte alphabet)
        const pair = `${word[i]!} ${word[i + 1]!}`
        const rank = this.ranks.get(pair)
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank
          bestPair = pair
        }
      }
      if (bestRank === Infinity) break
      const [left, right] = bestPair.split(' ') as [string, string]
      const joined = left + right
      const merged: string[] = []
      for (let i = 0; i < word.length; i++) {
        if (i + 1 < word.length && word[i] === left && word[i + 1] === right) {
          merged.push(joined)
          i++
        } else {
          merged.push(word[i]!)
        }
      }
      word.length = 0
      word.push(...merged)
      if (word.length < 2) break
    }
    this.cache.set(token, word)
    return word
  }

  encode(text: string): number[] {
    const ids: number[] = []
    const normalized = text.normalize('NFC')
    // the reference tokenizer normalizes NFC before byte encoding;
    // added tokens (whitespace runs, <|endoftext|>) match literally first
    if (this.addedRe) {
      let last = 0
      for (const m of normalized.matchAll(this.addedRe)) {
        this.encodeBpe(normalized.slice(last, m.index), ids)
        ids.push(this.added.find((a) => a.content === m[0])!.id)
        last = m.index + m[0].length
      }
      this.encodeBpe(normalized.slice(last), ids)
    } else {
      this.encodeBpe(normalized, ids)
    }
    return ids
  }

  private encodeBpe(text: string, ids: number[]): void {
    if (text.length === 0) return
    // canonical ByteLevel order: regex-split the RAW text (real spaces), then
    // byte-encode each chunk (' *' -> 'Ġ*'), then BPE per chunk
    for (const part of text.match(PRETOKEN) ?? [text]) {
      const bytes = new TextEncoder().encode(part)
      const token = Array.from(bytes, (b) => BYTE_ENC[b]!).join('')
      for (const sym of this.bpe(token)) {
        const id = this.vocab.get(sym)
        if (id === undefined) throw new Error(`token symbol not in vocab: ${JSON.stringify(sym)}`)
        ids.push(id)
      }
    }
  }

  decode(ids: number[]): string {
    let out = ''
    let bytes: number[] = []
    const decoder = new TextDecoder('utf-8', { fatal: false })
    const flush = () => {
      if (bytes.length > 0) {
        out += decoder.decode(new Uint8Array(bytes))
        bytes = []
      }
    }
    for (const id of ids) {
      const addedContent = this.addedById.get(id)
      if (addedContent !== undefined) {
        flush()
        out += addedContent
        continue
      }
      const tok = this.inverse.get(id)
      if (tok === undefined) throw new Error(`id not in vocab: ${id}`)
      for (const ch of tok) {
        const b = BYTE_DEC.get(ch)
        if (b === undefined) throw new Error(`char not in byte alphabet: ${JSON.stringify(ch)}`)
        bytes.push(b)
      }
    }
    flush()
    return out
  }
}

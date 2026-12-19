"""Read the tied Q6_K head directly out of the official LFM3-1.7B Q4_K_M GGUF.

Roadmap step 6: load the official GGUF unchanged, validate the block layout of
`token_embd.weight` (Q6_K, 128000 x 2048 = 8 blocks of 256 per row, 210 bytes per
block), and dequantize it with llama.cpp's own dequantize_row_q6_K formula
(ggml/src/ggml-quants.c, pinned checkout e922afc6eaafefa3aafe1ef5a806643171b46841).

Usage: python tools/gguf_q6k.py [--gguf PATH] [--out cache/gguf/head.f32]
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

GGUF_MAGIC = b'GGUF'
Q6_K = 14
QK_K = 256
BLOCK_Q6_K = 210  # ql[128] + qh[64] + scales[16] + d[2]


class Reader:
    def __init__(self, buf):
        self.buf = buf
        self.pos = 0

    def u32(self):
        v = struct.unpack_from('<I', self.buf, self.pos)[0]
        self.pos += 4
        return v

    def u64(self):
        v = struct.unpack_from('<Q', self.buf, self.pos)[0]
        self.pos += 8
        return v

    def i64(self):
        v = struct.unpack_from('<q', self.buf, self.pos)[0]
        self.pos += 8
        return v

    def string(self):
        n = self.u64()
        s = self.buf[self.pos:self.pos + n].decode('utf-8')
        self.pos += n
        return s

    def value(self, t):
        if t == 0:
            v = self.buf[self.pos]; self.pos += 1; return bool(v)
        if t == 1:
            v = self.buf[self.pos]; self.pos += 1; return int(v)
        if t == 2:
            v = struct.unpack_from('<h', self.buf, self.pos)[0]; self.pos += 2; return v
        if t == 3:
            v = struct.unpack_from('<H', self.buf, self.pos)[0]; self.pos += 2; return v
        if t == 4:
            v = struct.unpack_from('<i', self.buf, self.pos)[0]; self.pos += 4; return v
        if t == 5:
            v = struct.unpack_from('<I', self.buf, self.pos)[0]; self.pos += 4; return v
        if t == 6:
            v = struct.unpack_from('<f', self.buf, self.pos)[0]; self.pos += 4; return v
        if t == 7:
            v = self.buf[self.pos]; self.pos += 1; return bool(v)
        if t == 8:
            return self.string()
        if t == 9:
            at = self.u32()
            n = self.u64()
            return [self.value(at) for _ in range(n)]
        if t == 10:
            v = struct.unpack_from('<q', self.buf, self.pos)[0]; self.pos += 8; return v
        if t == 11:
            v = struct.unpack_from('<Q', self.buf, self.pos)[0]; self.pos += 8; return v
        if t == 12:
            v = struct.unpack_from('<d', self.buf, self.pos)[0]; self.pos += 8; return v
        raise ValueError(f'unknown gguf type {t}')


def parse(path):
    buf = Path(path).read_bytes()
    r = Reader(buf)
    assert buf[:4] == GGUF_MAGIC, 'not a GGUF file'
    r.pos = 4
    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    meta = {}
    for _ in range(n_kv):
        key = r.string()
        t = r.u32()
        meta[key] = r.value(t)
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        ttype = r.u32()
        off = r.u64()
        tensors.append({'name': name, 'dims': dims, 'type': ttype, 'offset': off})
    align = meta.get('general.alignment', 32)
    data_off = (r.pos + align - 1) // align * align
    return version, meta, tensors, data_off, buf


def dequant_q6k(raw, n_rows, d):
    """llama.cpp dequantize_row_q6_K over n_rows rows of d elements (d % 256 == 0)."""
    assert d % QK_K == 0
    nb = d // QK_K
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows * nb, BLOCK_Q6_K)
    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    sc = blocks[:, 192:208].view(np.int8)
    dscale = blocks[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(-1)
    out = np.empty((n_rows * nb, QK_K), dtype=np.float32)
    for n in (0, 1):
        ql_h = ql[:, n * 64:(n + 1) * 64]
        qh_h = qh[:, n * 32:(n + 1) * 32]
        sc_h = sc[:, n * 8:(n + 1) * 8]
        for l in range(32):
            is_ = l // 16
            q1 = ((ql_h[:, l] & 0xF) | ((qh_h[:, l] >> 0 & 3) << 4)).astype(np.int16) - 32
            q2 = ((ql_h[:, l + 32] & 0xF) | ((qh_h[:, l] >> 2 & 3) << 4)).astype(np.int16) - 32
            q3 = ((ql_h[:, l] >> 4) | ((qh_h[:, l] >> 4 & 3) << 4)).astype(np.int16) - 32
            q4 = ((ql_h[:, l + 32] >> 4) | ((qh_h[:, l] >> 6 & 3) << 4)).astype(np.int16) - 32
            base = n * 128
            out[:, base + l] = dscale * sc_h[:, is_ + 0].astype(np.float32) * q1
            out[:, base + l + 32] = dscale * sc_h[:, is_ + 2].astype(np.float32) * q2
            out[:, base + l + 64] = dscale * sc_h[:, is_ + 4].astype(np.float32) * q3
            out[:, base + l + 96] = dscale * sc_h[:, is_ + 6].astype(np.float32) * q4
    return out.reshape(n_rows, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--out', default='cache/gguf/head.f32')
    ap.add_argument('--meta-out', default='cache/gguf/head.meta.json')
    args = ap.parse_args()
    version, meta, tensors, data_off, buf = parse(args.gguf)
    names = [t['name'] for t in tensors]
    head = next(t for t in tensors if t['name'] == 'token_embd.weight')
    has_output = 'output.weight' in names
    d0, d1 = head['dims'][0], head['dims'][1]
    assert head['type'] == Q6_K, f"token_embd.weight is type {head['type']}, expected Q6_K ({Q6_K})"
    assert (d0, d1) == (2048, 128000), head['dims']
    nb = d0 // QK_K
    nbytes = d1 * nb * BLOCK_Q6_K
    start = data_off + head['offset']
    raw = buf[start:start + nbytes]
    assert len(raw) == nbytes
    print(f'gguf v{version}: {len(tensors)} tensors, token_embd.weight Q6_K {d1}x{d0} '
          f'({nb} blocks/row, {BLOCK_Q6_K} B/block, {nbytes / 1e6:.1f} MB), '
          f'output.weight present: {has_output}')
    headf = dequant_q6k(raw, d1, d0)
    headf.tofile(args.out)
    info = {
        'gguf': args.gguf, 'version': version, 'architecture': meta.get('general.architecture'),
        'tied': not has_output, 'v': d1, 'd': d0, 'type': 'Q6_K', 'blocksPerRow': nb,
        'bytesPerBlock': BLOCK_Q6_K, 'tensorBytes': nbytes, 'tensors': len(tensors),
        'nVocab': meta.get('lfm3.vocab_size', meta.get('tokenizer.ggml.tokens') and len(meta['tokenizer.ggml.tokens'])),
        'meta': {k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))},
    }
    Path(args.meta_out).write_text(json.dumps(info, indent=1), encoding='utf-8')
    print(f'dequantized -> {args.out}')


if __name__ == '__main__':
    main()

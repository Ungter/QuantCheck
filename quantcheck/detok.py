"""Decode token ids to text with a GGUF model's own vocabulary (display only).

Flagged flips and regressions are shown as words, not token ids. The vocabulary
comes from `tokenizer.ggml.tokens` (gguf_meta.py). GPT-2 byte-level BPE
(U+0120 = space, U+010A = newline, see bytes_to_unicode) and SentencePiece
pieces (U+2581 = space, `<0xXX>` = byte) are both handled; anything that is not
a byte-level piece (special tokens such as <|im_start|>) is emitted verbatim.
Fail closed: an unknown token id or a model without a token table raises
DetokError.
"""
import re
from pathlib import Path

from . import gguf_meta

_BYTE_TOKEN = re.compile(r'<0x([0-9A-Fa-f]{2})>')


class DetokError(RuntimeError):
    """The vocabulary is missing or a token id cannot be decoded."""


def _bytes_to_unicode():
    """GPT-2 byte <-> printable unicode table, inverted to unicode char -> byte."""
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + \
        list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_CHAR_TO_BYTE = _bytes_to_unicode()


def load_vocab(model_path):
    """A GGUF token table or the native local tokenizer for a checkpoint."""
    if Path(model_path).is_dir():
        from .checkpoints import tokenizer_for
        return tokenizer_for(model_path)
    try:
        meta = gguf_meta.read_metadata(model_path, ['tokenizer.ggml.tokens'])
    except gguf_meta.GgufError as exc:
        raise DetokError(str(exc)) from None
    tokens = meta.get('tokenizer.ggml.tokens')
    if not isinstance(tokens, list) or not tokens:
        raise DetokError(f'{model_path}: GGUF has no tokenizer.ggml.tokens')
    return tokens


def decode(vocab, ids):
    """Token ids -> text. Raises DetokError on an invalid id or vocabulary."""
    if not isinstance(vocab, list) and hasattr(vocab, 'get_vocab'):
        try:
            return vocab.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except (ValueError, TypeError, OverflowError) as exc:
            raise DetokError(str(exc)) from None
    if not isinstance(vocab, list) or not vocab:
        raise DetokError('empty vocabulary')
    if not isinstance(ids, (list, tuple)):
        raise DetokError('token ids must be a list')
    out = []
    buf = bytearray()

    def flush():
        if buf:
            out.append(buf.decode('utf-8', 'replace'))
            buf.clear()

    for i, tid in enumerate(ids):
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise DetokError(f'token id at {i} is not an integer: {tid!r}')
        if not 0 <= tid < len(vocab):
            raise DetokError(f'token id {tid} out of range (vocab size {len(vocab)})')
        s = vocab[tid]
        if not isinstance(s, str):
            raise DetokError(f'vocab entry {tid} is not a string')
        m = _BYTE_TOKEN.fullmatch(s)
        if m:
            buf.append(int(m.group(1), 16))
            continue
        mapped = []
        ok = bool(s)
        for ch in s:
            if ch == '\u2581':        # SentencePiece space marker
                mapped.append(0x20)
                continue
            b = _CHAR_TO_BYTE.get(ch)
            if b is None:
                ok = False
                break
            mapped.append(b)
        if ok:
            buf.extend(mapped)
        else:
            flush()
            out.append(s)
    flush()
    return ''.join(out)

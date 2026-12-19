"""Minimal GGUF metadata reader (no third-party dependencies).

Only the key/value header is parsed: enough to read a model's chat template
and the BOS/EOS token strings. Fail closed: bad magic, truncated file, an
unknown value type or an implausible string length raises GgufError.
"""
import struct

GGUF_MAGIC = 0x46554747   # "GGUF" little-endian
GGUF_VERSIONS = (1, 2, 3)

_SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
_SCALAR_SIZE = {t: struct.calcsize('<' + fmt) for t, fmt in _SCALAR.items()}
TYPE_STRING = 8
TYPE_ARRAY = 9
MAX_STRING_BYTES = 1 << 26


class GgufError(RuntimeError):
    """The file is not a readable GGUF or its metadata is malformed."""


class _Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise GgufError('unexpected end of file in GGUF metadata')
        return b

    def unpack(self, fmt):
        return struct.unpack('<' + fmt, self.read(struct.calcsize('<' + fmt)))[0]

    def string(self):
        n = self.unpack('Q')
        if n > MAX_STRING_BYTES:
            raise GgufError(f'string length {n} is implausible')
        return self.read(n).decode('utf-8', 'strict')


def _read_value(r, vtype, keep):
    if vtype in _SCALAR:
        return r.unpack(_SCALAR[vtype])
    if vtype == TYPE_STRING:
        return r.string()
    if vtype == TYPE_ARRAY:
        etype = r.unpack('I')
        count = r.unpack('Q')
        if etype in _SCALAR:
            size = _SCALAR_SIZE[etype] * count
            if keep:
                fmt = _SCALAR[etype]
                return [r.unpack(fmt) for _ in range(count)]
            r.f.seek(size, 1)
            return None
        if etype == TYPE_STRING:
            if not keep:
                for _ in range(count):
                    r.f.seek(r.unpack('Q'), 1)
                return None
            return [r.string() for _ in range(count)]
        raise GgufError(f'unsupported array element type {etype}')
    raise GgufError(f'unsupported metadata value type {vtype}')


def read_metadata(path, keys):
    """Read the requested GGUF metadata keys -> {key: value} (missing keys omitted)."""
    wanted = set(keys)
    out = {}
    try:
        with open(path, 'rb') as f:
            r = _Reader(f)
            magic = r.unpack('I')
            if magic != GGUF_MAGIC:
                raise GgufError(f'{path}: not a GGUF file (magic 0x{magic:08x})')
            version = r.unpack('I')
            if version not in GGUF_VERSIONS:
                raise GgufError(f'{path}: unsupported GGUF version {version}')
            count_fmt = 'I' if version == 1 else 'Q'
            r.unpack(count_fmt)          # tensor count
            n_kv = r.unpack(count_fmt)
            for _ in range(n_kv):
                key = r.string()
                vtype = r.unpack('I')
                keep = key in wanted
                val = _read_value(r, vtype, keep)
                if keep and val is not None:
                    out[key] = val
                if len(out) == len(wanted):
                    break
    except OSError as exc:
        raise GgufError(f'cannot read {path}: {exc}') from None
    except (struct.error, UnicodeDecodeError) as exc:
        raise GgufError(f'{path}: malformed GGUF metadata ({exc})') from None
    return out

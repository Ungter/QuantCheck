"""Fake build/bin/llama-quantize for tools/gguf_download.py tests.

Same argv as llama-quantize: <input.gguf> <output.gguf> <quant>. Writes a
deterministic file derived from the input bytes and the quant name, so the
manifest sha256 checks have something real to hash.

  FAKE_QUANTIZE_FAULT=fail   exit 1 with a message on stderr
"""
import hashlib
import os
import sys
from pathlib import Path


def main(argv):
    if len(argv) != 4:
        sys.stderr.write(f'usage: {argv[0]} input.gguf output.gguf quant\n')
        return 1
    base, out, quant = argv[1], argv[2], argv[3]
    if os.environ.get('FAKE_QUANTIZE_FAULT') == 'fail':
        sys.stderr.write('fake_llama_quantize: injected failure\n')
        return 1
    digest = hashlib.sha256(Path(base).read_bytes() + quant.encode('ascii')).hexdigest()
    Path(out).write_bytes(f'GGUF fake {quant} {digest}\n'.encode('ascii'))
    sys.stderr.write(f'fake_llama_quantize: {base} -> {out} {quant}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))

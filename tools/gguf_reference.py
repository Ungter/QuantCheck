"""Run stock llama.cpp greedy decoding on the LFM3 prompts (roadmap step 6).

Calls build/llama_greedy (linked against the pinned llama.cpp checkout) with the
same prompts and step count as tools/lfm3_extract.py, stores the greedy token IDs
and compares them with the BF16-body reference tokens (a different body — the
comparison is informational, not a certificate).

Usage: python tools/gguf_reference.py [--gguf PATH] [--meta cache/lfm3/meta.json]
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--meta', default='cache/lfm3/meta.json')
    ap.add_argument('--bin', default='build/bin/llama_greedy' + ('.exe' if os.name == 'nt' else ''))
    ap.add_argument('--out', default='cache/gguf/greedy.json')
    args = ap.parse_args()
    meta = json.loads(Path(args.meta).read_text(encoding='utf-8'))
    prompts = meta['prompts']
    steps = meta['steps']
    res = subprocess.run([args.bin, args.gguf, str(steps)] + prompts, capture_output=True, text=True, check=True)
    runs = []
    cur = None
    for line in res.stdout.splitlines():
        if line.startswith('prompt '):
            cur = {'promptIds': [int(x) for x in line.split(':', 1)[1].split()], 'tokens': []}
        elif line.startswith('tokens:'):
            cur['tokens'] = [int(x) for x in line.split(':', 1)[1].split()]
            runs.append(cur)
    ref = np.fromfile(Path(args.meta).parent / 'tokens.i32', dtype=np.int32).reshape(-1)
    gguf_tokens = np.asarray([t for r in runs for t in r['tokens']], dtype=np.int32)
    out = {
        'model': meta['model'] + '-GGUF Q4_K_M', 'steps': steps, 'positions': len(gguf_tokens),
        'runs': runs, 'bf16VsGgufDifferences': int((gguf_tokens != ref).sum()) if len(ref) == len(gguf_tokens) else None,
    }
    Path(args.out).write_text(json.dumps(out), encoding='utf-8')
    print(f'llama.cpp greedy: {len(gguf_tokens)} positions from {len(runs)} prompts; '
          f'positions differing from the BF16-body tokens: {out["bf16VsGgufDifferences"]}')


if __name__ == '__main__':
    main()

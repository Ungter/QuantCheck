"""Download the LFM3-1.7B GGUF quant set for the quant check (phase 1).

BF16, Q8_0, Q6_K, Q5_K_M, Q4_K_M and QAD-Q4_0 come from LiquidAI/LFM3-1.7B-GGUF at
the pinned revision through the Hugging Face cache under cache/gguf/ (kept on G:).
Q3_K_M is derived locally from the BF16 file with llama-quantize. sha256, size
and source of every file are written to cache/gguf/manifest.json and a tracked
copy at docs/results/quant-check/models.json.

Fail closed: a failed download or quantize step exits non-zero before any
manifest is written, and every entry carries a fresh sha256 of the file on disk.

Usage: python -m quantcheck.gguf_download [--cache cache/gguf]
        [--quantize-bin build/bin/llama-quantize.exe]
        [--models-out docs/results/quant-check/models.json]
        [--llama-commit SHA]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from . import paths as qpaths

REPO = 'LiquidAI/LFM3-1.7B-GGUF'
REVISION = 'cd0c74c575b5c416f3011b5b4c298077f26ca8c2'
MODEL_FILE = 'LFM3-1.7B-{quant}.gguf'
DOWNLOAD_QUANTS = ('BF16', 'Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'QAD-Q4_0')
DERIVED_QUANTS = {'Q3_K_M': 'BF16'}   # quant -> base quant it is derived from
ALL_QUANTS = DOWNLOAD_QUANTS + tuple(DERIVED_QUANTS)
CHUNK = 1 << 20


def quant_file(quant):
    return MODEL_FILE.format(quant=quant)


def sha256_file(path):
    """Streaming sha256 of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(CHUNK), b''):
            h.update(chunk)
    return h.hexdigest()


def rel_path(path, root):
    """`path` relative to `root` when inside it (posix separators), else absolute.

    Symlinks are not resolved, so HF cache snapshot paths stay the user-facing
    path instead of their blob target."""
    path, root = Path(os.path.abspath(path)), Path(os.path.abspath(root))
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def download_quants(cache_dir, quants=DOWNLOAD_QUANTS, repo=REPO, revision=REVISION, hub=None):
    """hf_hub_download each quant into the HF cache under `cache_dir`; -> {quant: Path}.

    `hub` defaults to huggingface_hub.hf_hub_download (injectable for tests)."""
    if hub is None:
        from huggingface_hub import hf_hub_download as hub
    paths = {}
    for quant in quants:
        try:
            paths[quant] = Path(hub(repo, quant_file(quant), revision=revision, cache_dir=str(cache_dir)))
        except Exception as exc:
            raise SystemExit(f'download failed for {repo}/{quant_file(quant)} @ {revision}: {exc}')
    return paths


def quantize_command(bin_path, base, out, quant):
    """argv for llama-quantize; a `.py` binary runs under this interpreter (tests)."""
    prefix = [sys.executable] if str(bin_path).endswith('.py') else []
    return prefix + [str(bin_path), str(base), str(out), quant]


def derive_quants(paths, cache_dir, quantize_bin, derived=DERIVED_QUANTS, quantize=None):
    """Create missing derived quants with llama-quantize; -> {quant: Path}.

    An existing output file is reused (still recorded with a fresh sha256)."""
    quantize = quantize or (lambda cmd: subprocess.run(cmd, capture_output=True))
    out = {}
    for quant, base_quant in derived.items():
        base = paths[base_quant]
        out_path = Path(cache_dir) / quant_file(quant)
        if not out_path.is_file():
            if not Path(quantize_bin).is_file():
                raise SystemExit(f'--quantize-bin {quantize_bin}: not found (run scripts/build_windows.cmd)')
            res = quantize(quantize_command(quantize_bin, base, out_path, quant))
            if res.returncode != 0:
                err = res.stderr.decode('utf-8', errors='replace').strip()
                raise SystemExit(f'llama-quantize failed for {quant} (rc={res.returncode}): {err}')
        if not out_path.is_file():
            raise SystemExit(f'llama-quantize produced no {out_path}')
        out[quant] = out_path
    return out


def file_entry(path, quant, source, revision, root='.'):
    """Manifest entry for one quant file: relative path, bytes, sha256, source."""
    path = Path(path)
    return {'quant': quant, 'file': path.name, 'path': rel_path(path, root),
            'bytes': path.stat().st_size, 'sha256': sha256_file(path),
            'source': source, 'revision': revision}


def read_build_flags(build_dir='build'):
    """CMake flags of the local build that produced the derived quants, else {}."""
    cache = Path(build_dir) / 'CMakeCache.txt'
    if not cache.is_file():
        return {}
    txt = cache.read_text(encoding='utf-8', errors='replace')
    flags = {}
    for key in ('CMAKE_GENERATOR', 'GGML_CUDA', 'CMAKE_CUDA_ARCHITECTURES'):
        for line in txt.splitlines():
            if line.startswith(key + ':'):
                flags[key] = line.split('=', 1)[1].strip()
                break
    return flags


def build_manifest(paths, *, llama_commit, build_flags=None, repo=REPO, revision=REVISION, root='.'):
    """Manifest dict: repo/revision/llamaCommit/buildFlags plus one entry per quant file.

    Derived quants carry a `derivation` block (tool, llama.cpp commit, build flags) because
    llama-quantize itself is not recorded anywhere else. backend/threads/gpu/driver do not
    apply to a weights manifest and are listed in `provenanceNa`."""
    quants = {}
    for quant in sorted(paths):
        base = DERIVED_QUANTS.get(quant)
        source = (f'derived from {quant_file(base)} with llama-quantize (llama.cpp {llama_commit})'
                  if base is not None else repo)
        entry = file_entry(paths[quant], quant=quant, source=source, revision=revision, root=root)
        if base is not None:
            entry['derivation'] = {'tool': 'llama-quantize', 'llamaCommit': llama_commit,
                                   'buildFlags': dict(build_flags or {})}
        quants[quant] = entry
    return {'model': 'LiquidAI/LFM3-1.7B', 'repo': repo, 'revision': revision,
            'llamaCommit': llama_commit, 'buildFlags': dict(build_flags or {}),
            'provenanceNa': ['backend', 'threads', 'gpu', 'driver'], 'quants': quants}


def llama_commit_from_checkout(path='third_party/llama.cpp'):
    """HEAD sha of the llama.cpp checkout, or 'unknown' when git is unavailable."""
    try:
        res = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    except OSError:
        return 'unknown'
    return res.stdout.strip() if res.returncode == 0 else 'unknown'


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1) + '\n', encoding='utf-8')


def main(argv=None):
    ap = argparse.ArgumentParser(description='Download and manifest the LFM3-1.7B GGUF quant set.')
    ap.add_argument('--cache', default=str(qpaths.user_cache_dir() / 'gguf'), help='HF cache dir')
    ap.add_argument('--quantize-bin', default=str(qpaths.engine_dir() / 'build' / 'bin' /
                                                  ('llama-quantize' + ('.exe' if os.name == 'nt' else ''))))
    ap.add_argument('--models-out', default='docs/results/quant-check/models.json',
                    help='tracked copy of the manifest')
    ap.add_argument('--llama-commit', default=llama_commit_from_checkout(qpaths.llama_repo()),
                    help='llama.cpp commit recorded for derived quants (default: third_party/llama.cpp HEAD)')
    args = ap.parse_args(argv)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    downloaded = download_quants(cache)
    downloaded.update(derive_quants(downloaded, cache, args.quantize_bin))
    manifest = build_manifest(downloaded, llama_commit=args.llama_commit,
                              build_flags=read_build_flags(qpaths.build_dir()), root='.')
    write_json(cache / 'manifest.json', manifest)
    write_json(Path(args.models_out), manifest)
    for quant, entry in manifest['quants'].items():
        print(f"{quant}: {entry['bytes']} bytes sha256={entry['sha256']} {entry['source']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

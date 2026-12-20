"""Model files: streaming hashes and byte sizes for single-file models and
multi-file Hugging Face local checkpoint directories.

model_sha256(path) and model_size(path) accept a regular file (e.g. a GGUF)
or a checkpoint directory:
  file       the exact plain-file sha256 and byte size (unchanged old flows)
  directory  a deterministic, name-sensitive sha256 over the relevant regular
             inference assets (safetensors weights and shards, tokenizer and
             config files) plus their total byte size. Asset names are relative
             POSIX paths; .git and .cache are ignored; HF cache file symlinks
             are followed and hashed by content; symlinked directories are
             never recursed.

Missing, empty, unreadable or incomplete models fail closed with
ModelFilesError. Files are streamed in chunks and never loaded into memory.

model_manifest(path, cache_dir=DIR) keeps a persistent per-file sha256 cache in
<DIR>/hash-cache.json keyed by (absolute path, size, mtime_ns, file id): an entry
is trusted only when all four still match the file on disk, any mismatch re-hashes
and replaces it. Without cache_dir (the default, and always with verify=True, as
receipts use) every file is hashed from scratch.
"""
import hashlib
import json
import os
from pathlib import Path

CHUNK = 1 << 20
DIR_DIGEST_PREFIX = b'quantcheck-model-dir/1\n'
SKIP_DIRS = {'.git', '.cache'}
HASH_CACHE_FILE = 'hash-cache.json'
HASH_CACHE_FORMAT = 'quantcheck-hash-cache/1'
REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET_SUFFIXES = ('.safetensors', '.json', '.txt', '.model', '.tiktoken', '.spm', '.jinja')
TOKENIZER_NAMES = {'tokenizer.json', 'tokenizer_config.json', 'tokenizer.model',
                   'tokenizer.model.v3', 'tokenizer.tiktoken', 'vocab.json', 'vocab.txt',
                   'merges.txt', 'spiece.model', 'sentencepiece.bpe.model'}


class ModelFilesError(RuntimeError):
    """A model file or checkpoint directory is missing, empty, unreadable or incomplete."""


def default_cache_dir():
    """Default persistent reference cache directory (repo cache/reference in a checkout)."""
    from . import paths
    return paths.user_cache_dir() / 'reference'


def hash_cache_path(cache_dir):
    return Path(cache_dir) / HASH_CACHE_FILE


def _is_asset(rel):
    return rel.rsplit('/', 1)[-1].lower().endswith(ASSET_SUFFIXES)


def _hash_stream(path, label):
    h = hashlib.sha256()
    size = 0
    try:
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(CHUNK), b''):
                h.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise ModelFilesError(f'cannot read model file {label}: {exc}') from None
    return h.hexdigest(), size


def _valid_sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def _stat_fingerprint(full, label):
    """What a cached hash is bound to: size, mtime_ns and the file id (st_dev:st_ino)."""
    try:
        st = os.stat(full)  # follows symlinks: identity of the content the link points at
    except OSError as exc:
        raise ModelFilesError(f'cannot read model file {label}: {exc}') from None
    return {'size': int(st.st_size), 'mtimeNs': int(st.st_mtime_ns),
            'fileId': f'{st.st_dev}:{st.st_ino}'}


def _read_hash_cache(path):
    try:
        doc = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(doc, dict) or doc.get('format') != HASH_CACHE_FORMAT:
        return {}
    files = doc.get('files')
    return files if isinstance(files, dict) else {}


class _HashCache:
    """Persistent per-file sha256 cache: absolute path -> {size, mtimeNs, fileId, sha256}.

    An entry is used only when size, mtime_ns and file id all match the file right
    now; anything else re-hashes. Saves are atomic (temp file + replace) and merge
    with entries other processes wrote meanwhile. A cache write error is ignored:
    the cache is an optimisation and never fails a hash."""

    def __init__(self, cache_dir):
        self.path = hash_cache_path(cache_dir)
        self.entries = _read_hash_cache(self.path)
        self.changed = False

    def lookup(self, key, fp):
        ent = self.entries.get(key)
        if (isinstance(ent, dict) and ent.get('size') == fp['size']
                and ent.get('mtimeNs') == fp['mtimeNs'] and ent.get('fileId') == fp['fileId']
                and _valid_sha(ent.get('sha256'))):
            return ent['sha256'], fp['size']
        return None

    def store(self, key, fp, sha):
        self.entries[key] = {**fp, 'sha256': sha}
        self.changed = True

    def save(self):
        if not self.changed:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            merged = _read_hash_cache(self.path)
            merged.update(self.entries)
            tmp = self.path.with_name(f'{self.path.name}.{os.getpid()}.tmp')
            tmp.write_text(json.dumps({'format': HASH_CACHE_FORMAT, 'files': merged},
                                      sort_keys=True), encoding='utf-8')
            os.replace(tmp, self.path)
        except OSError:
            pass


def _hash_cached(full, label, cache):
    if cache is None:
        return _hash_stream(full, label)
    key = os.path.abspath(str(full))
    fp = _stat_fingerprint(full, label)
    hit = cache.lookup(key, fp)
    if hit is not None:
        return hit
    sha, size = _hash_stream(full, label)
    if size == fp['size']:
        cache.store(key, fp, sha)
    return sha, size


def _iter_assets(root):
    """Sorted (relpath, path) of relevant regular assets under `root`."""
    found = []

    def onerror(exc):
        raise ModelFilesError(f'cannot read model directory {root}: {exc}') from None

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=onerror):
        keep = []
        for name in sorted(dirnames):
            full = Path(dirpath) / name
            if name in SKIP_DIRS or full.is_symlink():
                continue  # never descend into .git/.cache or symlinked directories
            keep.append(name)
        dirnames[:] = keep
        for name in sorted(filenames):
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            if any(part in SKIP_DIRS for part in rel.split('/')):
                continue
            if not _is_asset(rel):
                continue
            if full.is_symlink():
                if not full.exists():
                    raise ModelFilesError(f'broken symlink in model directory {root}: {rel}')
                if full.resolve().is_dir():
                    continue  # a symlink to a directory is not a model asset
            if not full.is_file():
                continue
            found.append((rel, full))
    found.sort(key=lambda item: item[0])
    return found


def _check_complete(root, assets):
    names = {a['path'] for a in assets}
    basenames = {a['path'].rsplit('/', 1)[-1].lower() for a in assets}
    if not any(name.endswith('.safetensors') for name in names):
        raise ModelFilesError(f'incomplete model directory {root}: no .safetensors weights')
    if 'config.json' not in basenames:
        raise ModelFilesError(f'incomplete model directory {root}: config.json missing')
    if not (basenames & TOKENIZER_NAMES):
        raise ModelFilesError(f'incomplete model directory {root}: no tokenizer files')
    for a in assets:
        if not a['path'].lower().endswith('.safetensors.index.json'):
            continue
        index_path = Path(root) / a['path']
        try:
            doc = json.loads(index_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelFilesError(f'incomplete model directory {root}: cannot read index '
                                  f'{a["path"]}: {exc}') from None
        weight_map = doc.get('weight_map') if isinstance(doc, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ModelFilesError(f'incomplete model directory {root}: {a["path"]} has no weight_map')
        prefix = a['path'].rsplit('/', 1)[0] + '/' if '/' in a['path'] else ''
        for shard in sorted({str(v) for v in weight_map.values()}):
            norm = shard.replace('\\', '/')
            if not norm or norm.startswith('/') or '..' in norm.split('/'):
                raise ModelFilesError(f'incomplete model directory {root}: {a["path"]} has '
                                      f'unsafe shard name {shard!r}')
            if not norm.endswith('.safetensors'):
                raise ModelFilesError(f'incomplete model directory {root}: {a["path"]} references '
                                      f'non-safetensors shard {shard!r}')
            if prefix + norm not in names:
                raise ModelFilesError(f'incomplete model directory {root}: {a["path"]} references '
                                      f'missing shard {shard}')


def _scan_dir(root, *, hash_content, cache=None):
    entries = _iter_assets(root)
    if not entries:
        raise ModelFilesError(f'no inference assets in model directory: {root}')
    assets = []
    for rel, full in entries:
        if hash_content:
            sha, size = _hash_cached(full, f'{root}/{rel}', cache)
        else:
            try:
                size = full.stat().st_size
                with open(full, 'rb'):
                    pass
            except OSError as exc:
                raise ModelFilesError(f'cannot read model file {root}/{rel}: {exc}') from None
            sha = None
        if size == 0:
            raise ModelFilesError(f'empty model asset in {root}: {rel}')
        assets.append({'path': rel, 'sha256': sha, 'bytes': size})
    _check_complete(root, assets)
    total = sum(a['bytes'] for a in assets)
    if not hash_content:
        return None, total, assets
    h = hashlib.sha256(DIR_DIGEST_PREFIX)
    for a in assets:
        h.update(a['path'].encode('utf-8'))
        h.update(b'\0')
        h.update(str(a['bytes']).encode('ascii'))
        h.update(b'\0')
        h.update(a['sha256'].encode('ascii'))
        h.update(b'\n')
    return h.hexdigest(), total, assets


def model_manifest(path, *, cache_dir=None, verify=False):
    """Manifest of a model file or checkpoint directory.

    -> {'kind': 'file'|'directory', 'sha256', 'bytes'[, 'assets': [{'path','sha256','bytes'}]]}
    Fail closed with ModelFilesError on missing/empty/unreadable/incomplete models.
    With `cache_dir` per-file hashes come from the persistent hash cache (re-hashed
    on any change); `verify=True` always re-hashes and ignores the cache (receipts)."""
    p = Path(path)
    if not p.exists():
        raise ModelFilesError(f'model not found: {p}')
    cache = None if (cache_dir is None or verify) else _HashCache(cache_dir)
    try:
        if p.is_dir():
            sha, size, assets = _scan_dir(p, hash_content=True, cache=cache)
            return {'kind': 'directory', 'sha256': sha, 'bytes': size, 'assets': assets}
        if not p.is_file():
            raise ModelFilesError(f'model is not a regular file or directory: {p}')
        sha, size = _hash_cached(p, p, cache)
        return {'kind': 'file', 'sha256': sha, 'bytes': size}
    finally:
        if cache is not None:
            cache.save()


def model_sha256(path, *, cache_dir=None, verify=False):
    """Streaming sha256 of a model file or checkpoint directory."""
    return model_manifest(path, cache_dir=cache_dir, verify=verify)['sha256']


def model_size(path):
    """Byte size of a model file or of the relevant assets of a checkpoint directory."""
    p = Path(path)
    if not p.exists():
        raise ModelFilesError(f'model not found: {p}')
    if p.is_dir():
        _, size, _ = _scan_dir(p, hash_content=False)
        return size
    if not p.is_file():
        raise ModelFilesError(f'model is not a regular file or directory: {p}')
    try:
        return p.stat().st_size
    except OSError as exc:
        raise ModelFilesError(f'cannot stat model file {p}: {exc}') from None

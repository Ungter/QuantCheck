"""Hugging Face links: parse, inspect, pin and download inference weights.

Only https://huggingface.co links (model, tree, blob, resolve) or a bare
owner/name are accepted; anything else, path traversal and unsafe files are
rejected. Metadata is read through huggingface_hub, imported lazily so the rest
of quantcheck still works without it, and the requested revision is pinned to
the immutable commit sha before anything is fetched. Only inference assets are
downloaded: GGUF files (every part of a split GGUF) or a full safetensors
checkpoint with its small config/tokenizer files. Code and pickle files are
never downloaded or executed. Files go into the repository cache (cache/hub)
and reuse what is already there; the free-disk check fails closed. Gated repos
use huggingface_hub's existing login; tokens are never stored or logged, and
error text is redacted.
"""
import math
import re
import shutil
from pathlib import Path
from urllib.parse import unquote, urlsplit

CACHE_DIR = 'cache/hub'


def default_cache_dir():
    """Hugging Face download cache (repo cache/hub in a checkout, else the user cache)."""
    from . import paths
    return paths.user_cache_dir() / 'hub'


HOSTS = ('huggingface.co', 'www.huggingface.co')
DISK_MARGIN_MIN = 64 << 20

PICKLE_SUFFIXES = ('.bin', '.pt', '.pth', '.ckpt', '.pkl', '.pickle', '.msgpack', '.h5', '.pb')
CODE_SUFFIXES = ('.py', '.sh', '.bat', '.cmd', '.ps1', '.js', '.mjs', '.cjs',
                 '.exe', '.dll', '.so', '.dylib', '.jar')
CHECKPOINT_META = ('config.json', 'generation_config.json', 'tokenizer.json',
                   'tokenizer_config.json', 'special_tokens_map.json', 'tokenizer.model',
                   'vocab.json', 'merges.txt', 'chat_template.jinja', 'chat_template.json',
                   'added_tokens.json', 'quantization_config.json', 'quantize_config.json',
                   'vocab.txt', 'spiece.model', 'sentencepiece.bpe.model', 'tokenizer.tiktoken')

_SPLIT_RE = re.compile(r'^(.*)-(\d{5})-of-(\d{5})\.gguf$')
_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$')
_REV_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$')
_SHA_RE = re.compile(r'^[0-9a-f]{40}$')
_TOKEN_RE = re.compile(r'hf_[A-Za-z0-9]{8,}')
_BEARER_RE = re.compile(r'Bearer\s+\S+', re.IGNORECASE)
_LABEL_BAD_RE = re.compile(r'[^A-Za-z0-9._+-]+')
_UNITS = ('B', 'KiB', 'MiB', 'GiB', 'TiB')


class HubError(RuntimeError):
    """A link, lookup or download cannot proceed (message is shown in the TUI)."""


def _redact(text):
    text = _TOKEN_RE.sub('hf_[redacted]', str(text))
    return _BEARER_RE.sub('Bearer [redacted]', text)


def fmt_bytes(n):
    """Human-readable size (`3.23 GiB`), or `?` when unknown or not a sane number."""
    try:
        n = float(n)
    except (TypeError, ValueError, OverflowError):
        return '?'
    if not math.isfinite(n) or n < 0:
        return '?'
    for unit in _UNITS:
        if n < 1024 or unit == _UNITS[-1]:
            return f'{int(n)} B' if unit == 'B' else f'{n:.2f} {unit}'
        n /= 1024


def safe_name(text, fallback='model'):
    """Editable label: letters, digits and . _ + - only, never a path."""
    label = _LABEL_BAD_RE.sub('-', str(text or '')).strip()
    label = re.sub(r'^[^A-Za-z0-9]+', '', label)[:64]
    return label or fallback


def safe_relpath(name):
    """Normalised posix repo path, or None when it is not a safe relative path."""
    if not isinstance(name, str):
        return None
    text = name.strip()
    if text != name or any(ch in text for ch in '*?[]') or any(ord(ch) < 32 for ch in text):
        return None
    if not text or '\\' in text or '\x00' in text or text.startswith('/') or ':' in text:
        return None
    parts = text.split('/')
    for part in parts:
        if part in ('', '.', '..') or '..' in part:
            return None
    return '/'.join(parts)


def classify(name):
    """'gguf' | 'safetensors' | 'meta' | 'pickle' | 'code' | 'other'."""
    low = name.lower()
    if low.endswith('.gguf'):
        return 'gguf'
    if low.endswith('.safetensors'):
        return 'safetensors'
    if low.endswith(PICKLE_SUFFIXES):
        return 'pickle'
    if low.endswith(CODE_SUFFIXES):
        return 'code'
    if low.endswith('.safetensors.index.json') or low.rsplit('/', 1)[-1] in CHECKPOINT_META:
        return 'meta'
    return 'other'


# ---------------------------------------------------------------- URL parsing
def _segments(path):
    text = unquote(path)
    if '\\' in text or '\x00' in text:
        raise HubError('the link path contains an unsafe character')
    parts = [p for p in text.split('/') if p != '']
    for part in parts:
        if part in ('.', '..') or '..' in part:
            raise HubError('the link path must not contain . or .. segments')
    return parts


def _check_revision(revision):
    if not _REV_RE.match(revision) or '..' in revision or revision.endswith(('.', '-')):
        raise HubError(f'invalid revision {revision!r}')
    return revision


def _reject_unsafe_file(name):
    low = name.lower()
    if low.endswith(PICKLE_SUFFIXES) or low.endswith(CODE_SUFFIXES):
        raise HubError(f'refusing unsafe file {name}: pickle weights and code files are never downloaded')


def parse_url(text):
    """Parse a huggingface.co model/tree/blob/resolve URL or bare owner/name.

    Returns {'url', 'repo', 'revision', 'file', 'subdir', 'kind'}; raises HubError
    for other hosts, traversal, unsafe revisions and code/pickle file links.
    """
    if not isinstance(text, str):
        raise HubError('enter a Hugging Face link or owner/name')
    raw = text.strip()
    if not raw:
        raise HubError('enter a Hugging Face link or owner/name')
    if any(ch in raw for ch in ('\x00', '\n', '\r', '\t')):
        raise HubError('the link contains control characters')
    kind = 'model'
    if '://' in raw or raw.lower().startswith(('http:', 'https:', 'ftp:', 'file:')):
        try:
            parts = urlsplit(raw)
            port = parts.port
        except ValueError:
            raise HubError('invalid Hugging Face URL') from None
        if parts.scheme != 'https' or parts.username or parts.password or port not in (None, 443):
            raise HubError('only https://huggingface.co links are supported')
        if parts.hostname not in HOSTS:
            raise HubError(f'not a Hugging Face link: {parts.hostname or raw}')
        path = parts.path
    else:
        if '\\' in raw or ':' in raw or raw.startswith(('/', '.')):
            raise HubError('enter a huggingface.co link or bare owner/name')
        path = raw
    segments = _segments(path)
    if len(segments) < 2:
        raise HubError('a Hugging Face model needs owner/name')
    owner, name = segments[0], segments[1]
    if not _NAME_RE.match(owner) or not _NAME_RE.match(name):
        raise HubError(f'invalid repository name {owner}/{name}')
    rest = segments[2:]
    revision, file, subdir = 'main', None, None
    if rest:
        kind = rest[0]
        if kind == 'tree':
            if len(rest) < 2:
                raise HubError('a tree link needs a revision: /tree/<revision>')
            revision = _check_revision(rest[1])
            subdir = '/'.join(rest[2:]) or None
        elif kind in ('blob', 'resolve'):
            if len(rest) < 3:
                raise HubError(f'a {kind} link needs a revision and a file: /{kind}/<revision>/<file>')
            revision = _check_revision(rest[1])
            file = '/'.join(rest[2:])
            _reject_unsafe_file(file)
        else:
            raise HubError(f'unsupported link path /{kind}; use a model, tree, blob or resolve link')
    return {'url': raw, 'repo': f'{owner}/{name}', 'revision': revision,
            'file': file, 'subdir': subdir, 'kind': kind}


# ---------------------------------------------------------------- inspection
def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _missing_dependency():
    raise HubError('huggingface_hub is not installed — install it from the Dependencies tab')


def _default_api():
    try:
        from huggingface_hub import HfApi
    except ImportError:
        _missing_dependency()
    return HfApi()


def _default_downloader():
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        _missing_dependency()
    return hf_hub_download


def _default_snapshot_downloader():
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        _missing_dependency()
    return snapshot_download


def _asset(kind, key, pairs, name, label):
    sizes = {n: s for n, s in pairs}
    total = sum(sizes.values()) if all(s is not None for s in sizes.values()) else None
    return {'key': key, 'kind': kind, 'files': [n for n, _ in pairs], 'sizes': sizes,
            'size': total, 'name': name, 'label': label}


def _split_key(name):
    m = _SPLIT_RE.match(name.rsplit('/', 1)[-1])
    if not m:
        return None
    folder = name.rsplit('/', 1)[0] if '/' in name else ''
    return (folder, m.group(1), int(m.group(3)))


def _gguf_assets(gguf_files):
    assets, groups = {}, {}
    for name, size in sorted(gguf_files):
        m = _SPLIT_RE.match(name.rsplit('/', 1)[-1])
        if m:
            folder = name.rsplit('/', 1)[0] if '/' in name else ''
            groups.setdefault((folder, m.group(1), int(m.group(3))), []).append((name, size))
        else:
            base = name.rsplit('/', 1)[-1]
            assets[name] = _asset('gguf', name, [(name, size)], safe_name(base[:-5]), base)
    for (_, prefix, total), parts in sorted(groups.items()):
        parts.sort()
        first = parts[0][0]
        count = f'{len(parts)}/{total}' if len(parts) != total else f'{total}'
        label = f'{prefix}.gguf (split {count} parts)'
        assets[first] = _asset('gguf', first, parts, safe_name(prefix), label)
    return assets


def _checkpoint_asset(st_files, meta_files, repo):
    pairs = sorted(st_files) + sorted(meta_files)
    shards = len(st_files)
    label = (f'safetensors checkpoint ({shards} shard' + ('s' if shards != 1 else '')
             + f', {len(pairs)} files)')
    return _asset('checkpoint', 'checkpoint', pairs, safe_name(repo.split('/', 1)[1]), label)


def inspect_url(text, *, api=None):
    """Read-only metadata lookup; the revision is pinned to the commit sha.

    Returns {'url', 'repo', 'revision', 'sha', 'file', 'subdir', 'assets',
    'default', 'cautions', 'file_count'}. Nothing is downloaded.
    """
    ref = parse_url(text)
    repo, revision = ref['repo'], ref['revision']
    api = api if api is not None else _default_api()
    try:
        info = api.model_info(repo, revision=revision, files_metadata=True)
    except Exception as exc:
        raise HubError(_redact(f'lookup failed for {repo} @ {revision}: {exc}')) from None
    sha = str(_field(info, 'sha') or '').strip().lower()
    if not _SHA_RE.match(sha):
        raise HubError(f'could not pin an immutable commit for {repo} @ {revision}')

    siblings, bad_paths = [], 0
    for item in _field(info, 'siblings') or []:
        name = safe_relpath(_field(item, 'rfilename'))
        if name is None:
            bad_paths += 1
            continue
        size = _field(item, 'size')
        if size is None:
            lfs = _field(item, 'lfs')
            size = _field(lfs, 'size') if lfs is not None else None
        try:
            size = int(size) if size is not None else None
        except (TypeError, ValueError):
            size = None
        if size is not None and size < 0:
            size = None
        siblings.append((name, size))

    subdir = ref['subdir']
    if subdir is not None:
        sub = safe_relpath(subdir)
        if sub is None:
            raise HubError(f'invalid folder {subdir!r}')
        siblings = [(n, s) for n, s in siblings if n == sub or n.startswith(sub + '/')]

    counts = {'pickle': 0, 'code': 0}
    gguf_files, st_files, meta_files = [], [], []
    for name, size in siblings:
        kind = classify(name)
        if kind in counts:
            counts[kind] += 1
        elif kind == 'gguf':
            gguf_files.append((name, size))
        elif kind == 'safetensors':
            st_files.append((name, size))
        elif kind == 'meta':
            meta_files.append((name, size))

    link_file = ref['file']
    assets = {}
    if link_file is not None:
        lf = safe_relpath(link_file)
        if lf is None:
            raise HubError(f'invalid file path {link_file!r}')
        if lf not in dict(siblings):
            raise HubError(f'{lf} not found in {repo} @ {revision}')
        lkind = classify(lf)
        if lkind == 'gguf':
            group = _split_key(lf)
            if group is not None:
                assets = _gguf_assets([(n, s) for n, s in gguf_files if _split_key(n) == group])
            else:
                assets = _gguf_assets([(n, s) for n, s in gguf_files if n == lf])
        elif lkind == 'safetensors':
            assets = {'checkpoint': _checkpoint_asset(st_files, meta_files, repo)}
        else:
            raise HubError(f'{lf} is not a GGUF or safetensors weight file')
    else:
        assets.update(_gguf_assets(gguf_files))
        if st_files:
            assets['checkpoint'] = _checkpoint_asset(st_files, meta_files, repo)
    if not assets:
        if counts['pickle']:
            raise HubError(f'{repo} @ {revision} has only pickle weight files '
                           f'({counts["pickle"]} ignored) — refusing')
        raise HubError(f'{repo} @ {revision} has no GGUF or safetensors weights')

    cautions = []
    if counts['code']:
        cautions.append(f'{counts["code"]} code file(s) ignored — remote code is never downloaded or executed')
    if counts['pickle']:
        cautions.append(f'{counts["pickle"]} pickle weight file(s) ignored (unsafe format)')
    if bad_paths:
        cautions.append(f'{bad_paths} unsafe path(s) ignored')
    text_l = ' '.join([repo, *(n for n, _ in siblings)]).lower()
    if 'exl3' in text_l:
        cautions.append('EXL3 requires CUDA and a compatible ExLlamaV3 installation.')
        if 'deepseek-v4.1-flash-1214' in repo.lower():
            cautions.append('External Engram tables not included: also requires shards 47 and 48 '
                            'from deepseek-ai/DeepSeek-V4.1-Flash-1214 (~189 GiB).')
    elif 'exl2' in text_l:
        cautions.append('EXL2 is download-only; ExLlamaV3 cannot run it.')
    if 'engram' in text_l:
        cautions.append('Engram weights may be external to this repo and required from the base model')
    for asset in assets.values():
        if asset['kind'] == 'gguf':
            m = _SPLIT_RE.match(asset['files'][0].rsplit('/', 1)[-1])
            if m and len(asset['files']) != int(m.group(3)):
                cautions.append(f"{asset['label']}: split GGUF is incomplete "
                                f'({len(asset["files"])}/{m.group(3)} parts in the repo)')
    big = max((a['size'] for a in assets.values() if a.get('size') is not None), default=None)
    if big is not None and big >= 100 << 30:
        cautions.append(f'very large download ({fmt_bytes(big)}); check free disk and time')

    keys = list(assets)
    return {'url': ref['url'], 'repo': repo, 'revision': revision, 'sha': sha,
            'file': link_file, 'subdir': ref['subdir'], 'assets': assets,
            'default': keys[0], 'cautions': cautions, 'file_count': len(siblings)}


# ---------------------------------------------------------------- download
def snapshot_dir(cache_dir, repo, sha):
    """Expected huggingface_hub snapshot folder for repo at commit sha."""
    owner, name = repo.split('/', 1)
    return Path(cache_dir) / f'models--{owner}--{name}' / 'snapshots' / sha


def plan_download(inspection, key, *, cache_dir, free_bytes=None, disk_usage=None):
    """Validate the asset, check free disk space (unless cached) and plan the fetch."""
    assets = inspection.get('assets') if isinstance(inspection, dict) else None
    if not assets or key not in assets:
        raise HubError(f'unknown asset {key!r}')
    asset = assets[key]
    missing = [f for f in asset['files'] if asset['sizes'].get(f) is None]
    if missing:
        raise HubError(f'cannot check free disk: size of {missing[0]} is unknown')
    total = sum(asset['sizes'][f] for f in asset['files'])
    cache = Path(cache_dir)
    snapshot = snapshot_dir(cache, inspection['repo'], inspection['sha'])
    cached = all((snapshot / f).is_file() for f in asset['files'])
    if not cached:
        margin = max(DISK_MARGIN_MIN, total // 20)
        if free_bytes is None:
            usage = disk_usage or shutil.disk_usage
            probe = cache
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            free_bytes = usage(probe).free
        needed = total + margin
        if free_bytes < needed:
            raise HubError(f'insufficient free disk space for {asset["label"]}: need '
                           f'{fmt_bytes(needed)} ({fmt_bytes(total)} + margin), '
                           f'{fmt_bytes(free_bytes)} free at {cache}')
    return {'asset': asset, 'key': key, 'repo': inspection['repo'],
            'revision': inspection['sha'], 'requested_revision': inspection['revision'],
            'files': list(asset['files']), 'bytes': total, 'cached': cached,
            'cache_dir': cache, 'snapshot_dir': snapshot}


def download(inspection, key, *, cache_dir, log=None, downloader=None, snapshot_downloader=None,
             free_bytes=None, disk_usage=None):
    """Download the selected GGUF file(s) or full checkpoint into cache_dir.

    Pins the revision to the commit sha, reuses files already in the snapshot,
    never fetches code or pickle files, and returns the GGUF path (first part
    for a split GGUF) or the snapshot directory for a checkpoint.
    """
    say = log or (lambda msg: None)
    plan = plan_download(inspection, key, cache_dir=cache_dir, free_bytes=free_bytes,
                         disk_usage=disk_usage)
    asset, repo, sha = plan['asset'], plan['repo'], plan['revision']
    snapshot = plan['snapshot_dir']
    say(f"{'cached' if plan['cached'] else 'fetch'}: {asset['label']} from {repo} @ {sha} "
        f"({fmt_bytes(plan['bytes'])})")
    snapshot.mkdir(parents=True, exist_ok=True)
    fetched = False
    if asset['kind'] == 'checkpoint':
        if not plan['cached']:
            dl = snapshot_downloader if snapshot_downloader is not None else _default_snapshot_downloader()
            try:
                dl(repo_id=repo, revision=sha, cache_dir=str(plan['cache_dir']),
                   allow_patterns=list(plan['files']))
            except Exception as exc:
                raise HubError(_redact(f'download failed for {repo} @ {sha}: {exc}')) from None
            fetched = True
            say(f'snapshot fetched at {sha}')
        path = snapshot / (inspection['subdir'] or '')
        for name in plan['files']:
            if not (snapshot / name).is_file():
                raise HubError(f'snapshot incomplete: {name} is missing')
    else:
        dl = downloader if downloader is not None else _default_downloader()
        for name in plan['files']:
            if (snapshot / name).is_file():
                say(f'cached {name} ({fmt_bytes(asset["sizes"].get(name))})')
                continue
            try:
                out = Path(dl(repo, name, revision=sha, cache_dir=str(plan['cache_dir'])))
            except Exception as exc:
                raise HubError(_redact(f'download failed for {repo}/{name} @ {sha[:12]}: {exc}')) from None
            if not out.is_file():
                raise HubError(f'download produced no file for {name}')
            fetched = True
            say(f'fetched {name} ({fmt_bytes(asset["sizes"].get(name))})')
        path = snapshot / plan['files'][0]
        if not path.is_file():
            raise HubError(f'download incomplete: {plan["files"][0]} is missing')
    say(f'done: {path}')
    return {'path': path, 'snapshot_dir': snapshot, 'repo': repo, 'revision': sha,
            'requested_revision': plan['requested_revision'], 'asset': key,
            'kind': asset['kind'], 'files': list(plan['files']), 'bytes': plan['bytes'],
            'cached': not fetched, 'name': asset['name'], 'label': asset['label']}


# ---------------------------------------------------------------- find quants
# Verified against the live Hub API (huggingface_hub 0.36.2): models are found
# with list_models(filter='base_model:quantized:<owner>/<name>', sort='downloads').
# List items carry id, downloads, likes, library_name, tags and createdAt, but
# not lastModified; model_info(repo) carries cardData.base_model and tags such
# as 'base_model:quantized:<base>'.
QUANT_FORMATS = ('gguf', 'exl3', 'exl2', 'awq', 'gptq', 'bitsandbytes',
                 'compressed-tensors', 'fp8', 'mlx', 'onnx', 'other')
SCORABLE_FORMATS = ('gguf', 'exl3', 'awq', 'gptq', 'bitsandbytes', 'compressed-tensors', 'fp8')
UNSUPPORTED_REASONS = {
    'exl2': 'EXL2 is download-only; ExLlamaV3 cannot run it',
    'mlx': 'MLX weights only run on Apple Silicon',
    'onnx': 'ONNX is not supported by the scoring engine',
    'other': 'unrecognised quant format',
}
_FORMAT_HINTS = (
    ('gguf', ('gguf',)),
    ('exl3', ('exl3',)),
    ('exl2', ('exl2',)),
    ('compressed-tensors', ('compressed-tensors', 'compressed_tensors', 'compressedtensors')),
    ('awq', ('awq',)),
    ('gptq', ('gptq',)),
    ('fp8', ('fp8',)),
    ('bitsandbytes', ('bitsandbytes', 'bnb', '4bit', '8bit', '4-bit', '8-bit', 'nf4')),
    ('mlx', ('mlx',)),
    ('onnx', ('onnx',)),
)


def _repo_of(text):
    return parse_url(text)['repo']


def detect_format(*, tags=(), library_name=None, repo=''):
    """Quant format from tags, library_name or the repo name; 'other' if none match."""
    parts = [str(library_name or ''), str(repo or '')]
    parts.extend(str(t) for t in (tags or ()) if isinstance(t, str))
    text = ' '.join(parts).lower()
    for fmt, hints in _FORMAT_HINTS:
        for hint in hints:
            if re.search(r'(?<![a-z0-9])' + re.escape(hint) + r'(?![a-z0-9])', text):
                return fmt
    return 'other'


def _base_from_info(info, repo):
    card = _field(info, 'cardData') or _field(info, 'card_data') or {}
    base = _field(card, 'base_model') if card else None
    if isinstance(base, str):
        base = [base]
    relation = _field(card, 'base_model_relation') if card else None
    tags = [t for t in (_field(info, 'tags') or ()) if isinstance(t, str)]
    for tag in tags:
        if tag.startswith('base_model:quantized:'):
            return tag.split(':', 2)[2].strip() or repo
    if base and relation == 'quantized':
        return str(base[0])
    # Only follow an untyped base_model link when the repo itself looks like a
    # quant; a plain base/finetune model (e.g. LiquidAI/LFM3-1.7B, whose
    # cardData points at its pretraining base) is treated as the base itself.
    if relation:
        return repo
    fmt = detect_format(tags=tags, library_name=_field(info, 'library_name'), repo=repo)
    if fmt == 'other':
        return repo
    for tag in tags:
        if tag.startswith('base_model:'):
            return tag.split(':', 1)[1].strip() or repo
    if base:
        return str(base[0])
    return repo


def _resolve_base(text, api):
    repo = _repo_of(text)
    try:
        info = api.model_info(repo)
    except Exception as exc:
        raise HubError(_redact(f'lookup failed for {repo}: {exc}')) from None
    return _base_from_info(info, repo)


def _row(item):
    repo = str(_field(item, 'id') or _field(item, 'modelId') or '')
    tags = [t for t in (_field(item, 'tags') or ()) if isinstance(t, str)]
    library = _field(item, 'library_name')
    fmt = detect_format(tags=tags, library_name=library, repo=repo)
    scorable = fmt in SCORABLE_FORMATS
    last = _field(item, 'lastModified') or _field(item, 'last_modified') or _field(item, 'createdAt')
    return {'repo': repo, 'format': fmt,
            'downloads': int(_field(item, 'downloads') or 0),
            'likes': int(_field(item, 'likes') or 0),
            'lastModified': last, 'scorable': scorable,
            'reason': None if scorable else UNSUPPORTED_REASONS.get(fmt, 'not supported')}


def find_quants(text, *, api=None, limit=100):
    """Find quantised repos for a base model, or the base of a quant repo link.

    Returns {'base': 'owner/name', 'rows': [{'repo', 'format', 'downloads',
    'likes', 'lastModified', 'scorable', 'reason'}]} sorted by downloads (desc).
    """
    api = api if api is not None else _default_api()
    base = _resolve_base(text, api)
    try:
        items = list(api.list_models(filter=f'base_model:quantized:{base}',
                                     sort='downloads', limit=int(limit)))
    except Exception as exc:
        raise HubError(_redact(f'quant search failed for {base}: {exc}')) from None
    rows = [_row(item) for item in items]
    rows = [r for r in rows if r['repo']]
    rows.sort(key=lambda r: (-r['downloads'], r['repo'].lower()))
    return {'base': base, 'rows': rows[:int(limit)]}


# ---------------------------------------------------------------- quant names
_QUANT_TOKEN_RE = re.compile(
    r'^(I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32|F64|FP16|FP32|FP8|FP4|MXFP4|MXFP8|'
    r'NF4|INT\d+|W\d+A\d+|TQ\d+_\d+)$', re.IGNORECASE)
_REFERENCE_PREFERENCE = ('BF16', 'F16', 'F32', 'FP16', 'FP32')


def gguf_quant_name(filename):
    """Quant label of a GGUF file name, e.g. 'Model-Q4_K_M.gguf' -> 'Q4_K_M'.

    Split suffixes (-00001-of-00002) are ignored; None when no quant token is found.
    """
    if not isinstance(filename, str):
        return None
    base = filename.replace('\\', '/').rsplit('/', 1)[-1]
    if base.lower().endswith('.gguf'):
        base = base[:-5]
    base = re.sub(r'-\d{5}-of-\d{5}$', '', base)
    for token in reversed(re.split(r'[-.\s]+', base)):
        if _QUANT_TOKEN_RE.match(token):
            return token.upper()
    return None


def suggest_reference(inspection):
    """Asset key of a BF16/F16/F32 GGUF in the repo, or None."""
    assets = inspection.get('assets') if isinstance(inspection, dict) else None
    if not assets:
        return None
    by_quant = {}
    for key, asset in assets.items():
        if asset.get('kind') != 'gguf' or not asset.get('files'):
            continue
        name = gguf_quant_name(asset['files'][0])
        if name and name not in by_quant:
            by_quant[name] = key
    for pref in _REFERENCE_PREFERENCE:
        if pref in by_quant:
            return by_quant[pref]
    return None


def download_many(inspection, keys, *, cache_dir, log=None, downloader=None,
                  snapshot_downloader=None, free_bytes=None, disk_usage=None):
    """Download several assets from one repo in a single call.

    Validates every key first and checks the total free space for all uncached
    assets once up front, then fetches each with the same safety as download().
    Returns a list of download() results in the order of keys.
    """
    keys = list(dict.fromkeys(keys or ()))
    if not keys:
        raise HubError('no assets selected')
    assets = inspection.get('assets') if isinstance(inspection, dict) else None
    if not assets:
        raise HubError('inspection has no assets')
    plans = [plan_download(inspection, key, cache_dir=cache_dir, free_bytes=math.inf)
             for key in keys]
    needed = 0
    for plan in plans:
        if not plan['cached']:
            total = plan['bytes']
            needed += total + max(DISK_MARGIN_MIN, total // 20)
    if needed:
        free = free_bytes
        if free is None:
            usage = disk_usage or shutil.disk_usage
            probe = Path(cache_dir)
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            free = usage(probe).free
        if free < needed:
            raise HubError(f'insufficient free disk space for {len(plans)} asset(s): need '
                           f'{fmt_bytes(needed)}, {fmt_bytes(free)} free at {cache_dir}')
    return [download(inspection, key, cache_dir=cache_dir, log=log, downloader=downloader,
                     snapshot_downloader=snapshot_downloader, free_bytes=math.inf)
            for key in keys]

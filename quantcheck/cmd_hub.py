"""Headless `hub` and `models` commands (Hugging Face links and bundled weights).

Every command supports --json: progress text goes to stderr and exactly one JSON
object is printed to stdout ({"ok": true, ...}; on error {"ok": false, "error": ...}
with exit code 2). Nothing ever reads stdin. Downloads require --yes; without it
the plan (assets, total bytes, free disk, cached) is printed and nothing is fetched.
"""
import json
import shutil
import sys
from pathlib import Path

from . import bundled, hub

EXIT_OK = 0
EXIT_ERROR = 2


def _err(msg):
    print(msg, file=sys.stderr)


def _emit(obj, as_json, text=None):
    if as_json:
        print(json.dumps(obj, ensure_ascii=False))
    elif text is not None:
        print(text)
    return EXIT_OK


def _free_bytes(path):
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


# ------------------------------------------------------------------ hub inspect
def _inspect_rows(info):
    rows = []
    for key, asset in info.get('assets', {}).items():
        rows.append({'key': key, 'name': asset.get('name'), 'kind': asset.get('kind'),
                     'label': asset.get('label'), 'files': list(asset.get('files') or []),
                     'sizes': dict(asset.get('sizes') or {}), 'size': asset.get('size')})
    return rows


def cmd_inspect(args):
    info = hub.inspect_url(args.link)
    assets = _inspect_rows(info)
    ref_key = hub.suggest_reference(info)
    out = {'ok': True, 'command': 'hub inspect', 'url': info['url'], 'repo': info['repo'],
           'revision': info['revision'], 'sha': info['sha'], 'file': info.get('file'),
           'subdir': info.get('subdir'), 'fileCount': info.get('file_count'),
           'default': info.get('default'), 'suggestedReference': ref_key,
           'cautions': list(info.get('cautions') or []), 'assets': assets}
    lines = [f"{info['repo']} @ {info['sha']} ({info['revision']})",
             f"assets: {len(assets)}  default: {info.get('default')}  "
             f"suggested reference: {ref_key or 'none'}"]
    for a in assets:
        lines.append(f"  {a['key']}  [{a['kind']}]  {hub.fmt_bytes(a['size'])}  {a['label']}")
    for c in out['cautions']:
        lines.append(f'  caution: {c}')
    return _emit(out, args.json, '\n'.join(lines))


# --------------------------------------------------------------------- hub find
def cmd_find(args):
    res = hub.find_quants(args.link, limit=args.limit)
    rows = res['rows']
    out = {'ok': True, 'command': 'hub find', 'base': res['base'], 'rows': rows}
    lines = [f"base: {res['base']}  ({len(rows)} repo(s))"]
    for r in rows:
        tag = 'scorable' if r['scorable'] else f"skip: {r['reason']}"
        lines.append(f"  {r['repo']}  {r['format']}  downloads={r['downloads']}  {tag}")
    return _emit(out, args.json, '\n'.join(lines))


# ----------------------------------------------------------------- hub download
def _select_keys(info, args):
    assets = info.get('assets') or {}
    keys = []
    for key in args.asset or ():
        if key not in assets:
            raise hub.HubError(f'unknown asset {key!r}; available: {", ".join(assets)}')
        keys.append(key)
    if args.quant:
        by_quant = {}
        for key, asset in assets.items():
            if asset.get('kind') == 'gguf' and asset.get('files'):
                name = hub.gguf_quant_name(asset['files'][0])
                if name and name not in by_quant:
                    by_quant[name] = key
        for q in args.quant:
            name = str(q).strip().upper()
            if name not in by_quant:
                raise hub.HubError(f'quant {q!r} not in {info["repo"]}; available: '
                                   f'{", ".join(sorted(by_quant)) or "none"}')
            keys.append(by_quant[name])
    if args.reference:
        ref = hub.suggest_reference(info)
        if ref is None:
            raise hub.HubError(f'no reference GGUF (BF16/F16/F32) in {info["repo"]}')
        keys.append(ref)
    keys = list(dict.fromkeys(keys))
    if not keys:
        default = info.get('default')
        if default in assets and assets[default].get('kind') == 'checkpoint':
            keys = [default]
        else:
            raise hub.HubError('select weights with --quant NAME, --asset KEY or --reference '
                               '(GGUF repos have no default)')
    return keys


def _run_args(results):
    ref_path, quants = None, []
    for r in results:
        if r['kind'] == 'checkpoint':
            ref_path = r['path']
        elif r['kind'] == 'gguf':
            qname = hub.gguf_quant_name(r.get('name') or Path(r['path']).name) or 'quant'
            if qname in hub._REFERENCE_PREFERENCE and ref_path is None:
                ref_path = r['path']
            else:
                quants.append((qname, r['path']))
    if ref_path is None:
        return []
    argv = ['--reference', Path(ref_path).as_posix()]
    for name, path in quants:
        argv += ['--quant', f'{name}={Path(path).as_posix()}']
    return argv


def cmd_download(args):
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else hub.default_cache_dir()
    info = hub.inspect_url(args.link)
    keys = _select_keys(info, args)
    plans = [hub.plan_download(info, key, cache_dir=cache_dir) for key in keys]
    total = sum(p['bytes'] for p in plans)
    free = _free_bytes(cache_dir)
    plan_assets = [{'key': p['key'], 'name': p['asset']['name'], 'kind': p['asset']['kind'],
                    'label': p['asset']['label'], 'files': p['files'], 'bytes': p['bytes'],
                    'cached': p['cached'], 'snapshotDir': p['snapshot_dir'].as_posix()}
                   for p in plans]
    base = {'ok': True, 'command': 'hub download', 'repo': info['repo'], 'revision': info['sha'],
            'requestedRevision': info['revision'], 'cacheDir': cache_dir.as_posix(),
            'totalBytes': total, 'freeDiskBytes': free, 'assets': plan_assets}
    if not args.yes:
        out = dict(base, action='plan')
        lines = [f"plan: {info['repo']} @ {info['sha']}  {hub.fmt_bytes(total)} total, "
                 f"{hub.fmt_bytes(free)} free at {cache_dir}"]
        for a in plan_assets:
            lines.append(f"  {'cached' if a['cached'] else 'fetch'}  {a['key']}  "
                         f"{hub.fmt_bytes(a['bytes'])}  {a['label']}")
        lines.append('re-run with --yes to download')
        return _emit(out, args.json, '\n'.join(lines))
    results = hub.download_many(info, keys, cache_dir=cache_dir, log=_err)
    rows = [{'name': r['name'], 'kind': r['kind'], 'path': Path(r['path']).as_posix(),
             'bytes': r['bytes'], 'cached': r['cached'], 'repo': r['repo'],
             'revision': r['revision'], 'key': r['asset'], 'label': r['label']}
            for r in results]
    out = dict(base, action='download', results=rows, runArgs=_run_args(rows))
    lines = [f"downloaded {len(rows)} asset(s) into {cache_dir}"]
    for r in rows:
        lines.append(f"  {'cached' if r['cached'] else 'fetched'}  {r['kind']}  {r['path']}")
    if out['runArgs']:
        lines.append('run args: ' + ' '.join(out['runArgs']))
    return _emit(out, args.json, '\n'.join(lines))


# ------------------------------------------------------------------- models
def _models_context(args):
    manifest, entries = bundled.load_bundled(args.root)
    root = Path(args.root) if args.root else bundled.paths.engine_dir()
    return manifest, entries, root


def _entry_rows(entries):
    rows = []
    for name, e in entries.items():
        derived = name in bundled.gguf_dl.DERIVED_QUANTS
        rows.append({'name': name, 'path': Path(e['path']).as_posix(), 'bytes': e.get('bytes'),
                     'derivedFrom': e.get('derived_from'), 'derived': derived,
                     'present': bool(e.get('present')),
                     'status': 'present' if e.get('present') else 'missing'})
    return rows


def cmd_models_list(args):
    manifest, entries, root = _models_context(args)
    rows = _entry_rows(entries)
    out = {'ok': True, 'command': 'models list', 'repo': manifest.get('repo'),
           'revision': manifest.get('revision'), 'root': root.as_posix(), 'entries': rows}
    lines = [f"{manifest.get('repo')} @ {str(manifest.get('revision'))[:12]}  root: {root}"]
    for r in rows:
        tag = r['status'] + (' (derived)' if r['derived'] else '')
        lines.append(f"  {r['name']}  {bundled.fmt_bytes(r['bytes'])}  {tag}  {r['path']}")
    return _emit(out, args.json, '\n'.join(lines))


def cmd_models_download(args):
    manifest, entries, root = _models_context(args)
    if args.quants:
        selected = [q.strip() for q in args.quants.split(',') if q.strip()]
    else:
        selected = [bundled.DEFAULT_QUANT]
    unknown = [n for n in selected if n not in entries]
    if unknown:
        raise ValueError(f'unknown quant in selection: {unknown[0]!r}')
    if bundled.REFERENCE not in entries:
        raise ValueError('bundled manifest has no BF16 entry for the reference')
    fetch, derive = [], []
    if not entries[bundled.REFERENCE]['present']:
        fetch.append(bundled.REFERENCE)
    for name in dict.fromkeys(selected):
        if name == bundled.REFERENCE or entries[name]['present']:
            continue
        (derive if name in bundled.gguf_dl.DERIVED_QUANTS else fetch).append(name)
    qbin = Path(args.quantize_bin) if args.quantize_bin else bundled.quantize_bin(root)
    derive_rows = [{'name': n, 'from': bundled.gguf_dl.DERIVED_QUANTS[n], 'tool': 'llama-quantize',
                    'quantizeBin': qbin.as_posix(), 'available': qbin.is_file()} for n in derive]
    total = sum(int(entries[n].get('bytes') or 0) for n in fetch)
    cache = root / bundled.CACHE_DIR
    out = {'ok': True, 'command': 'models download', 'repo': manifest.get('repo'),
           'revision': manifest.get('revision'), 'root': root.as_posix(),
           'quants': selected, 'fetch': fetch, 'derive': derive_rows,
           'downloadBytes': total, 'cacheDir': cache.as_posix()}
    if not args.yes:
        out['action'] = 'plan'
        lines = [f"plan: fetch {', '.join(fetch) or 'nothing'} ({bundled.fmt_bytes(total)}), "
                 f"derive {', '.join(derive) or 'nothing'}  root: {root}"]
        for d in derive_rows:
            lines.append(f"  derive {d['name']} from {d['from']} with {d['tool']} "
                         f"({'available' if d['available'] else 'missing ' + d['quantizeBin']})")
        lines.append('re-run with --yes to download')
        return _emit(out, args.json, '\n'.join(lines))
    result = bundled.download_bundled(manifest, selected, root, log=_err,
                                      quantize_bin_path=qbin)
    refreshed = bundled.manifest_entries(manifest, root)
    rows = _entry_rows(refreshed)
    run_args = []
    ref = refreshed.get(bundled.REFERENCE)
    if ref and ref.get('present'):
        run_args = ['--reference', Path(ref['path']).as_posix()]
        for name in selected:
            e = refreshed.get(name)
            if name != bundled.REFERENCE and e and e.get('present'):
                run_args += ['--quant', f"{name}={Path(e['path']).as_posix()}"]
    out.update(action='download', result=result, entries=rows, runArgs=run_args)
    lines = [str(result)]
    if run_args:
        lines.append('run args: ' + ' '.join(run_args))
    return _emit(out, args.json, '\n'.join(lines))


# ------------------------------------------------------------------ parser/dispatch
def add_parsers(sub):
    p = sub.add_parser('hub', help='Hugging Face links: inspect, find quants, download')
    hs = p.add_subparsers(dest='hub_cmd', required=True)
    q = hs.add_parser('inspect', help='pinned sha, assets, cautions, suggested reference')
    q.add_argument('link')
    q.add_argument('--json', action='store_true')
    q = hs.add_parser('find', help='quantised repos for a base model (or base of a quant link)')
    q.add_argument('link')
    q.add_argument('--limit', type=int, default=20)
    q.add_argument('--json', action='store_true')
    q = hs.add_parser('download', help='download GGUF assets or a checkpoint (needs --yes)')
    q.add_argument('link')
    q.add_argument('--asset', action='append', default=[], metavar='KEY')
    q.add_argument('--quant', action='append', default=[], metavar='NAME')
    q.add_argument('--reference', action='store_true')
    q.add_argument('--cache-dir', default=None, metavar='DIR')
    q.add_argument('--yes', action='store_true')
    q.add_argument('--json', action='store_true')

    p = sub.add_parser('models', help='bundled LFM3-1.7B weights: list and download')
    ms = p.add_subparsers(dest='models_cmd', required=True)
    q = ms.add_parser('list', help='bundled manifest entries with present/missing/size/derived')
    q.add_argument('--root', default=None, metavar='DIR')
    q.add_argument('--json', action='store_true')
    q = ms.add_parser('download', help='download selected missing bundled weights + BF16 (needs --yes)')
    q.add_argument('--quants', default=None, metavar='Q8_0,Q4_K_M')
    q.add_argument('--root', default=None, metavar='DIR')
    q.add_argument('--quantize-bin', default=None, metavar='PATH')
    q.add_argument('--yes', action='store_true')
    q.add_argument('--json', action='store_true')


_HANDLERS = {
    ('hub', 'inspect'): cmd_inspect,
    ('hub', 'find'): cmd_find,
    ('hub', 'download'): cmd_download,
    ('models', 'list'): cmd_models_list,
    ('models', 'download'): cmd_models_download,
}


def dispatch(args, argv):
    """Run a hub/models subcommand; None when the command is not ours."""
    if args.cmd == 'hub':
        key = (args.cmd, getattr(args, 'hub_cmd', None))
    elif args.cmd == 'models':
        key = (args.cmd, getattr(args, 'models_cmd', None))
    else:
        return None
    handler = _HANDLERS.get(key)
    if handler is None:
        return None
    try:
        return handler(args)
    except (hub.HubError, ValueError, RuntimeError, OSError) as exc:
        msg = hub._redact(str(exc))
        if getattr(args, 'json', False):
            print(json.dumps({'ok': False, 'error': msg}, ensure_ascii=False))
        else:
            _err(f'error: {msg}')
        return EXIT_ERROR

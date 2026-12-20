"""Receipt: hashes and environment for one quant check run, plus verification.

build_receipt() collects, from a fidelity result and an outcomes result:
  models      every GGUF (reference + quants): path, sha256, bytes
  workloads   prompt file and workload files: file sha256 + canonical content sha256
  refpack     manifest.json sha256, data sha256, workload prompts hash
  binaries    every existing file in the qc_logits command (binary, or python + script)
  engine      llama.cpp commit, build flags, backend, threads, n_gpu_layers, GPU, driver
  environment OS, Python version, CUDA toolkit version
  noiseFloor  measured noise floor (file + sha256, model sha256, floor values) or
              {'status': 'not measured'}
  commands    the CLI commands and the qc_logits commands that reproduce the run

verify_receipt() re-hashes every file entry and recomputes the canonical workload
hashes; any missing file or mismatch is reported (fail closed).
"""
import json
import platform
import re
import time
from pathlib import Path

from . import engine, model_files, noise, refpack, workloads

RECEIPT_FORMAT = 'quantcheck-receipt/1'
_NVCC_RELEASE = re.compile(r'release\s+(\d+\.\d+)')


class ReceiptError(RuntimeError):
    """The receipt cannot be built or its input results are inconsistent."""


def sha256_file(path):
    return refpack.sha256_file(path)


def cuda_version(build_flags=None, nvcc=None):
    """CUDA toolkit version: nvcc --version, else the CMake CUDA compiler version."""
    import subprocess
    exe = nvcc or 'nvcc'
    try:
        res = subprocess.run([exe, '--version'], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        res = None
    if res is not None and res.returncode == 0:
        m = _NVCC_RELEASE.search(res.stdout or '')
        if m:
            return m.group(1)
    ver = (build_flags or {}).get('CMAKE_CUDA_COMPILER_VERSION')
    if isinstance(ver, str) and ver.strip():
        m = re.match(r'(\d+\.\d+)', ver.strip())
        if m:
            return m.group(1)
    return None


def environment(build_flags=None, nvcc=None):
    """OS, Python and CUDA toolkit version for the receipt."""
    return {
        'os': platform.platform(),
        'system': platform.system(),
        'release': platform.release(),
        'machine': platform.machine(),
        'python': platform.python_version(),
        'cudaVersion': cuda_version(build_flags, nvcc=nvcc),
    }


def _model_entries(fidelity, outcomes):
    entries, seen = [], set()

    def add(role, name, info, where):
        if not isinstance(info, dict) or not info.get('path'):
            raise ReceiptError(f'{where}: model entry without path')
        sha = info.get('sha256')
        if not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha):
            raise ReceiptError(f'{where}: model {name} has no sha256')
        path = str(info['path']).replace('\\', '/')
        key = (role, name, path, sha)
        if key in seen:
            return
        seen.add(key)
        entry = {'role': role, 'name': name, 'path': path, 'sha256': sha,
                 'bytes': info.get('bytes')}
        assets = info.get('assets')
        if info.get('kind') == 'directory' or assets:
            if not isinstance(assets, list) or not assets:
                raise ReceiptError(f'{where}: directory model {name} has no asset list')
            clean = []
            for a in assets:
                if (not isinstance(a, dict) or not isinstance(a.get('path'), str)
                        or not re.fullmatch(r'[0-9a-f]{64}', str(a.get('sha256') or ''))
                        or not isinstance(a.get('bytes'), int) or isinstance(a.get('bytes'), bool)):
                    raise ReceiptError(f'{where}: malformed asset entry for model {name}')
                clean.append({'path': a['path'], 'sha256': a['sha256'], 'bytes': a['bytes']})
            clean.sort(key=lambda a: a['path'])
            entry['kind'] = 'directory'
            entry['assets'] = clean
        elif info.get('kind'):
            entry['kind'] = info['kind']
        entries.append(entry)

    variants = fidelity.get('variants') or []
    if not variants:
        raise ReceiptError('fidelity result has no variants')
    ref = variants[0].get('referencePack') or {}
    label = 'Reference' if 'Reference' in (outcomes.get('weights') or {}) and 'BF16' not in outcomes['weights'] else 'BF16'
    add('reference', label, ref.get('model') or {}, 'fidelity.referencePack.model')
    for v in variants:
        for name, q in (v.get('quants') or {}).items():
            add('quant', name, q.get('quant') or {}, f'fidelity.quants.{name}')
    for name, w in (outcomes.get('weights') or {}).items():
        if not any(e['name'] == name for e in entries):
            add('quant', name, w, f'outcomes.weights.{name}')
    return entries


def _workload_entries(fidelity, outcomes, root):
    entries = []
    ref = ((fidelity.get('variants') or [{}])[0].get('referencePack') or {})
    wl = ref.get('workload') or {}
    if wl.get('promptsFile'):
        path = Path(wl['promptsFile'])
        full = path if path.is_absolute() else Path(root) / path
        if not full.exists():
            raise ReceiptError(f'prompts file not found: {wl["promptsFile"]}')
        entries.append({'kind': 'prompts', 'name': path.name,
                        'path': str(wl['promptsFile']).replace('\\', '/'),
                        'fileSha256': sha256_file(full),
                        'contentSha256': wl.get('promptsSha256')})
    for preset in outcomes.get('presets') or []:
        file = preset.get('file')
        if not file:
            raise ReceiptError('outcomes preset without file')
        path = Path(file)
        full = path if path.is_absolute() else Path(root) / path
        if not full.exists():
            raise ReceiptError(f'workload file not found: {file}')
        entries.append({'kind': 'workload', 'name': path.stem,
                        'path': str(file).replace('\\', '/'),
                        'fileSha256': sha256_file(full),
                        'contentSha256': preset.get('sha256'),
                        'promptsSha256': preset.get('promptsSha256'),
                        'caseCount': preset.get('caseCount')})
    return entries


def _refpack_entry(fidelity, root):
    ref = ((fidelity.get('variants') or [{}])[0].get('referencePack') or {})
    pack_dir = ref.get('dir')
    if not pack_dir:
        raise ReceiptError('fidelity result has no reference pack directory')
    pack = Path(pack_dir)
    full = pack if pack.is_absolute() else Path(root) / pack
    mpath = full / refpack.MANIFEST_FILE
    if not mpath.exists():
        raise ReceiptError(f'reference pack manifest missing: {mpath}')
    try:
        manifest = json.loads(mpath.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReceiptError(f'cannot read {mpath}: {exc}') from None
    data = manifest.get('data') or {}
    if data.get('file') != refpack.DATA_FILE:
        raise ReceiptError(f'{mpath}: unexpected data file {data.get("file")!r}')
    if data.get('sha256') != ref.get('data', {}).get('sha256'):
        raise ReceiptError(f'{mpath}: data sha256 differs from the fidelity result')
    return {
        'dir': str(pack_dir).replace('\\', '/'),
        'format': manifest.get('format'),
        'manifestSha256': sha256_file(mpath),
        'dataFile': data.get('file'),
        'dataSha256': data.get('sha256'),
        'promptsSha256': (manifest.get('workload') or {}).get('promptsSha256'),
        'modelSha256': (manifest.get('model') or {}).get('sha256'),
    }


def _binary_entries(binary):
    tokens = [binary] if isinstance(binary, str) else list(binary or [])
    if tokens[1:] == ['-m', 'quantcheck.hf_logits']:
        tokens += [Path(__file__).with_name(f'{module}.py') for module in ('hf_logits', 'checkpoints', 'exl3')]
    entries = []
    for token in tokens:
        p = Path(str(token))
        if not p.is_file():
            continue
        entries.append({'path': str(token).replace('\\', '/'), 'sha256': sha256_file(p),
                        'bytes': p.stat().st_size})
    if not entries:
        raise ReceiptError(f'no binary file found in {tokens!r}')
    return entries


def _engine_block(fidelity, outcomes):
    ref_engine = ((fidelity.get('variants') or [{}])[0].get('referencePack') or {}).get('engine') or {}
    out_engine = outcomes.get('engine') or {}
    if not ref_engine:
        raise ReceiptError('fidelity result has no engine provenance')
    for key in ('llamaCommit', 'backend', 'n_gpu_layers', 'threads'):
        if out_engine and key in out_engine and key in ref_engine and out_engine[key] != ref_engine[key]:
            raise ReceiptError(f'engine provenance differs between fidelity and outcomes on {key}: '
                               f'{ref_engine[key]!r} != {out_engine[key]!r}')
    flags = ref_engine.get('buildFlags') or {}
    return {
        'llamaCommit': ref_engine.get('llamaCommit'),
        'buildFlags': flags,
        'runtime': ref_engine.get('runtime') or flags.get('runtime'),
        'backend': ref_engine.get('backend'),
        'n_gpu_layers': ref_engine.get('n_gpu_layers'),
        'threads': ref_engine.get('threads'),
        'threadsBatch': ref_engine.get('threadsBatch'),
        'device': ref_engine.get('device'),
        'gpu': ref_engine.get('gpu'),
        'driver': ref_engine.get('driver'),
    }


def _noise_entry(fidelity, noise_floor, noise_floor_path, root):
    """Measured noise floor -> receipt block (or {'status': 'not measured'})."""
    if noise_floor is None:
        return {'status': 'not measured'}
    try:
        noise.check_noise_floor(noise_floor)
    except noise.NoiseError as exc:
        raise ReceiptError(str(exc)) from None
    ref_model = (((fidelity.get('variants') or [{}])[0].get('referencePack') or {})
                 .get('model') or {}).get('sha256')
    noise_model = (noise_floor.get('model') or {}).get('sha256')
    if ref_model and noise_model and ref_model != noise_model:
        raise ReceiptError('noise floor was measured on a different model than the reference pack')
    f = noise_floor['floor']
    entry = {
        'status': 'measured',
        'file': None,
        'sha256': None,
        'modelSha256': noise_model,
        'promptsSha256': (noise_floor.get('workload') or {}).get('promptsSha256'),
        'base': noise_floor.get('base'),
        'kldMeanMax': f['kldMeanMax'],
        'kldMaxMax': f['kldMaxMax'],
        'flipMaxMargin': f['flipMaxMargin'],
        'confidentFlipRateMax': f['confidentFlipRateMax'],
        'marginThreshold': f['marginThreshold'],
        'threads': f.get('threads'),
        'backends': f.get('backends'),
    }
    if noise_floor_path:
        rel = str(noise_floor_path).replace('\\', '/')
        full = Path(rel)
        full = full if full.is_absolute() else Path(root) / full
        if not full.is_file():
            raise ReceiptError(f'noise floor file not found: {noise_floor_path}')
        entry['file'] = rel
        entry['sha256'] = sha256_file(full)
    return entry


def build_receipt(fidelity, outcomes, *, binary=None, commands=(), root='.', nvcc=None,
                   created=None, noise_floor=None, noise_floor_path=None):
    """Fidelity + outcomes + binary command (+ noise floor) -> receipt dict. Fail closed."""
    if not isinstance(fidelity, dict) or fidelity.get('format') != 'quantcheck-fidelity/1':
        raise ReceiptError('fidelity result: expected format quantcheck-fidelity/1')
    if not isinstance(outcomes, dict) or outcomes.get('format') != 'quantcheck-outcomes/1':
        raise ReceiptError('outcomes result: expected format quantcheck-outcomes/1')
    eng = _engine_block(fidelity, outcomes)
    noise_entry = _noise_entry(fidelity, noise_floor, noise_floor_path, root)
    return {
        'format': RECEIPT_FORMAT,
        'createdUtc': created or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': {'name': fidelity.get('model'), 'repo': fidelity.get('repo'),
                  'revision': fidelity.get('revision')},
        'models': _model_entries(fidelity, outcomes),
        'workloads': _workload_entries(fidelity, outcomes, root),
        'refpack': _refpack_entry(fidelity, root),
        'binaries': _binary_entries(binary if binary is not None else engine.DEFAULT_BIN),
        'engine': eng,
        'environment': environment(eng.get('buildFlags'), nvcc=nvcc),
        'noiseFloor': noise_entry,
        'commands': list(commands),
    }


def verify_receipt(receipt_path, root='.'):
    """Re-check every hash in a receipt -> {'ok', 'checked', 'failures', 'receipt'}."""
    p = Path(receipt_path)
    try:
        doc = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReceiptError(f'cannot read receipt {receipt_path}: {exc}') from None
    if not isinstance(doc, dict) or doc.get('format') != RECEIPT_FORMAT:
        raise ReceiptError(f'{receipt_path}: not a {RECEIPT_FORMAT} receipt')
    for section in ('models', 'workloads', 'refpack', 'binaries'):
        if section not in doc:
            raise ReceiptError(f'{receipt_path}: missing section {section!r}')
    base = Path(root)
    failures = []
    checked = 0

    def resolve(rel):
        q = Path(str(rel))
        return q if q.is_absolute() else base / q

    def check_file(label, rel, sha, size=None):
        nonlocal checked
        checked += 1
        f = resolve(rel)
        if not f.exists():
            failures.append({'what': label, 'path': str(rel), 'reason': 'missing'})
            return
        actual = sha256_file(f)
        if actual != sha:
            failures.append({'what': label, 'path': str(rel), 'reason': 'sha256 mismatch',
                             'expected': sha, 'actual': actual})
            return
        if size is not None and f.stat().st_size != size:
            failures.append({'what': label, 'path': str(rel), 'reason': 'size mismatch',
                             'expected': size, 'actual': f.stat().st_size})

    def check_model(label, rel, m):
        nonlocal checked
        checked += 1
        f = resolve(rel)
        if not f.exists():
            failures.append({'what': label, 'path': str(rel), 'reason': 'missing'})
            return
        try:
            man = model_files.model_manifest(f)
        except model_files.ModelFilesError as exc:
            failures.append({'what': label, 'path': str(rel), 'reason': f'invalid model: {exc}'})
            return
        stored = m.get('assets')
        asset_failures = []
        if stored is not None:
            if not isinstance(stored, list):
                raise ReceiptError(f'{receipt_path}: malformed assets for {label}')
            old = {}
            for a in stored:
                if not isinstance(a, dict) or not isinstance(a.get('path'), str) \
                        or not isinstance(a.get('sha256'), str):
                    raise ReceiptError(f'{receipt_path}: malformed assets entry for {label}')
                old[a['path']] = a
            if man.get('kind') != 'directory':
                asset_failures.append({'what': label, 'path': str(rel), 'reason': 'not a directory'})
                failures.extend(asset_failures)
                return
            cur = {a['path']: a for a in man.get('assets') or []}
            missing = sorted(p for p in old if p not in cur)
            added = sorted(p for p in cur if p not in old)
            renames = {}
            for p in list(missing):
                match = next((q for q in added if cur[q]['sha256'] == old[p].get('sha256')), None)
                if match is not None:
                    renames[p] = match
                    added.remove(match)
                    missing.remove(p)
            for p in missing:
                asset_failures.append({'what': label, 'path': str(rel), 'asset': p,
                                       'reason': 'missing'})
            for p in added:
                asset_failures.append({'what': label, 'path': str(rel), 'asset': p,
                                       'reason': 'added'})
            for p, q in sorted(renames.items()):
                asset_failures.append({'what': label, 'path': str(rel), 'asset': p,
                                       'reason': 'renamed', 'renamedTo': q})
            for p in sorted(set(old) & set(cur)):
                if old[p].get('sha256') != cur[p]['sha256']:
                    asset_failures.append({'what': label, 'path': str(rel), 'asset': p,
                                           'reason': 'sha256 mismatch',
                                           'expected': old[p].get('sha256'),
                                           'actual': cur[p]['sha256']})
                elif old[p].get('bytes') is not None and old[p]['bytes'] != cur[p]['bytes']:
                    asset_failures.append({'what': label, 'path': str(rel), 'asset': p,
                                           'reason': 'size mismatch',
                                           'expected': old[p]['bytes'], 'actual': cur[p]['bytes']})
        failures.extend(asset_failures)
        if asset_failures:
            return
        if man['sha256'] != m['sha256']:
            failures.append({'what': label, 'path': str(rel), 'reason': 'sha256 mismatch',
                             'expected': m['sha256'], 'actual': man['sha256']})
        elif m.get('bytes') is not None and man['bytes'] != m.get('bytes'):
            failures.append({'what': label, 'path': str(rel), 'reason': 'size mismatch',
                             'expected': m.get('bytes'), 'actual': man['bytes']})

    for m in doc['models']:
        if not isinstance(m, dict) or 'path' not in m or 'sha256' not in m:
            raise ReceiptError(f'{receipt_path}: malformed models entry')
        check_model(f"model {m.get('name')}", m['path'], m)
    for w in doc['workloads']:
        if not isinstance(w, dict) or 'path' not in w:
            raise ReceiptError(f'{receipt_path}: malformed workloads entry')
        if w.get('fileSha256'):
            check_file(f"workload {w.get('name')}", w['path'], w['fileSha256'])
        if w.get('kind') == 'workload' and w.get('contentSha256'):
            checked += 1
            try:
                loaded = workloads.load_workload(resolve(w['path']))
            except workloads.WorkloadError as exc:
                failures.append({'what': f"workload {w.get('name')}", 'path': w['path'],
                                 'reason': f'invalid workload: {exc}'})
                continue
            if loaded['sha256'] != w['contentSha256']:
                failures.append({'what': f"workload {w.get('name')}", 'path': w['path'],
                                 'reason': 'content sha256 mismatch',
                                 'expected': w['contentSha256'], 'actual': loaded['sha256']})
    rp = doc['refpack']
    if not isinstance(rp, dict) or 'dir' not in rp:
        raise ReceiptError(f'{receipt_path}: malformed refpack entry')
    if rp.get('manifestSha256'):
        check_file('refpack manifest', f"{rp['dir']}/{refpack.MANIFEST_FILE}", rp['manifestSha256'])
    if rp.get('dataSha256'):
        checked += 1
        data_rel = f"{rp['dir']}/{rp.get('dataFile') or refpack.DATA_FILE}"
        data_path = resolve(data_rel)
        if not data_path.exists():
            failures.append({'what': 'refpack data', 'path': data_rel, 'reason': 'missing'})
        else:
            actual = sha256_file(data_path)
            if actual != rp['dataSha256']:
                failures.append({'what': 'refpack data', 'path': data_rel,
                                 'reason': 'sha256 mismatch', 'expected': rp['dataSha256'],
                                 'actual': actual})
    for b in doc['binaries']:
        if not isinstance(b, dict) or 'path' not in b or 'sha256' not in b:
            raise ReceiptError(f'{receipt_path}: malformed binaries entry')
        check_file(f"binary {b['path']}", b['path'], b['sha256'], b.get('bytes'))
    nf = doc.get('noiseFloor')
    if isinstance(nf, dict) and nf.get('file') and nf.get('sha256'):
        check_file('noise floor', nf['file'], nf['sha256'])
    return {'ok': not failures, 'checked': checked, 'failures': failures, 'receipt': doc}

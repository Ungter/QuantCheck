"""quantcheck command line: refpack, run, report, verify-receipt, noise, tui.

    python -m quantcheck refpack --model BF16.gguf --prompts prompts.json --out DIR
    python -m quantcheck run --models models.json --workloads a.jsonl ... --out DIR
    python -m quantcheck report --run DIR --config quantcheck.toml
    python -m quantcheck verify-receipt --receipt receipt.json
    python -m quantcheck tui [<run arguments> | --replay DIR]   (interactive setup by default)

Exit codes: 0 pass, 1 thresholds failed (report), 2 usage or validation error.
Everything is fail closed: a missing model, a corrupted reference pack, a bad
config or a failing binary exits 2 with a one-line error on stderr.

`run` writes <out>/events.jsonl (events.py) next to the results; with
`--backends cuda,cpu` the first backend writes the usual results to <out>,
every further one to <out>/backends/<name>, and devices.json compares them.
"""
import argparse
import contextlib
import hashlib
import json
import platform
import shlex
import sys
import time
from pathlib import Path

from . import checkpoints, model_files, paths
from . import config as qconfig
from . import detok, engine, events, judge, metrics, noise, outcomes, outputs, perf, receipt, refpack, report, scorer, template, workloads
from . import cmd_datasets

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
DEFAULT_WORKLOADS = [paths.resource_str(n) for n in (
    'workloads/qa-exact.jsonl', 'workloads/json-extract.jsonl', 'workloads/tool-calls.jsonl')]
DEFAULT_PROMPTS = paths.resource_str('tools/lfm3_prompts.json')
TEXT_LIMIT = 400
MAX_KEEP_CONFIDENT = 10
MAX_KEEP_NEAR = 5
BACKENDS = ('cpu', 'cuda')
DEVICES_FORMAT = 'quantcheck-devices/1'
MAX_DIFFER_IDS = 20


class CliError(RuntimeError):
    """Usage or validation error (exit code 2)."""


def _clip(text, limit=TEXT_LIMIT):
    text = '' if text is None else str(text)
    return text if len(text) <= limit else text[:limit] + '...'


def _bin_argv(args):
    tokens = list(getattr(args, 'bin', None) or [])
    if not tokens and getattr(args, 'model', None) and Path(args.model).is_dir():
        return checkpoints.command()
    return tokens or [engine.DEFAULT_BIN]


def _ngl(backend):
    return 99 if backend == 'cuda' else 0


def _threads(value):
    try:
        return engine.parse_threads(value)
    except ValueError as exc:
        raise CliError(str(exc)) from None


def _write_json(path, doc):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8')
    return p


def _qc_argv(binary, mode, model, prompts, out, *, k, steps=None, chat=False, no_bos=False,
             stop_eog=False):
    cmd = list(binary) + ['--mode', mode, '--model', str(model), '--prompts', str(prompts),
                          '--out', str(out), '--k', str(k)]
    if steps is not None:
        cmd += ['--steps', str(steps)]
    if chat:
        cmd += ['--chat']
    if no_bos:
        cmd += ['--no-bos']
    if stop_eog:
        cmd += ['--stop-eog']
    return cmd


def _header_of(workdir):
    files = sorted(Path(workdir).glob('gen.*.jsonl'))
    if not files:
        raise CliError(f'no gen output under {workdir}')
    with open(files[0], 'r', encoding='utf-8') as f:
        return json.loads(f.readline())


# --------------------------------------------------------------- thresholds

def _add_threshold_flags(p):
    p.add_argument('--config', default=None, help='threshold file (quantcheck.toml or .json)')
    p.add_argument('--margin-threshold', type=float, default=None,
                   help='near-tie / confident flip boundary in nats (default ln 2)')
    p.add_argument('--max-kld', type=float, default=None, help='max mean KLD per quant')
    p.add_argument('--max-confident-flip-rate', type=float, default=None,
                   help='max confident flips / positions per quant (0..1)')
    p.add_argument('--max-outcome-regressions', type=int, default=None,
                   help='max outcome regressions per quant and preset (default for all presets)')
    p.add_argument('--preset-regressions', action='append', default=[], metavar='NAME=N',
                   help='max outcome regressions for one preset (repeatable)')
    p.add_argument('--max-implausible-rate', type=float, default=None,
                   help='max implausible judged answer tokens / judged tokens per quant (0..1)')
    p.add_argument('--strict-gate', action='store_true',
                   help='pass a quant only when every check is a clear pass (95%% interval '
                        'under the threshold) and outcomes are judged on net regressions')


def _resolve_thresholds(args):
    cfg = qconfig.default_config()
    if getattr(args, 'config', None):
        cfg = qconfig.load_config(args.config)
    try:
        presets = qconfig.parse_preset_regressions(getattr(args, 'preset_regressions', None))
    except qconfig.ConfigError as exc:
        raise CliError(str(exc)) from None
    try:
        cfg = qconfig.merge_config(
            cfg, max_kld=args.max_kld, max_confident_flip_rate=args.max_confident_flip_rate,
            max_outcome_regressions=args.max_outcome_regressions, preset_regressions=presets,
            margin_threshold=args.margin_threshold,
            max_implausible_rate=getattr(args, 'max_implausible_rate', None),
            strict_gate=getattr(args, 'strict_gate', False))
    except qconfig.ConfigError as exc:
        raise CliError(str(exc)) from None
    if args.config and not qconfig.has_thresholds(cfg):
        raise CliError(f'{args.config}: no max_* threshold set')
    return cfg


def report_command(run_dir, out_json, out_html, out_receipt, thresholds, *, noise_floor_path=None,
                   binary=None, checkpoint=False):
    """Shell-quoted `python -m quantcheck report ...` reproducing this report: the config
    source, every effective threshold override, gate, noise floor, outputs and binary."""
    parts = ['python', '-m', 'quantcheck', 'report', '--run', Path(run_dir).as_posix()]
    if thresholds.get('source'):
        parts += ['--config', str(thresholds['source'])]
    for key, flag in (('maxKld', '--max-kld'),
                      ('maxConfidentFlipRate', '--max-confident-flip-rate'),
                      ('maxImplausibleRate', '--max-implausible-rate')):
        if thresholds.get(key) is not None:
            parts += [flag, repr(thresholds[key])]
    reg = thresholds['maxOutcomeRegressions']
    if reg['default'] is not None:
        parts += ['--max-outcome-regressions', str(reg['default'])]
    for name, n in reg['presets'].items():
        parts += ['--preset-regressions', f'{name}={n}']
    parts += ['--margin-threshold', repr(thresholds['marginThreshold'])]
    if thresholds.get('gate') == 'strict':
        parts += ['--strict-gate']
    if noise_floor_path:
        parts += ['--noise-floor', Path(noise_floor_path).as_posix()]
    parts += ['--out', Path(out_json).as_posix(), '--html', Path(out_html).as_posix(),
              '--receipt', Path(out_receipt).as_posix()]
    tokens = [str(t) for t in binary] if binary else []
    if tokens and not checkpoint and tokens != checkpoints.command() \
            and tokens != [engine.DEFAULT_BIN]:
        for token in tokens:
            parts += ['--bin', token]
    return shlex.join(parts)


# ------------------------------------------------------------------- refpack

def _load_noise_floor(path):
    doc = _load_json(path, 'noise floor')
    try:
        noise.check_noise_floor(doc)
    except noise.NoiseError as exc:
        raise CliError(str(exc)) from None
    return doc


def _cache_dir(args):
    """--cache-dir DIR, or the default repo cache/reference; None with --no-cache."""
    if getattr(args, 'no_cache', False):
        return None
    raw = getattr(args, 'cache_dir', None)
    return Path(raw) if raw else model_files.default_cache_dir()


def _typed_prompts(out_dir, prompts):
    """Write --prompt TEXT values to <out_dir>/typed-prompts.json (never overwrites) -> path."""
    payload = {'prompts': [{'id': f'p{i}', 'prompt': text} for i, text in enumerate(prompts)]}
    text = json.dumps(payload, ensure_ascii=False, indent=1) + '\n'
    path = Path(out_dir) / 'typed-prompts.json'
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_text(encoding='utf-8') != text:
                raise CliError(f'{path} exists with different content; '
                               'use another --out or remove the file')
        else:
            with open(path, 'x', encoding='utf-8', newline='\n') as stream:
                stream.write(text)
    except OSError as exc:
        raise CliError(f'cannot write {path}: {exc}') from None
    return path


def _prompts_arg(args, out_dir):
    """--prompt TEXT (repeatable) -> typed-prompts.json in out_dir; else --prompts."""
    prompts = getattr(args, 'prompt', None) or []
    if prompts:
        return str(_typed_prompts(out_dir, prompts))
    if not Path(args.prompts).is_file():
        raise CliError(f'prompts file not found: {args.prompts}')
    return args.prompts


def cmd_refpack(args):
    model = Path(args.model)
    if not model.is_file() and not model.is_dir():
        raise CliError(f'model not found: {model}')
    args.prompts = _prompts_arg(args, args.out)
    threads = _threads(args.threads)
    ngl = _ngl(args.backend)
    manifest = refpack.build_refpack(
        model, args.prompts, args.out, binary=_bin_argv(args), k=args.k, steps=args.steps,
        chat=args.chat, threads=threads, ngl=ngl, llama_repo=args.llama_repo,
        build_dir=args.build_dir, gpu=engine.gpu_info(), cache_dir=_cache_dir(args))
    print(f"refpack: {manifest['workload']['positions']} positions, "
          f"k={manifest['workload']['k']}, chat={manifest['workload']['chat']}, "
          f"backend={manifest['engine']['backend']}, gpu={manifest['engine']['gpu']}, "
          f"data sha256={manifest['data']['sha256']}")
    return EXIT_OK


# ------------------------------------------------------------------------ run

def _resolve_models(args):
    manifest = None
    if args.models:
        p = Path(args.models)
        try:
            manifest = json.loads(p.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise CliError(f'cannot read models manifest {p}: {exc}') from None
        if not isinstance(manifest, dict) or not isinstance(manifest.get('quants'), dict):
            raise CliError(f'{p}: expected a manifest with a "quants" object')
    ref_path = args.reference
    if not ref_path and manifest:
        ref = manifest['quants'].get('BF16')
        if isinstance(ref, dict):
            ref_path = ref.get('path')
    if not ref_path:
        raise CliError('no reference model: give --reference PATH or --models with BF16')
    quants = {}
    if args.quant:
        for item in args.quant:
            if '=' not in item:
                raise CliError(f'--quant expects NAME=PATH, got {item!r}')
            name, _, path = item.partition('=')
            name = name.strip()
            if not name or not path.strip():
                raise CliError(f'--quant expects NAME=PATH, got {item!r}')
            if name in quants:
                raise CliError(f'duplicate quant name {name!r}')
            quants[name] = path.strip()
    elif manifest:
        names = [n.strip() for n in (args.quants or '').split(',') if n.strip()]
        if not names:
            names = [n for n in manifest['quants'] if n != 'BF16']
        for name in names:
            q = manifest['quants'].get(name)
            if not isinstance(q, dict) or not q.get('path'):
                raise CliError(f'models manifest lacks quant {name!r}')
            quants[name] = q['path']
    else:
        raise CliError('no quant models: give --quant NAME=PATH or --models')
    if not quants:
        raise CliError('no quant models given')
    for label, path in [('reference', ref_path)] + list(quants.items()):
        if not isinstance(path, str) or not (Path(path).is_file() or Path(path).is_dir()):
            raise CliError(f'{label} model not found: {path}')
        if Path(path).suffix.lower() == '.safetensors' and Path(path).is_file():
            raise CliError(f'{label}: select the checkpoint folder, not a single safetensors shard')
    return manifest, str(ref_path), quants


def _enrich_metrics(m, data, vocab, labels):
    """Cap flip examples (confident first), decode tokens and add the continuation context."""
    out = dict(m)
    examples = list(m.get('flipExamples') or [])
    confident = sorted((e for e in examples if e.get('class') == metrics.CONFIDENT),
                       key=lambda e: -float(e.get('refMargin', 0.0)))
    near = sorted((e for e in examples if e.get('class') == metrics.NEAR_TIE),
                  key=lambda e: -float(e.get('refMargin', 0.0)))
    keep = confident[:MAX_KEEP_CONFIDENT] + near[:MAX_KEEP_NEAR]
    enriched = []
    for e in keep:
        item = dict(e)
        pi = e.get('prompt')
        item['promptLabel'] = labels[pi] if isinstance(pi, int) and 0 <= pi < len(labels) else f'p{pi}'
        if vocab is not None:
            try:
                item['refText'] = detok.decode(vocab, [int(e['refToken'])])
                item['quantText'] = detok.decode(vocab, [int(e['quantToken'])])
                sel = data['prompt_index'] == pi
                ref_tokens = data['token'][sel]
                pos = e.get('pos')
                if isinstance(pos, int) and 0 <= pos <= ref_tokens.size:
                    item['context'] = detok.decode(vocab, [int(t) for t in ref_tokens[:pos]])
            except (detok.DetokError, KeyError, TypeError, ValueError):
                pass
        enriched.append(item)
    out['flipExamples'] = enriched
    out['flipExamplesTotal'] = len(examples)
    return out


def cmd_run(args, argv, emitter=None):
    """`run` subcommand. A caller (the TUI) may pass a fresh events.Emitter to watch
    the run through listeners or subscribe() and to cancel it (emitter.cancel); it
    stays open afterwards. Without one, cmd_run owns an emitter for events.jsonl."""
    return execute_run(prepare_run(args, argv), emitter)


def prepare_run(args, argv):
    """Validate the `run` arguments and resolve models, thresholds, noise floor,
    workloads and backends -> run context for execute_run. Raises CliError (exit 2)
    before anything runs."""
    manifest, ref_path, quants = _resolve_models(args)
    args.prompts = _prompts_arg(args, args.out)
    if not 2 <= args.k <= 1000000:
        raise CliError(f'--k must be in 2..1000000 (KLD needs at least 2 tokens), got {args.k}')
    if not 1 <= args.steps <= engine.MAX_STEPS:
        raise CliError(f'--steps must be in 1..{engine.MAX_STEPS}, got {args.steps}')
    if not 1 <= args.gen_k <= 1000:
        raise CliError(f'--gen-k must be in 1..1000, got {args.gen_k}')
    thresholds = _resolve_thresholds(args)
    noise_floor_path = getattr(args, 'noise_floor', None)
    noise_floor = _load_noise_floor(noise_floor_path) if noise_floor_path else None
    loaded = []
    for w in args.workloads:
        try:
            loaded.append(workloads.load_workload(cmd_datasets.resolve_workload(w)))
        except (workloads.WorkloadError, cmd_datasets.DatasetError) as exc:
            raise CliError(str(exc)) from None
    backends = _resolve_backends(args, argv)
    threads = _threads(args.threads)
    needs_chat = args.chat or any('messages' in case for wl in loaded for case in wl['cases'])
    runtimes = checkpoints.validate_group(ref_path, quants, backends, needs_chat=needs_chat)
    reference = 'Reference' if runtimes else 'BF16'
    if any(name.casefold() == reference.casefold() for name in quants):
        raise CliError(f'{reference} is reserved for the reference model')
    if runtimes and args.bin:
        raise CliError('Checkpoint folders use the Python engine; omit the GGUF executable override.')
    binary = checkpoints.command() if runtimes else _bin_argv(args)
    out_dir = Path(args.out)
    if runtimes and any(out_dir.resolve().is_relative_to(Path(path).resolve()) for path in runtimes):
        raise CliError('Save results outside checkpoint folders so their fingerprints remain stable.')
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu = engine.gpu_info()
    return {'args': args, 'argv': argv, 'manifest': manifest, 'refPath': ref_path, 'quants': quants,
            'reference': reference, 'runtimes': runtimes,
            'thresholds': thresholds, 'loaded': loaded, 'noiseFloor': noise_floor,
            'noiseFloorPath': noise_floor_path, 'threads': threads, 'binary': binary, 'gpu': gpu,
            'backends': backends, 'outDir': out_dir,
            'runCmd': 'python -m quantcheck ' + ' '.join(shlex.quote(a) for a in argv)}


def execute_run(ctx, emitter=None):
    """Run a context from prepare_run on every backend -> exit code (see cmd_run)."""
    args, out_dir, backends = ctx['args'], ctx['outDir'], ctx['backends']
    owned, writer = emitter is None, None
    if owned:
        emitter = None if args.no_events else events.Emitter(path=out_dir / events.EVENTS_FILE)
    elif not args.no_events:
        writer = emitter.add_listener(events.EventsWriter(out_dir / events.EVENTS_FILE))
    try:
        if emitter is not None:
            emitter.emit('run_start', **_run_start_fields(ctx, out_dir))
        results = {}
        for backend in backends:
            b_dir = out_dir if backend == backends[0] else out_dir / 'backends' / backend
            results[backend] = _run_backend(ctx, backend, b_dir, emitter)
        if len(backends) > 1:
            devices = _device_comparison(ctx, results, out_dir)
            _write_json(out_dir / 'devices.json', devices)
            _print_devices(devices, out_dir / 'devices.json')
            verdict = devices['verdict']
        else:
            verdict = _verdict_fields(results[backends[0]])
        if emitter is not None:
            emitter.emit('verdict', **verdict)
        return verdict['exitCode']
    except BaseException as exc:
        if emitter is not None:
            _emit_error(emitter, exc)
        raise
    finally:
        if writer is not None:
            emitter.remove_listener(writer)
            writer.close()
        if emitter is not None and owned:
            emitter.close()


def _resolve_backends(args, argv):
    """--backends cuda,cpu -> ['cuda', 'cpu']; without it [--backend]."""
    raw = getattr(args, 'backends', None)
    if raw is None:
        return [args.backend]
    if any(a == '--backend' or a.startswith('--backend=') for a in argv):
        raise CliError('give --backend or --backends, not both')
    names = [b.strip() for b in raw.split(',') if b.strip()]
    if not names:
        raise CliError('--backends is empty')
    for name in names:
        if name not in BACKENDS:
            raise CliError(f'--backends: unknown backend {name!r} (expected {", ".join(BACKENDS)})')
    if len(set(names)) != len(names):
        raise CliError(f'--backends: duplicate backend in {raw!r}')
    return names


def _run_start_fields(ctx, out_dir):
    args = ctx['args']

    def model(path):
        p = Path(path)
        return {'path': p.as_posix(), 'bytes': model_files.model_size(p)}

    models = {ctx['reference']: model(ctx['refPath'])}
    models.update({name: model(path) for name, path in ctx['quants'].items()})
    try:
        commit = None if ctx['runtimes'] else engine.llama_commit(args.llama_repo)
    except engine.EngineError:
        commit = None
    provenance = {
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'command': ctx['runCmd'], 'argv': list(ctx['argv']), 'binary': list(ctx['binary']),
        'llamaCommit': commit, 'gpu': ctx['gpu'], 'threads': ctx['threads'],
        'prompts': Path(args.prompts).as_posix(),
        'workloads': [{'file': w['path'], 'sha256': w['sha256'], 'cases': w['caseCount']}
                      for w in ctx['loaded']],
        'k': args.k, 'steps': args.steps, 'genK': args.gen_k, 'chat': bool(args.chat),
        'noiseFloor': ctx['noiseFloorPath'], 'python': platform.python_version(),
        'os': platform.platform(),
    }
    if ctx['runtimes']:
        provenance['runtimes'] = list(dict.fromkeys(ctx['runtimes'].values()))
    return {'format': events.EVENTS_FORMAT, 'models': models, 'reference': ctx['reference'],
            'quants': list(ctx['quants']), 'backends': list(ctx['backends']),
            'thresholds': events.json_safe(ctx['thresholds']), 'provenance': provenance,
            'out': out_dir.as_posix()}


def _emit_error(emitter, exc):
    if emitter.closed:
        return
    try:
        emitter.emit('error', message=str(exc) or type(exc).__name__,
                     cancelled=emitter.cancel.is_set() or isinstance(exc, KeyboardInterrupt))
    except Exception:   # never mask the original error
        pass


def _verdict_fields(result):
    """One backend's run result -> verdict event fields."""
    rep = result['report']
    if rep is None:
        return {'gated': False, 'passed': None, 'quants': {}, 'smallestQuant': None,
                'exitCode': result['code'], 'backends': None}
    quants = {q['quant']: {'passed': bool(q['passed']), 'failures': events.json_safe(q['failures'])}
              for q in rep['fidelity']['perQuant']}
    return {'gated': True, 'passed': bool(rep['verdict']['passed']), 'quants': quants,
            'smallestQuant': rep['verdict']['smallestQuant'], 'exitCode': result['code'],
            'backends': None}


def _device_comparison(ctx, results, out_dir):
    """Per-backend results of one multi-backend run -> devices.json document."""
    backends = ctx['backends']
    primary = backends[0]
    names = list(ctx['quants'])
    per = {b: _verdict_fields(results[b]) for b in backends}
    runs, data = {}, {}
    for b in backends:
        r = results[b]
        rel = Path(r['dir']).relative_to(out_dir).as_posix()
        pre = '' if rel == '.' else rel + '/'
        runs[b] = {'dir': rel, 'fidelity': f'{pre}fidelity.json', 'outcomes': f'{pre}outcomes.json',
                   'report': f'{pre}report.json' if r['report'] is not None else None,
                   'refpack': f'{pre}refpack', 'refpackDataSha256': r['pack']['data']['sha256'],
                   'engine': r['pack']['engine'], 'exitCode': r['code']}
        _, data[b] = refpack.load_refpack(Path(r['dir']) / 'refpack')
    labels = [str(x) for x in data[primary]['prompt_labels']]
    reference = {}
    for b in backends[1:]:
        if [str(x) for x in data[b]['prompt_labels']] != labels:
            raise CliError(f'reference packs of {primary} and {b} cover different prompts')
        divergence, common, total, identical = {}, 0, 0, 0
        for pi, label in enumerate(labels):
            a = [int(t) for t in data[primary]['token'][data[primary]['prompt_index'] == pi]]
            c = [int(t) for t in data[b]['token'][data[b]['prompt_index'] == pi]]
            div = outcomes.first_divergence(a, c)
            divergence[label] = div['position']
            common += len(a) if div['kind'] == 'identical' else div['position']
            total += len(a)
            identical += div['kind'] == 'identical'
        reference[b] = {'versus': primary, 'positions': total, 'commonPrefixPositions': common,
                        'promptsIdentical': identical, 'prompts': len(labels),
                        'firstDivergence': divergence}
    quants = {}
    for name in names:
        row, agreement = {}, {}
        for b in backends:
            r = results[b]
            m = r['fidelity']['variants'][0]['quants'][name]['metrics']
            row[b] = {'meanKld': events.finite_or_none(m['kld']['mean']),
                      'top1Agree': m['top1Agreement']['agree'], 'positions': m['positions'],
                      'flips': m['flips']['total'], 'nearTie': m['flips']['nearTie'],
                      'confident': m['flips']['confident'],
                      'regressions': {Path(p['file']).stem: p['quants'][name]['summary']['outcomes']['regression']
                                      for p in r['outcomes']['presets']},
                      'passed': per[b]['quants'][name]['passed'] if per[b]['gated'] else None}
        for b in backends[1:]:
            agreement[b] = {}
            for pa, pb in zip(results[primary]['outcomes']['presets'], results[b]['outcomes']['presets']):
                ca = {c['id']: c['class'] for c in pa['quants'][name]['cases']}
                cb = {c['id']: c['class'] for c in pb['quants'][name]['cases']}
                differ = [cid for cid in ca if ca[cid] != cb.get(cid)]
                agreement[b][Path(pa['file']).stem] = {'cases': len(ca), 'sameClass': len(ca) - len(differ),
                                                       'differ': differ[:MAX_DIFFER_IDS]}
        quants[name] = {'backends': row, 'outcomeAgreement': agreement}
    if per[primary]['gated']:
        passing = [n for n in names if all(per[b]['quants'][n]['passed'] for b in backends)]
        sizes = {q['quant']: q['bytes'] for q in results[primary]['report']['fidelity']['perQuant']}
        smallest = None
        if passing and all(sizes.get(n) is not None for n in names):
            smallest = min(passing, key=lambda n: (sizes[n], names.index(n)))
        verdict = {'gated': True, 'passed': bool(passing),
                   'quants': {n: {'passed': n in passing,
                                  'failures': [dict(f, backend=b) for b in backends
                                               for f in per[b]['quants'][n]['failures']]}
                              for n in names},
                   'smallestQuant': smallest, 'exitCode': EXIT_OK if passing else EXIT_FAILED}
    else:
        verdict = {'gated': False, 'passed': None, 'quants': {}, 'smallestQuant': None,
                   'exitCode': EXIT_OK}
    verdict['backends'] = {b: {'passed': per[b]['passed'], 'smallestQuant': per[b]['smallestQuant'],
                               'exitCode': per[b]['exitCode']} for b in backends}
    return {
        'format': DEVICES_FORMAT,
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'command': ctx['runCmd'], 'argv': list(ctx['argv']),
        'llamaCommit': results[primary]['pack']['engine']['llamaCommit'],
        'gpu': ctx['gpu'],
        'backends': list(backends), 'primary': primary,
        'runs': runs, 'reference': reference, 'quants': quants, 'verdict': verdict,
    }


def _print_devices(devices, path):
    for b, ref in devices['reference'].items():
        print(f"devices: {b} vs {ref['versus']} reference tokens: {ref['commonPrefixPositions']}/"
              f"{ref['positions']} in the common greedy prefix, {ref['promptsIdentical']}/"
              f"{ref['prompts']} prompts identical")
    v = devices['verdict']
    if v['gated']:
        per = ', '.join(f"{b} {'PASS' if x['passed'] else 'FAIL'}" for b, x in v['backends'].items())
        if v['passed']:
            print(f"devices: PASS on every backend ({per}), smallest quant: {v['smallestQuant']}")
        else:
            print(f'devices: FAIL, no quant passes on every backend ({per})')
    print(f'wrote {path}')


def _run_backend(ctx, backend, out_dir, emitter):
    """Reference pack, scoring, outcomes and (with thresholds) the report on one backend."""
    args = ctx['args']
    manifest, ref_path, quants = ctx['manifest'], ctx['refPath'], ctx['quants']
    reference = ctx['reference']
    thresholds, loaded = ctx['thresholds'], ctx['loaded']
    noise_floor, noise_floor_path = ctx['noiseFloor'], ctx['noiseFloorPath']
    threads, binary, gpu = ctx['threads'], ctx['binary'], ctx['gpu']
    ngl = _ngl(backend)
    out_dir.mkdir(parents=True, exist_ok=True)
    common = dict(binary=binary, threads=threads, ngl=ngl, llama_repo=args.llama_repo,
                  build_dir=args.build_dir, gpu=gpu)
    env = {'QC_THREADS': str(threads), 'QC_NGL': str(ngl)}
    tool_cmds = []
    quant_names = list(quants)
    print(f'run: reference={ref_path}, quants={quant_names}, backend={backend} '
          f'(QC_NGL={ngl}), threads={threads}', flush=True)

    pack_dir = out_dir / 'refpack'
    t0 = time.monotonic()
    cache_dir = _cache_dir(args)
    cache_info = {}
    mem_kind = 'cuda' if ngl else 'cpu'
    ref_mem = perf.MemorySampler(mem_kind)
    with ref_mem:
        pack = refpack.build_refpack(ref_path, args.prompts, pack_dir, k=args.k, steps=args.steps,
                                     chat=args.chat, emitter=emitter, label=reference,
                                     cache_dir=cache_dir, cache_info=cache_info, **common)
    ref_wall = time.monotonic() - t0
    # A cache hit only copies files, so speed and memory are unmeasured rather than
    # timing the copy.
    cached = bool(cache_info.get('cached'))
    ref_perf = perf.performance_block(tokens=pack['workload']['positions'],
                                      wall_seconds=None if cached else ref_wall,
                                      timing=cache_info.get('genTiming'),
                                      peak_bytes=None if cached else ref_mem.peak,
                                      memory_kind=ref_mem.measured_kind,
                                      size_bytes=pack['model']['bytes'])
    if emitter is not None:
        emitter.emit('performance', backend=backend, quant=reference, role='reference',
                     tokensPerSecond=ref_perf['tokensPerSecond'],
                     peakMemoryBytes=ref_perf['peakMemoryBytes'],
                     memoryKind=ref_perf['memoryKind'], sizeBytes=ref_perf['sizeBytes'])
    tool_cmds.append({'label': 'refpack gen', 'env': env,
                      'argv': _qc_argv(binary, 'gen', ref_path, pack_dir / refpack.GEN_PROMPTS_FILE,
                                       pack_dir / refpack.GEN_RAW_FILE, k=args.k,
                                       steps=args.steps, chat=args.chat)})
    print(f"refpack: {pack['workload']['positions']} positions, k={pack['workload']['k']}, "
          f"backend={pack['engine']['backend']}, gpu={pack['engine']['gpu']} "
          f"({time.monotonic() - t0:.1f}s)", flush=True)
    _, data = refpack.load_refpack(pack_dir)
    try:
        vocab = detok.load_vocab(ref_path)
    except detok.DetokError:
        vocab = None
    labels = list(pack['workload'].get('promptLabels') or [])
    tinfo = template.load_chat_template(ref_path)
    try:
        gen_entries, ref_gen = refpack.load_gen_output(pack_dir, k=args.k)
    except refpack.RefpackError as exc:
        raise CliError(f'reference pack gen output: {exc}') from None
    ref_tokens = [[int(p['token']) for p in ref_gen['positions'] if p['prompt'] == pi]
                  for pi in range(len(gen_entries))]
    fidelity_prompts = []
    for pi, entry in enumerate(gen_entries):
        rp = ref_gen['prompts'][pi]
        rtext = ref_gen['texts'].get(pi)
        if not isinstance(rtext, str):
            raise CliError(f'reference pack gen output: gen_text line missing for prompt {pi}')
        rendered = rp.get('text')
        prompt_text = rendered if (args.chat and isinstance(rendered, str) and rendered) \
            else str(entry.get('prompt', ''))
        fidelity_prompts.append({
            'index': pi, 'id': str(rp['id']), 'prompt': prompt_text,
            'reference': {'text': rtext, 'tokens': ref_tokens[pi]}, 'quants': {}})

    quant_results, kld_by_quant = {}, {}
    judge_k = args.gen_k or 8
    for name in quant_names:
        t0 = time.monotonic()
        work = out_dir / 'work' / f'score-{name}'
        res = scorer.score(pack_dir, quants[name], workdir=work,
                           margin_threshold=thresholds['marginThreshold'], emitter=emitter,
                           label=name, vocab=vocab, **common)
        tool_cmds.append({'label': f'force {name}', 'env': env,
                          'argv': _qc_argv(binary, 'force', quants[name],
                                           work / scorer.FORCE_PROMPTS_FILE,
                                           work / scorer.FORCE_RAW_FILE, k=args.k)})
        m = _enrich_metrics(res['metrics'], data, vocab, labels)
        kld_by_quant[name] = m['kld']['mean']
        try:
            qt_sha = template.load_chat_template(quants[name])['templateSha256']
        except template.TemplateError:
            qt_sha = None
        quant_results[name] = {'quant': res['quant'], 'engine': res['engine'], 'metrics': m,
                               'chatTemplate': {'sha256': qt_sha,
                                                'referenceSha256': tinfo['templateSha256'],
                                                'matches': qt_sha == tinfo['templateSha256']}}
        print(f"[{name}] KLD={m['kld']['mean']:.6f} "
              f"top1={m['top1Agreement']['agree']}/{m['top1Agreement']['total']} "
              f"flips={m['flips']['total']} (near {m['flips']['nearTie']}, "
              f"confident {m['flips']['confident']}) ({time.monotonic() - t0:.1f}s)", flush=True)
        # the quant's own greedy answer to the same fidelity prompts (no stop_eog,
        # so the lengths compare with the reference generation)
        work_g = out_dir / 'work' / f'gen-fidelity-{name}'
        work_g.mkdir(parents=True, exist_ok=True)
        gen_out = work_g / refpack.GEN_RAW_FILE
        where = {'stage': 'generation', 'backend': backend, 'quant': name}
        progress = cancel = None
        if emitter is not None:
            emitter.emit('stage', status='start', done=0, total=len(gen_entries), **where)
            progress = events.PromptProgress(emitter, total=len(gen_entries), **where)
            cancel = emitter.cancel
        t0 = time.monotonic()
        gen_mem = perf.MemorySampler(mem_kind)
        try:
            with gen_mem:
                q_gen = engine.run(binary, 'gen', quants[name], pack_dir / refpack.GEN_PROMPTS_FILE,
                                   gen_out, k=args.gen_k, steps=args.steps, chat=args.chat,
                                   threads=threads, ngl=ngl, on_record=progress, cancel=cancel)
        except engine.EngineError as exc:
            raise CliError(f'{name}: fidelity generation: {exc}') from None
        gen_wall = time.monotonic() - t0
        tool_cmds.append({'label': f'gen fidelity {name}', 'env': env,
                          'argv': _qc_argv(binary, 'gen', quants[name],
                                           pack_dir / refpack.GEN_PROMPTS_FILE, gen_out,
                                           k=args.gen_k, steps=args.steps, chat=args.chat)})
        q_perf = perf.performance_block(tokens=len(q_gen['positions']), wall_seconds=gen_wall,
                                        timing=q_gen.get('timing'), peak_bytes=gen_mem.peak,
                                        memory_kind=gen_mem.measured_kind,
                                        size_bytes=quant_results[name]['quant']['bytes'])
        quant_results[name]['performance'] = q_perf
        if emitter is not None:
            emitter.emit('performance', backend=backend, quant=name, role='quant',
                         tokensPerSecond=q_perf['tokensPerSecond'],
                         peakMemoryBytes=q_perf['peakMemoryBytes'],
                         memoryKind=q_perf['memoryKind'], sizeBytes=q_perf['sizeBytes'])
        if len(q_gen['prompts']) != len(gen_entries):
            raise CliError(f"{name}: {len(q_gen['prompts'])} fidelity prompts generated, "
                           f'{len(gen_entries)} requested')
        fid_items = []
        for pi, entry in enumerate(fidelity_prompts):
            qtoks = [int(p['token']) for p in q_gen['positions'] if p['prompt'] == pi]
            qlps = [float(p['topkLogprobs'][0]) for p in q_gen['positions'] if p['prompt'] == pi]
            if len(qlps) != len(qtoks):
                raise CliError(f'{name}: prompt {pi}: {len(qlps)} log-probabilities for '
                               f'{len(qtoks)} generated tokens')
            if q_gen['prompts'][pi]['promptIds'] != ref_gen['prompts'][pi]['promptIds']:
                raise CliError(f'{name}: prompt {pi}: quant tokenized the prompt differently '
                               f'from the reference')
            qtext = q_gen['texts'].get(pi)
            if not isinstance(qtext, str):
                raise CliError(f'{name}: prompt {pi}: gen_text line missing (stale binary?)')
            div = outcomes.first_divergence(ref_tokens[pi], qtoks)
            entry['quants'][name] = {'text': qtext, 'tokens': qtoks,
                                     'firstDivergence': div['position']}
            fid_items.append({'prompt': pi, 'id': entry['id'],
                              'promptIds': ref_gen['prompts'][pi]['promptIds'],
                              'tokens': qtoks, 'quantLogprobs': qlps})
            if emitter is not None:
                ptext, rtext = entry['prompt'], entry['reference']['text']
                truncated = max(len(ptext), len(rtext), len(qtext)) > events.OUTPUT_CLIP
                emitter.emit('generation', backend=backend, quant=name, prompt=pi,
                             label=entry['id'],
                             promptText=events.clip(ptext, events.OUTPUT_CLIP),
                             refText=events.clip(rtext, events.OUTPUT_CLIP),
                             quantText=events.clip(qtext, events.OUTPUT_CLIP),
                             firstDivergence=div['position'], truncated=truncated)
        if emitter is not None:
            emitter.emit('stage', status='done', done=progress.done, total=progress.total,
                         elapsed=round(time.monotonic() - t0, 3), **where)
        print(f'[{name}] fidelity generation: {len(gen_entries)} prompts '
              f'({time.monotonic() - t0:.1f}s)', flush=True)
        # judge the quant's own answers with the reference model (force mode)
        work_j = out_dir / 'work' / f'judge-fidelity-{name}'
        try:
            judgements = judge.judge(
                ref_path, fid_items, work_j, binary=binary, k=judge_k, threads=threads,
                ngl=ngl, emitter=emitter, backend=backend, quant=name, kind='prompt', vocab=vocab,
                unusual_ratio=thresholds['judgeUnusualRatio'],
                implausible_ratio=thresholds['judgeImplausibleRatio'])
        except judge.JudgeError as exc:
            raise CliError(f'{name}: fidelity judgement: {exc}') from None
        tool_cmds.append({'label': f'judge fidelity {name}', 'env': env,
                          'argv': _qc_argv(binary, 'force', ref_path,
                                           work_j / judge.JUDGE_PROMPTS_FILE,
                                           work_j / judge.JUDGE_RAW_FILE, k=judge_k)})
        for item, judgement in zip(fid_items, judgements):
            fidelity_prompts[item['prompt']]['quants'][name]['judgement'] = judgement
        quant_results[name]['judgement'] = judge.aggregate(judgements)
        agg = quant_results[name]['judgement']
        print(f"[{name}] fidelity judgement: {agg['tokens']} tokens, "
              f"{agg['implausible']} implausible, {agg['unusual']} unusual, "
              f"acceptance {agg['acceptance']:.3f} ({time.monotonic() - t0:.1f}s)", flush=True)
    ranking = metrics.check_ranking(kld_by_quant, quant_names)
    meta = manifest or {}
    if ctx['runtimes']:
        meta = {**meta, 'llamaCommit': None, 'model': meta.get('model') or Path(ref_path).name}
    fidelity = {
        'format': 'quantcheck-fidelity/1',
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': meta.get('model'), 'repo': meta.get('repo'), 'revision': meta.get('revision'),
        'llamaCommit': meta.get('llamaCommit') or pack['engine']['llamaCommit'],
        'promptsFile': str(args.prompts).replace('\\', '/'),
        'k': args.k, 'steps': args.steps,
        'marginThreshold': thresholds['marginThreshold'],
        'kldMethod': metrics.KLD_METHOD,
        'expectedOrder': quant_names,
        'overallMeanKld': kld_by_quant,
        'overallRanking': ranking,
        'variants': [{
            'chat': bool(args.chat),
            'referencePack': {
                'dir': pack_dir.as_posix(), 'format': pack['format'], 'tool': pack['tool'],
                'model': pack['model'], 'workload': pack['workload'], 'engine': pack['engine'],
                'data': pack['data'], 'nVocab': pack['nVocab'],
                'chatTemplate': pack['chatTemplate'],
                'cached': bool(cache_info.get('cached')),
                'performance': ref_perf,
            },
            'quants': quant_results,
            'kldRanking': ranking,
        }],
    }
    _write_json(out_dir / 'fidelity.json', fidelity)

    weights = {reference: {'path': pack['model']['path'], 'sha256': pack['model']['sha256'],
                        'bytes': pack['model']['bytes']}}
    for name in quant_names:
        q = quant_results[name]['quant']
        weights[name] = {'path': q['path'], 'sha256': q['sha256'], 'bytes': q['bytes']}
    presets_out = []
    gen_cases = {}
    case_items = {}
    for wl in loaded:
        tag = Path(wl['path']).stem
        prepared = outcomes.prepare_cases(tinfo, wl['cases'])
        psha = outcomes.prompts_sha256(prepared)
        kinds = sorted({p['kind'] for p in prepared})
        print(f"\n== {wl['path']}: {wl['caseCount']} cases, sha256={wl['sha256'][:16]}, "
              f'promptsSha256={psha[:16]}', flush=True)
        t0 = time.monotonic()
        ref_gen = outcomes.generate(ref_path, prepared, out_dir / 'work' / f'gen-{tag}-{reference}',
                                    binary=binary, k=args.gen_k, threads=threads, ngl=ngl,
                                    emitter=emitter, label=reference, preset=tag,
                                    cache_dir=cache_dir)
        for kind in kinds:
            work = out_dir / 'work' / f'gen-{tag}-{reference}'
            tool_cmds.append({'label': f'gen {tag} {reference} {kind}', 'env': env,
                              'argv': _qc_argv(binary, 'gen', ref_path,
                                               work / f'prompts.{kind}.json',
                                               work / f'gen.{kind}.jsonl', k=args.gen_k,
                                               no_bos=(kind == 'chat'), stop_eog=True)})
        ref_rows = outcomes.evaluate_cases(prepared, ref_gen)
        ref_pass = sum(1 for r in ref_rows if r['passed'])
        print(f'[{reference}] {ref_pass}/{len(ref_rows)} pass ({time.monotonic() - t0:.1f}s)', flush=True)
        preset = {
            'file': wl['path'], 'sha256': wl['sha256'], 'caseCount': wl['caseCount'],
            'promptsSha256': psha,
            'reference': {'quant': reference, 'sha256': pack['model']['sha256'],
                          'passed': ref_pass, 'failed': len(ref_rows) - ref_pass,
                          'cases': [{'id': r['id'], 'passed': r['passed'], 'reason': r['reason']}
                                    for r in ref_rows]},
            'quants': {},
        }
        for name in quant_names:
            t0 = time.monotonic()
            work = out_dir / 'work' / f'gen-{tag}-{name}'
            q_gen = outcomes.generate(quants[name], prepared, work, binary=binary, k=args.gen_k,
                                      threads=threads, ngl=ngl, emitter=emitter, label=name,
                                      preset=tag)
            for kind in kinds:
                tool_cmds.append({'label': f'gen {tag} {name} {kind}', 'env': env,
                                  'argv': _qc_argv(binary, 'gen', quants[name],
                                                   work / f'prompts.{kind}.json',
                                                   work / f'gen.{kind}.jsonl', k=args.gen_k,
                                                   no_bos=(kind == 'chat'), stop_eog=True)})
            try:
                cmp = outcomes.compare(prepared, ref_gen, q_gen, emitter=emitter, backend=backend,
                                       label=name, preset=tag)
            except outcomes.OutcomesError as exc:
                raise CliError(f'{name}: {exc}') from None
            summary = cmp['summary']
            rows, regressions, improvements = [], [], []
            for r in cmp['cases']:
                div = r['firstDivergence']
                entry = gen_cases.setdefault((tag, r['id']), {
                    'preset': tag, 'id': r['id'],
                    'reference': {'text': r['refText'], 'tokens': r['refTokens']}, 'quants': {}})
                entry['quants'][name] = {'text': r['quantText'], 'tokens': r['quantTokens'],
                                         'firstDivergence': div['position']}
                case_items.setdefault(name, []).append({
                    'preset': tag, 'id': r['id'], 'promptIds': r.get('promptIds'),
                    'tokens': r['quantTokens'], 'quantLogprobs': r.get('quantLogprobs')})
                rows.append({'id': r['id'], 'class': r['class'],
                             'firstDivergence': div['position'], 'kind': div['kind'],
                             'refMargin': r.get('refMargin')})
                item = {'id': r['id'], 'firstDivergence': div, 'refMargin': r.get('refMargin'),
                        'refText': _clip(r['refText']), 'quantText': _clip(r['quantText']),
                        'refReason': r['refReason'], 'quantReason': r['quantReason']}
                if r['class'] == 'regression':
                    regressions.append(item)
                elif r['class'] == 'improvement':
                    improvements.append(item)
            hdr_prov = engine.provenance(_header_of(work), threads, ngl,
                                         llama_repo=args.llama_repo, build_dir=args.build_dir,
                                         gpu=gpu)
            preset['quants'][name] = {
                'quant': name, 'sha256': weights[name]['sha256'], 'engine': hdr_prov,
                'summary': summary, 'regressions': regressions, 'improvements': improvements,
                'cases': rows,
            }
            oc = summary['outcomes']
            print(f"[{name}] pass {summary['quantPassed']}/{summary['cases']} "
                  f"unchanged_pass={oc['unchanged_pass']} regression={oc['regression']} "
                  f"improvement={oc['improvement']} "
                  f"identical={summary['divergence']['identical']}/{summary['cases']} "
                  f"({time.monotonic() - t0:.1f}s)", flush=True)
        presets_out.append(preset)

    # judge every quant's workload answers with the reference model (one force run per quant)
    for name in quant_names:
        items = case_items.get(name) or []
        if not items:
            continue
        t0 = time.monotonic()
        work_j = out_dir / 'work' / f'judge-cases-{name}'
        try:
            judgements = judge.judge(
                ref_path, items, work_j, binary=binary, k=judge_k, threads=threads,
                ngl=ngl, emitter=emitter, backend=backend, quant=name, kind='case', vocab=vocab,
                unusual_ratio=thresholds['judgeUnusualRatio'],
                implausible_ratio=thresholds['judgeImplausibleRatio'])
        except judge.JudgeError as exc:
            raise CliError(f'{name}: case judgement: {exc}') from None
        tool_cmds.append({'label': f'judge cases {name}', 'env': env,
                          'argv': _qc_argv(binary, 'force', ref_path,
                                           work_j / judge.JUDGE_PROMPTS_FILE,
                                           work_j / judge.JUDGE_RAW_FILE, k=judge_k)})
        by_preset = {}
        for item, judgement in zip(items, judgements):
            gen_cases[(item['preset'], item['id'])]['quants'][name]['judgement'] = judgement
            by_preset.setdefault(item['preset'], []).append(judgement)
        for preset_doc in presets_out:
            tag = Path(preset_doc['file']).stem
            if name in preset_doc['quants']:
                preset_doc['quants'][name]['judgement'] = judge.aggregate(by_preset.get(tag) or [])
        agg = judge.aggregate(judgements)
        print(f"[{name}] case judgement: {agg['tokens']} tokens, {agg['implausible']} implausible, "
              f"{agg['unusual']} unusual, acceptance {agg['acceptance']:.3f} "
              f"({time.monotonic() - t0:.1f}s)", flush=True)

    outcomes_doc = {
        'format': 'quantcheck-outcomes/1',
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': meta.get('model'), 'repo': meta.get('repo'), 'revision': meta.get('revision'),
        'llamaCommit': meta.get('llamaCommit') or pack['engine']['llamaCommit'],
        'engine': engine.provenance(_header_of(out_dir / 'work' / f'gen-{Path(loaded[0]["path"]).stem}-{reference}'),
                                    threads, ngl, llama_repo=args.llama_repo,
                                    build_dir=args.build_dir, gpu=gpu),
        'chatTemplate': {'sha256': tinfo['templateSha256'], 'model': tinfo['modelPath'],
                         'bosToken': tinfo['bosToken'], 'eosToken': tinfo['eosToken'],
                         'enableThinkingDefault': template.DEFAULT_ENABLE_THINKING},
        'generation': {'tool': 'hf_logits gen' if ctx['runtimes'] else 'qc_logits gen', 'k': args.gen_k, 'stopEog': True, 'greedy': True,
                       'answerText': 'text after the last </think>'},
        'weights': weights,
        'expectedOrder': quant_names,
        'presets': presets_out,
    }
    _write_json(out_dir / 'outcomes.json', outcomes_doc)
    outputs_doc = {
        'format': outputs.OUTPUTS_FORMAT,
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': meta.get('model'), 'reference': reference,
        'prompts': fidelity_prompts, 'cases': list(gen_cases.values()),
    }
    _write_json(out_dir / outputs.OUTPUTS_FILE, outputs_doc)

    run_cmd = ctx['runCmd']
    run_doc = {
        'format': 'quantcheck-run/1',
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'command': run_cmd,
        'argv': list(ctx['argv']),
        'env': env,
        'backend': backend, 'threads': threads, 'ngl': ngl,
        'fidelity': 'fidelity.json', 'outcomes': 'outcomes.json', 'refpack': 'refpack',
        'outputs': outputs.OUTPUTS_FILE,
        'workloads': [w['path'] for w in loaded], 'quants': quant_names,
        'noiseFloor': noise_floor_path,
        'toolCommands': tool_cmds,
    }
    if len(ctx['backends']) > 1:
        run_doc['backends'] = list(ctx['backends'])
    _write_json(out_dir / 'run.json', run_doc)
    print(f'\nwrote {out_dir / "fidelity.json"} and {out_dir / "outcomes.json"}')
    result = {'backend': backend, 'dir': out_dir, 'code': EXIT_OK, 'report': None,
              'fidelity': fidelity, 'outcomes': outcomes_doc, 'pack': pack}

    if qconfig.has_thresholds(thresholds):
        report_cmd = report_command(
            out_dir, out_dir / 'report.json', out_dir / 'report.html', out_dir / 'receipt.json',
            thresholds, noise_floor_path=noise_floor_path, binary=binary,
            checkpoint=bool(ctx['runtimes']))
        commands = [{'label': 'run', 'command': run_cmd}]
        commands += [{'label': 'tool: ' + c['label'], 'env': c['env'], 'argv': c['argv']}
                     for c in tool_cmds]
        commands.append({'label': 'report', 'command': report_cmd})
        commands.append({'label': 'verify-receipt',
                         'command': f'python -m quantcheck verify-receipt --receipt '
                                    f'{out_dir.as_posix()}/receipt.json'})
        report_doc = _write_report(fidelity, outcomes_doc, thresholds,
                                   out_json=out_dir / 'report.json',
                                   out_html=out_dir / 'report.html',
                                   out_receipt=out_dir / 'receipt.json',
                                   binary=binary, commands=commands,
                                   noise_floor=noise_floor, noise_floor_path=noise_floor_path)
        result['report'] = report_doc
        result['code'] = EXIT_OK if report_doc['verdict']['passed'] else EXIT_FAILED
    return result


# ---------------------------------------------------------------------- noise

def cmd_noise(args):
    model = Path(args.model)
    if not model.is_file() and not model.is_dir():
        raise CliError(f'model not found: {model}')
    if not Path(args.prompts).is_file():
        raise CliError(f'prompts file not found: {args.prompts}')
    if not 2 <= args.k <= 1000000:
        raise CliError(f'--k must be in 2..1000000 (KLD needs at least 2 tokens), got {args.k}')
    if not 1 <= args.steps <= engine.MAX_STEPS:
        raise CliError(f'--steps must be in 1..{engine.MAX_STEPS}, got {args.steps}')
    threads_list = []
    for item in str(args.threads_list).split(','):
        item = item.strip()
        if item:
            threads_list.append(_threads(item))
    if not threads_list:
        raise CliError('--threads-list is empty')
    base_threads = _threads(args.base_threads)
    doc = noise.measure(model, args.prompts, args.out, binary=_bin_argv(args), k=args.k,
                        steps=args.steps, chat=args.chat, threads_list=threads_list,
                        include_cuda=not args.no_cuda, base_backend=args.base_backend,
                        base_threads=base_threads, llama_repo=args.llama_repo,
                        build_dir=args.build_dir, gpu=engine.gpu_info())
    f = doc['floor']
    print(f"noise floor: mean KLD <= {f['kldMeanMax']:.6g}, flip margin <= {f['flipMaxMargin']:.4g} nats, "
          f"confident flip rate <= {f['confidentFlipRateMax']:.5g}; "
          f"ref-vs-ref identical={doc['selfCheck']['identical']}; "
          f"{len(doc['configs'])} configurations, base {doc['base']['backend']}/t{doc['base']['threads']}")
    print(f'wrote {args.out}')
    return EXIT_OK


# --------------------------------------------------------------------- report

def _produce_report(fidelity, outcomes_doc, thresholds, **kw):
    report_doc = _write_report(fidelity, outcomes_doc, thresholds, **kw)
    return EXIT_OK if report_doc['verdict']['passed'] else EXIT_FAILED


def _write_report(fidelity, outcomes_doc, thresholds, *, out_json, out_html, out_receipt,
                  binary, commands, root='.', noise_floor=None, noise_floor_path=None):
    """Write receipt, report JSON and HTML, print the verdict -> report dict."""
    ref_dir = ((fidelity.get('variants') or [{}])[0].get('referencePack') or {}).get('dir')
    if ref_dir:
        try:
            refpack.load_refpack(ref_dir)
        except refpack.RefpackError as exc:
            raise CliError(f'reference pack: {exc}') from None
    noise_ref = None
    if noise_floor is not None and noise_floor_path:
        noise_ref = {'file': str(noise_floor_path).replace('\\', '/'),
                     'sha256': refpack.sha256_file(noise_floor_path)}
    try:
        receipt_doc = receipt.build_receipt(fidelity, outcomes_doc, binary=binary,
                                            commands=commands, root=root,
                                            noise_floor=noise_floor,
                                            noise_floor_path=noise_floor_path)
    except receipt.ReceiptError as exc:
        raise CliError(str(exc)) from None
    receipt_text = json.dumps(receipt_doc, indent=1) + '\n'
    out_receipt = Path(out_receipt)
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(receipt_text, encoding='utf-8')
    receipt_sha = hashlib.sha256(receipt_text.encode('utf-8')).hexdigest()
    try:
        report_doc = report.build_report(fidelity, outcomes_doc, thresholds,
                                         receipt_ref={'file': out_receipt.as_posix(),
                                                      'sha256': receipt_sha},
                                         noise_floor=noise_floor, noise_ref=noise_ref)
    except report.ReportError as exc:
        raise CliError(str(exc)) from None
    html_text = report.report_with_html(report_doc, receipt_doc)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report_doc, indent=1) + '\n', encoding='utf-8')
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(html_text, encoding='utf-8')
    v = report_doc['verdict']
    if v['passed']:
        print(f"report: PASS, smallest quant meeting all thresholds: {v['smallestQuant']} "
              f"(passing: {', '.join(v['passingQuants'])})")
    else:
        print(f"report: FAIL, no quant meets all thresholds ({len(v['failures'])} failures)")
        for f in v['failures']:
            print('  ' + report.failure_text(f))
    print(f'wrote {out_json}, {out_html}, {out_receipt}')
    return report_doc


def _load_json(path, what):
    p = Path(path)
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except OSError as exc:
        raise CliError(f'cannot read {what} {p}: {exc}') from None
    except json.JSONDecodeError as exc:
        raise CliError(f'{what} {p}: invalid JSON ({exc})') from None


def run_commands(run_dir):
    """Receipt commands recorded in <run>/run.json: the run plus every qc_logits call."""
    commands = []
    meta_path = Path(run_dir) / 'run.json'
    if meta_path.exists():
        meta = _load_json(meta_path, 'run metadata')
        if meta.get('command'):
            commands.append({'label': 'run', 'command': meta['command']})
        for c in meta.get('toolCommands') or []:
            commands.append({'label': 'tool: ' + str(c.get('label')), 'env': c.get('env'),
                             'argv': c.get('argv')})
    return commands


def cmd_report(args, argv):
    run_dir = Path(args.run) if args.run else None
    if args.fidelity:
        fid_path = Path(args.fidelity)
    elif run_dir:
        fid_path = run_dir / 'fidelity.json'
    else:
        raise CliError('report needs --run DIR or --fidelity PATH')
    if args.outcomes:
        out_path = Path(args.outcomes)
    elif run_dir:
        out_path = run_dir / 'outcomes.json'
    else:
        raise CliError('report needs --run DIR or --outcomes PATH')
    thresholds = _resolve_thresholds(args)
    if not qconfig.has_thresholds(thresholds):
        raise CliError('no thresholds configured: give --config quantcheck.toml or '
                       '--max-kld / --max-confident-flip-rate / --max-outcome-regressions')
    noise_floor = _load_noise_floor(args.noise_floor) if args.noise_floor else None
    fidelity = _load_json(fid_path, 'fidelity result')
    outcomes_doc = _load_json(out_path, 'outcomes result')
    out_json = Path(args.out) if args.out else (run_dir / 'report.json' if run_dir else Path('report.json'))
    out_html = Path(args.html) if args.html else out_json.with_suffix('.html')
    out_receipt = Path(args.receipt) if args.receipt else out_json.parent / 'receipt.json'
    commands = run_commands(run_dir) if run_dir is not None else []
    commands.append({'label': 'report', 'command': 'python -m quantcheck '
                     + ' '.join(shlex.quote(a) for a in argv)})
    commands.append({'label': 'verify-receipt',
                     'command': f'python -m quantcheck verify-receipt --receipt '
                                f'{out_receipt.as_posix()}'})
    flags = (outcomes_doc.get('engine') or {}).get('buildFlags') or {}
    binary = checkpoints.command() if flags.get('runtime') and not args.bin else _bin_argv(args)
    return _produce_report(fidelity, outcomes_doc, thresholds, out_json=out_json,
                           out_html=out_html, out_receipt=out_receipt, binary=binary,
                           commands=commands, root=args.root, noise_floor=noise_floor,
                           noise_floor_path=args.noise_floor)


# -------------------------------------------------------------- verify-receipt

def cmd_verify_receipt(args):
    try:
        res = receipt.verify_receipt(args.receipt, root=args.root)
    except receipt.ReceiptError as exc:
        raise CliError(str(exc)) from None
    if res['ok']:
        print(f"receipt ok: {res['checked']} hashes verified ({args.receipt})")
        return EXIT_OK
    print(f"receipt FAILED: {len(res['failures'])} of {res['checked']} checks failed")
    for f in res['failures']:
        detail = f" expected {f.get('expected')} got {f.get('actual')}" if f.get('expected') else ''
        print(f"  {f['what']}: {f['reason']} ({f['path']}){detail}")
    return EXIT_FAILED


# ---------------------------------------------------------------------- share

def cmd_share(args):
    from . import share
    try:
        out = share.build_page(args.run, args.out)
    except share.ShareError as exc:
        raise CliError(str(exc)) from None
    print(f'wrote {out}')
    return EXIT_OK


# ---------------------------------------------------------------- json output

JSON_COMMANDS = ('run', 'report', 'share', 'summary')


def _json_flag(p):
    p.add_argument('--json', action='store_true',
                   help='print one JSON object to stdout; progress goes to stderr')


def _json_command(args, argv):
    """Run a JSON-capable command with stdout redirected to stderr -> (code, payload)."""
    from . import summary
    if args.cmd == 'run':
        code = cmd_run(args, argv)
        payload = summary.summarize(args.out)
        payload['exitCode'] = code
        return code, payload
    if args.cmd == 'report':
        code = cmd_report(args, argv)
        payload = summary.summarize(args.run) if args.run else {'ok': True}
        payload['exitCode'] = code
        return code, payload
    if args.cmd == 'share':
        from . import share
        try:
            out = share.build_page(args.run, args.out)
        except share.ShareError as exc:
            raise CliError(str(exc)) from None
        return EXIT_OK, {'ok': True, 'path': Path(out).as_posix()}
    return EXIT_OK, summary.summarize(args.run, args.budget_gb)


def cmd_summary(args):
    from . import summary
    print(summary.text(summary.summarize(args.run, args.budget_gb)))
    return EXIT_OK


# -------------------------------------------------------------------- parser

def build_parser():
    ap = argparse.ArgumentParser(prog='python -m quantcheck',
                                 description='Quant check: does this quant still behave like the original?')
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, *, with_bin=True):
        p.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu',
                       help='cpu = QC_NGL=0, cuda = QC_NGL=99 (default cpu)')
        p.add_argument('--threads', type=int, default=8, help='worker threads (default 8)')
        if with_bin:
            p.add_argument('--bin', action='append', default=None, metavar='TOKEN',
                           help='qc_logits command token (repeat for interpreter + script); '
                                f'default {engine.DEFAULT_BIN}')
        p.add_argument('--llama-repo', default=paths.llama_repo())
        p.add_argument('--build-dir', default=paths.build_dir())

    def cache_args(p):
        p.add_argument('--cache-dir', default=None, metavar='DIR',
                       help='persistent reference cache directory '
                            f'(default {model_files.default_cache_dir()})')
        p.add_argument('--no-cache', action='store_true',
                       help='do not read or write the reference cache')

    p = sub.add_parser('refpack', help='build a reference pack (BF16 greedy decode)')
    p.add_argument('--model', required=True, help='reference GGUF (BF16)')
    p.add_argument('--prompts', default=DEFAULT_PROMPTS)
    p.add_argument('--prompt', action='append', default=[], metavar='TEXT',
                   help='prompt text (repeatable); written to <out>/typed-prompts.json instead of --prompts')
    p.add_argument('--out', required=True, help='reference pack directory')
    p.add_argument('--k', type=int, default=engine.DEFAULT_K)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--chat', action='store_true', help='apply the GGUF chat template')
    cache_args(p)
    common(p)

    def run_args(p):
        p.add_argument('--reference', default=None, help='reference GGUF file or local safetensors checkpoint folder')
        p.add_argument('--models', default=None, help='models manifest JSON (docs/results/quant-check/models.json)')
        p.add_argument('--quants', default=None, help='comma list of quant names from --models')
        p.add_argument('--quant', action='append', default=[], metavar='NAME=PATH',
                       help='quant model (repeatable)')
        p.add_argument('--prompts', default=DEFAULT_PROMPTS)
        p.add_argument('--prompt', action='append', default=[], metavar='TEXT',
                       help='prompt text (repeatable); written to <out>/typed-prompts.json instead of --prompts')
        p.add_argument('--workloads', nargs='+', default=DEFAULT_WORKLOADS,
                       help='workload JSONL paths, or preset:<name> for bundled sets (see dataset list)')
        p.add_argument('--out', default='runs/quant-check/run', help='output directory')
        p.add_argument('--k', type=int, default=engine.DEFAULT_K)
        p.add_argument('--steps', type=int, default=64)
        p.add_argument('--gen-k', type=int, default=8, help='top-k kept during free generation')
        p.add_argument('--chat', action='store_true', help='apply the GGUF chat template for the refpack')
        p.add_argument('--noise-floor', default=None, metavar='PATH',
                       help='measured noise floor (quantcheck noise output) for the report step')
        p.add_argument('--backends', default=None, metavar='LIST',
                       help='comma list of backends run one after the other (e.g. cuda,cpu): the first '
                            'writes the results to --out, the others to --out/backends/<name>, '
                            'devices.json compares them (instead of --backend)')
        p.add_argument('--no-events', action='store_true', help='do not write events.jsonl')
        _add_threshold_flags(p)
        cache_args(p)
        common(p)

    p = sub.add_parser('run', help='reference pack + teacher-forced scoring + outcomes')
    run_args(p)
    _json_flag(p)

    p = sub.add_parser('tui', allow_abbrev=False,
                       help='interactive setup, live dashboard (run arguments), or --replay a recording')
    run_args(p)
    p.add_argument('--replay', default=None, metavar='PATH',
                   help='replay a recorded run (run directory or events.jsonl) instead of running; no GPU')
    p.add_argument('--speed', type=float, default=None, metavar='N',
                   help='replay speed: 1 = recorded timing (default for --replay), 10 = ten times faster, '
                        '0 = no pauses; also the speed of r (default 10 after a live run)')
    p.add_argument('--exit-on-done', action='store_true',
                   help='quit by itself when the run or replay ends (scripted demos)')
    p.add_argument('--export-dir', default=None, metavar='DIR',
                   help='where e writes report.json, report.html and receipt.json (default <run>/export)')
    p.add_argument('--headless', action='store_true',
                   help='no screen and no TTY needed (smoke tests, CI); needs --exit-on-done, prints the '
                        'verdict line; a replay then runs without pauses unless --speed is given')


    p = sub.add_parser('noise', help='measure the reference-vs-reference noise floor')
    p.add_argument('--model', required=True, help='reference GGUF (BF16)')
    p.add_argument('--prompts', default=DEFAULT_PROMPTS)
    p.add_argument('--out', required=True, help='noise floor JSON path')
    p.add_argument('--k', type=int, default=engine.DEFAULT_K)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--chat', action='store_true', help='apply the GGUF chat template')
    p.add_argument('--threads-list', default='4,8,16,24', help='CPU thread counts to measure')
    p.add_argument('--base-backend', choices=('cpu', 'cuda'), default='cuda',
                   help='backend of the reference pack (default cuda)')
    p.add_argument('--base-threads', type=int, default=8, help='threads of the reference pack (default 8)')
    p.add_argument('--no-cuda', action='store_true', help='skip the CUDA configuration')
    common(p)

    p = sub.add_parser('report', help='JSON + HTML report, receipt, threshold verdict')
    _json_flag(p)
    p.add_argument('--run', default=None, help='run directory (fidelity.json, outcomes.json)')
    p.add_argument('--fidelity', default=None)
    p.add_argument('--outcomes', default=None)
    p.add_argument('--out', default=None, help='report JSON path')
    p.add_argument('--html', default=None, help='report HTML path')
    p.add_argument('--receipt', default=None, help='receipt JSON path')
    p.add_argument('--root', default='.', help='base directory for receipt paths (default .)')
    p.add_argument('--noise-floor', default=None, metavar='PATH',
                   help='measured noise floor (quantcheck noise output)')
    _add_threshold_flags(p)
    common(p)

    p = sub.add_parser('share', help='one self-contained results page (judged answers, tradeoffs)')
    p.add_argument('--run', required=True, help='run directory (fidelity.json, outcomes.json, outputs.json)')
    p.add_argument('--out', default=None, help='output HTML path (default <run>/results.html)')
    _json_flag(p)

    p = sub.add_parser('summary', help='verdict, per-quant metrics and a recommendation for a finished run')
    p.add_argument('--run', required=True, help='run directory')
    p.add_argument('--budget-gb', type=float, default=None, metavar='GB',
                   help='memory budget for the recommendation (peak memory, else file size)')
    _json_flag(p)

    p = sub.add_parser('verify-receipt', help='re-check every hash in a receipt')
    p.add_argument('--receipt', required=True)
    p.add_argument('--root', default='.')
    cmd_datasets.add_parsers(sub)
    from . import cmd_hub; cmd_hub.add_parsers(sub)
    from . import cmd_setup; cmd_setup.add_parsers(sub)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return EXIT_OK if code in (None, 0) else EXIT_USAGE
    as_json = bool(getattr(args, 'json', False)) and args.cmd in JSON_COMMANDS
    try:
        if as_json:
            with contextlib.redirect_stdout(sys.stderr):
                code, payload = _json_command(args, argv)
            print(json.dumps(payload, ensure_ascii=False))
            return code
        if args.cmd == 'summary':
            return cmd_summary(args)
        if args.cmd == 'refpack':
            return cmd_refpack(args)
        if args.cmd == 'run':
            return cmd_run(args, argv)
        if args.cmd == 'noise':
            return cmd_noise(args)
        if args.cmd == 'report':
            return cmd_report(args, argv)
        if args.cmd == 'verify-receipt':
            return cmd_verify_receipt(args)
        if args.cmd == 'share':
            return cmd_share(args)
        if args.cmd == 'tui':
            from .tui import cmd_tui   # Textual is imported only inside the tui command
            return cmd_tui(args, argv)
        code = cmd_datasets.dispatch(args, argv)
        if code is not None:
            return code
        from . import cmd_hub; code = cmd_hub.dispatch(args, argv)
        if code is not None:
            return code
        from . import cmd_setup; code = cmd_setup.dispatch(args, argv)
        if code is not None:
            return code
        raise CliError(f'unknown command {args.cmd!r}')
    except (CliError, model_files.ModelFilesError, refpack.RefpackError, scorer.ScorerError,
            outcomes.OutcomesError, workloads.WorkloadError, template.TemplateError,
            engine.EngineError, detok.DetokError, qconfig.ConfigError, receipt.ReceiptError,
            noise.NoiseError, report.ReportError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        if as_json:
            print(json.dumps({'ok': False, 'error': str(exc)}, ensure_ascii=False))
        return EXIT_USAGE

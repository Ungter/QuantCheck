"""quantcheck command line: refpack, run, report, verify-receipt.

    python -m quantcheck refpack --model BF16.gguf --prompts prompts.json --out DIR
    python -m quantcheck run --models models.json --workloads a.jsonl ... --out DIR
    python -m quantcheck report --run DIR --config quantcheck.toml
    python -m quantcheck verify-receipt --receipt receipt.json

Exit codes: 0 pass, 1 thresholds failed (report), 2 usage or validation error.
Everything is fail closed: a missing model, a corrupted reference pack, a bad
config or a failing binary exits 2 with a one-line error on stderr.
"""
import argparse
import hashlib
import json
import shlex
import sys
import time
from pathlib import Path

from . import config as qconfig
from . import (detok, engine, export_web, metrics, noise, outcomes, receipt, refpack, report, scorer,
               template, workloads)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
DEFAULT_WORKLOADS = ['workloads/qa-exact.jsonl', 'workloads/json-extract.jsonl',
                     'workloads/tool-calls.jsonl']
TEXT_LIMIT = 400
MAX_KEEP_CONFIDENT = 10
MAX_KEEP_NEAR = 5


class CliError(RuntimeError):
    """Usage or validation error (exit code 2)."""


def _clip(text, limit=TEXT_LIMIT):
    text = '' if text is None else str(text)
    return text if len(text) <= limit else text[:limit] + '...'


def _bin_argv(args):
    tokens = list(getattr(args, 'bin', None) or [])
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
            margin_threshold=args.margin_threshold)
    except qconfig.ConfigError as exc:
        raise CliError(str(exc)) from None
    if args.config and not qconfig.has_thresholds(cfg):
        raise CliError(f'{args.config}: no max_* threshold set')
    return cfg


# ------------------------------------------------------------------- refpack

def _load_noise_floor(path):
    doc = _load_json(path, 'noise floor')
    try:
        noise.check_noise_floor(doc)
    except noise.NoiseError as exc:
        raise CliError(str(exc)) from None
    return doc


def cmd_refpack(args):
    model = Path(args.model)
    if not model.is_file():
        raise CliError(f'model not found: {model}')
    if not Path(args.prompts).is_file():
        raise CliError(f'prompts file not found: {args.prompts}')
    threads = _threads(args.threads)
    ngl = _ngl(args.backend)
    manifest = refpack.build_refpack(
        model, args.prompts, args.out, binary=_bin_argv(args), k=args.k, steps=args.steps,
        chat=args.chat, threads=threads, ngl=ngl, llama_repo=args.llama_repo,
        build_dir=args.build_dir, gpu=engine.gpu_info())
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
        if not Path(path).is_file():
            raise CliError(f'{label} model not found: {path}')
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


def cmd_run(args, argv):
    manifest, ref_path, quants = _resolve_models(args)
    if not Path(args.prompts).is_file():
        raise CliError(f'prompts file not found: {args.prompts}')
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
            loaded.append(workloads.load_workload(w))
        except workloads.WorkloadError as exc:
            raise CliError(str(exc)) from None
    threads = _threads(args.threads)
    ngl = _ngl(args.backend)
    binary = _bin_argv(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu = engine.gpu_info()
    common = dict(binary=binary, threads=threads, ngl=ngl, llama_repo=args.llama_repo,
                  build_dir=args.build_dir, gpu=gpu)
    env = {'QC_THREADS': str(threads), 'QC_NGL': str(ngl)}
    tool_cmds = []
    quant_names = list(quants)
    print(f'run: reference={ref_path}, quants={quant_names}, backend={args.backend} '
          f'(QC_NGL={ngl}), threads={threads}', flush=True)

    pack_dir = out_dir / 'refpack'
    t0 = time.monotonic()
    pack = refpack.build_refpack(ref_path, args.prompts, pack_dir, k=args.k, steps=args.steps,
                                 chat=args.chat, **common)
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

    quant_results, kld_by_quant = {}, {}
    for name in quant_names:
        t0 = time.monotonic()
        work = out_dir / 'work' / f'score-{name}'
        res = scorer.score(pack_dir, quants[name], workdir=work,
                           margin_threshold=thresholds['marginThreshold'], **common)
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
    ranking = metrics.check_ranking(kld_by_quant, quant_names)
    meta = manifest or {}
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
            },
            'quants': quant_results,
            'kldRanking': ranking,
        }],
    }
    _write_json(out_dir / 'fidelity.json', fidelity)

    weights = {'BF16': {'path': pack['model']['path'], 'sha256': pack['model']['sha256'],
                        'bytes': pack['model']['bytes']}}
    for name in quant_names:
        q = quant_results[name]['quant']
        weights[name] = {'path': q['path'], 'sha256': q['sha256'], 'bytes': q['bytes']}
    presets_out = []
    for wl in loaded:
        tag = Path(wl['path']).stem
        prepared = outcomes.prepare_cases(tinfo, wl['cases'])
        psha = outcomes.prompts_sha256(prepared)
        kinds = sorted({p['kind'] for p in prepared})
        print(f"\n== {wl['path']}: {wl['caseCount']} cases, sha256={wl['sha256'][:16]}, "
              f'promptsSha256={psha[:16]}', flush=True)
        t0 = time.monotonic()
        ref_gen = outcomes.generate(ref_path, prepared, out_dir / 'work' / f'gen-{tag}-BF16',
                                    binary=binary, k=args.gen_k, threads=threads, ngl=ngl)
        for kind in kinds:
            work = out_dir / 'work' / f'gen-{tag}-BF16'
            tool_cmds.append({'label': f'gen {tag} BF16 {kind}', 'env': env,
                              'argv': _qc_argv(binary, 'gen', ref_path,
                                               work / f'prompts.{kind}.json',
                                               work / f'gen.{kind}.jsonl', k=args.gen_k,
                                               no_bos=(kind == 'chat'), stop_eog=True)})
        ref_rows = outcomes.evaluate_cases(prepared, ref_gen)
        ref_pass = sum(1 for r in ref_rows if r['passed'])
        print(f'[BF16] {ref_pass}/{len(ref_rows)} pass ({time.monotonic() - t0:.1f}s)', flush=True)
        preset = {
            'file': wl['path'], 'sha256': wl['sha256'], 'caseCount': wl['caseCount'],
            'promptsSha256': psha,
            'reference': {'quant': 'BF16', 'sha256': pack['model']['sha256'],
                          'passed': ref_pass, 'failed': len(ref_rows) - ref_pass,
                          'cases': [{'id': r['id'], 'passed': r['passed'], 'reason': r['reason']}
                                    for r in ref_rows]},
            'quants': {},
        }
        for name in quant_names:
            t0 = time.monotonic()
            work = out_dir / 'work' / f'gen-{tag}-{name}'
            q_gen = outcomes.generate(quants[name], prepared, work, binary=binary, k=args.gen_k,
                                      threads=threads, ngl=ngl)
            for kind in kinds:
                tool_cmds.append({'label': f'gen {tag} {name} {kind}', 'env': env,
                                  'argv': _qc_argv(binary, 'gen', quants[name],
                                                   work / f'prompts.{kind}.json',
                                                   work / f'gen.{kind}.jsonl', k=args.gen_k,
                                                   no_bos=(kind == 'chat'), stop_eog=True)})
            try:
                cmp = outcomes.compare(prepared, ref_gen, q_gen)
            except outcomes.OutcomesError as exc:
                raise CliError(f'{name}: {exc}') from None
            summary = cmp['summary']
            rows, regressions, improvements = [], [], []
            for r in cmp['cases']:
                div = r['firstDivergence']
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

    outcomes_doc = {
        'format': 'quantcheck-outcomes/1',
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': meta.get('model'), 'repo': meta.get('repo'), 'revision': meta.get('revision'),
        'llamaCommit': meta.get('llamaCommit') or pack['engine']['llamaCommit'],
        'engine': engine.provenance(_header_of(out_dir / 'work' / f'gen-{Path(loaded[0]["path"]).stem}-BF16'),
                                    threads, ngl, llama_repo=args.llama_repo,
                                    build_dir=args.build_dir, gpu=gpu),
        'chatTemplate': {'sha256': tinfo['templateSha256'], 'model': tinfo['modelPath'],
                         'bosToken': tinfo['bosToken'], 'eosToken': tinfo['eosToken'],
                         'enableThinkingDefault': template.DEFAULT_ENABLE_THINKING},
        'generation': {'tool': 'qc_logits gen', 'k': args.gen_k, 'stopEog': True, 'greedy': True,
                       'answerText': 'text after the last </think>'},
        'weights': weights,
        'expectedOrder': quant_names,
        'presets': presets_out,
    }
    _write_json(out_dir / 'outcomes.json', outcomes_doc)

    run_cmd = 'python -m quantcheck ' + ' '.join(shlex.quote(a) for a in argv)
    run_doc = {
        'format': 'quantcheck-run/1',
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'command': run_cmd,
        'argv': list(argv),
        'env': env,
        'backend': args.backend, 'threads': threads, 'ngl': ngl,
        'fidelity': 'fidelity.json', 'outcomes': 'outcomes.json', 'refpack': 'refpack',
        'workloads': [w['path'] for w in loaded], 'quants': quant_names,
        'noiseFloor': noise_floor_path,
        'toolCommands': tool_cmds,
    }
    _write_json(out_dir / 'run.json', run_doc)
    print(f'\nwrote {out_dir / "fidelity.json"} and {out_dir / "outcomes.json"}')

    if qconfig.has_thresholds(thresholds):
        report_cmd = (f'python -m quantcheck report --run {out_dir.as_posix()} '
                      + (f'--config {args.config} ' if args.config else '')
                      + (f'--noise-floor {noise_floor_path} ' if noise_floor_path else '')
                      + f'--out {out_dir.as_posix()}/report.json '
                        f'--html {out_dir.as_posix()}/report.html '
                        f'--receipt {out_dir.as_posix()}/receipt.json')
        commands = [{'label': 'run', 'command': run_cmd}]
        commands += [{'label': 'tool: ' + c['label'], 'env': c['env'], 'argv': c['argv']}
                     for c in tool_cmds]
        commands.append({'label': 'report', 'command': report_cmd})
        commands.append({'label': 'verify-receipt',
                         'command': f'python -m quantcheck verify-receipt --receipt '
                                    f'{out_dir.as_posix()}/receipt.json'})
        return _produce_report(fidelity, outcomes_doc, thresholds,
                               out_json=out_dir / 'report.json',
                               out_html=out_dir / 'report.html',
                               out_receipt=out_dir / 'receipt.json',
                               binary=binary, commands=commands,
                                noise_floor=noise_floor, noise_floor_path=noise_floor_path)
    return EXIT_OK


# ---------------------------------------------------------------------- noise

def cmd_noise(args):
    model = Path(args.model)
    if not model.is_file():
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

def _produce_report(fidelity, outcomes_doc, thresholds, *, out_json, out_html, out_receipt,
                    binary, commands, root='.', noise_floor=None, noise_floor_path=None):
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
            preset = f' [{f["preset"]}]' if f.get('preset') else ''
            op = '!=' if f['metric'] == 'chat_template_mismatch' else '>'
            print(f"  {f['quant']}: {f['metric']}{preset} = {f['value']} {op} {f['threshold']}")
    print(f'wrote {out_json}, {out_html}, {out_receipt}')
    return EXIT_OK if v['passed'] else EXIT_FAILED


def _load_json(path, what):
    p = Path(path)
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except OSError as exc:
        raise CliError(f'cannot read {what} {p}: {exc}') from None
    except json.JSONDecodeError as exc:
        raise CliError(f'{what} {p}: invalid JSON ({exc})') from None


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
    commands = []
    if run_dir is not None:
        meta_path = run_dir / 'run.json'
        if meta_path.exists():
            meta = _load_json(meta_path, 'run metadata')
            if meta.get('command'):
                commands.append({'label': 'run', 'command': meta['command']})
            for c in meta.get('toolCommands') or []:
                commands.append({'label': 'tool: ' + str(c.get('label')), 'env': c.get('env'),
                                 'argv': c.get('argv')})
    commands.append({'label': 'report', 'command': 'python -m quantcheck '
                     + ' '.join(shlex.quote(a) for a in argv)})
    commands.append({'label': 'verify-receipt',
                     'command': f'python -m quantcheck verify-receipt --receipt '
                                f'{out_receipt.as_posix()}'})
    return _produce_report(fidelity, outcomes_doc, thresholds, out_json=out_json,
                           out_html=out_html, out_receipt=out_receipt, binary=_bin_argv(args),
                           commands=commands, root=args.root, noise_floor=noise_floor,
                           noise_floor_path=args.noise_floor)


# -------------------------------------------------------------- verify-receipt

def cmd_export_web(args):
    run = Path(args.run)
    refpack_dir = Path(args.refpack) if args.refpack else run / 'refpack'
    forces = {}
    for item in args.force or []:
        key, sep, path = item.partition('=')
        quant, colon, backend = key.partition(':')
        if not sep or not colon or not quant or backend not in ('cuda', 'cpu') or not path:
            raise CliError(f'--force expects QUANT:BACKEND=PATH (backend cuda|cpu), got {item!r}')
        forces[(quant, backend)] = path
    for quant, backend in export_web.COLUMNS:
        if (quant, backend) not in forces:
            forces[(quant, backend)] = run / 'work' / f'score-{quant}-{backend}' / scorer.FORCE_RAW_FILE
    for (quant, backend), path in forces.items():
        if not Path(path).is_file():
            raise CliError(f'force run for {quant}:{backend} not found: {path}')
    try:
        doc = export_web.export_web(
            refpack_dir=refpack_dir, models_path=args.models, config_path=args.config,
            run_dir=run, workloads=args.workloads, forces=forces, out_path=args.out,
            case_ids=[tuple(c.split(':', 1)) for c in args.cases] if args.cases else
            export_web.DEFAULT_CASES)
        golden = export_web.build_golden(refpack_dir=refpack_dir, forces=forces,
                                         config_path=args.config, cases=doc['cases'],
                                         out_path=args.golden)
    except export_web.ExportError as exc:
        raise CliError(str(exc)) from None
    size = Path(args.out).stat().st_size
    print(f"webcheck: {size} bytes, {len(doc['prompts'])} prompts x {doc['scoring']['positions']} "
          f"positions, {sum(len(v) for v in doc['devices'].values())} device columns, "
          f"{len(doc['cases'])} live cases -> {args.out}")
    golden_cases = sum(len(golden[k]['cases'])
                       for k in ('flipClass', 'positionKld', 'aggregate', 'checks'))
    print(f'golden: {golden_cases} cases -> {args.golden}')
    return EXIT_OK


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


# -------------------------------------------------------------------- parser

def build_parser():
    ap = argparse.ArgumentParser(prog='python -m quantcheck',
                                 description='Quant check: does this GGUF still behave like the original?')
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, *, with_bin=True):
        p.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu',
                       help='cpu = QC_NGL=0, cuda = QC_NGL=99 (default cpu)')
        p.add_argument('--threads', type=int, default=8, help='worker threads (default 8)')
        if with_bin:
            p.add_argument('--bin', action='append', default=None, metavar='TOKEN',
                           help='qc_logits command token (repeat for interpreter + script); '
                                f'default {engine.DEFAULT_BIN}')
        p.add_argument('--llama-repo', default='third_party/llama.cpp')
        p.add_argument('--build-dir', default='build')

    p = sub.add_parser('refpack', help='build a reference pack (BF16 greedy decode)')
    p.add_argument('--model', required=True, help='reference GGUF (BF16)')
    p.add_argument('--prompts', default='tools/lfm3_prompts.json')
    p.add_argument('--out', required=True, help='reference pack directory')
    p.add_argument('--k', type=int, default=engine.DEFAULT_K)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--chat', action='store_true', help='apply the GGUF chat template')
    common(p)

    p = sub.add_parser('run', help='reference pack + teacher-forced scoring + outcomes')
    p.add_argument('--reference', default=None, help='reference GGUF (BF16)')
    p.add_argument('--models', default=None, help='models manifest JSON (docs/results/quant-check/models.json)')
    p.add_argument('--quants', default=None, help='comma list of quant names from --models')
    p.add_argument('--quant', action='append', default=[], metavar='NAME=PATH',
                   help='quant model (repeatable)')
    p.add_argument('--prompts', default='tools/lfm3_prompts.json')
    p.add_argument('--workloads', nargs='+', default=DEFAULT_WORKLOADS)
    p.add_argument('--out', default='runs/quant-check/run', help='output directory')
    p.add_argument('--k', type=int, default=engine.DEFAULT_K)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--gen-k', type=int, default=8, help='top-k kept during free generation')
    p.add_argument('--chat', action='store_true', help='apply the GGUF chat template for the refpack')
    p.add_argument('--noise-floor', default=None, metavar='PATH',
                   help='measured noise floor (quantcheck noise output) for the report step')
    _add_threshold_flags(p)
    common(p)

    p = sub.add_parser('noise', help='measure the reference-vs-reference noise floor')
    p.add_argument('--model', required=True, help='reference GGUF (BF16)')
    p.add_argument('--prompts', default='tools/lfm3_prompts.json')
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

    p = sub.add_parser('export-web', help='browser demo data: reference pack, device columns, live cases, golden')
    p.add_argument('--run', default='runs/quant-check/lfm3-cuda', help='run directory (refpack, outcomes.json, work)')
    p.add_argument('--refpack', default=None, help='reference pack dir (default <run>/refpack)')
    p.add_argument('--models', default='docs/results/quant-check/models.json')
    p.add_argument('--config', default='quantcheck.toml', help='thresholds (quantcheck.toml)')
    p.add_argument('--workloads', nargs='+', default=['workloads/json-extract.jsonl', 'workloads/tool-calls.jsonl'])
    p.add_argument('--force', action='append', default=[], metavar='QUANT:BACKEND=PATH',
                   help='force JSONL per quant and backend (default <run>/work/score-<quant>-<backend>/force.jsonl)')
    p.add_argument('--cases', nargs='+', default=None, metavar='PRESET:CASE',
                   help='live outcome cases to export (default: the 4 recorded cases)')
    p.add_argument('--out', default='web-viewer/src/data/webcheck-lfm3.json')
    p.add_argument('--golden', default='web-viewer/src/data/webcheck-golden.json')

    p = sub.add_parser('verify-receipt', help='re-check every hash in a receipt')
    p.add_argument('--receipt', required=True)
    p.add_argument('--root', default='.')
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return EXIT_OK if code in (None, 0) else EXIT_USAGE
    try:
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
        if args.cmd == 'export-web':
            return cmd_export_web(args)
        raise CliError(f'unknown command {args.cmd!r}')
    except CliError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return EXIT_USAGE
    except (refpack.RefpackError, scorer.ScorerError, outcomes.OutcomesError,
            workloads.WorkloadError, template.TemplateError, engine.EngineError,
            detok.DetokError, qconfig.ConfigError, receipt.ReceiptError, noise.NoiseError,
            report.ReportError, export_web.ExportError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return EXIT_USAGE

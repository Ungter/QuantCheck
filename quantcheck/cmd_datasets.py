"""Headless `dataset` commands: inspect, import and list bundled sets.

    python -m quantcheck dataset inspect <link> [--config C] [--split S] [--json]
    python -m quantcheck dataset import <link>|--preset NAME ... --out DIR [--json]
    python -m quantcheck dataset list [--json]

Every command supports --json: exactly one JSON object on stdout, progress and
human text on stderr, {"ok": false, "error": ...} with exit 2 on failure.
"""
import json
import sys
from pathlib import Path

from . import hf_datasets, paths, workloads

EXIT_OK = 0
EXIT_USAGE = 2
PROMPT_SETS = (('lfm3', 'tools/lfm3_prompts.json'), ('speed-200', 'workloads/speed-200.json'))
PROBLEM_SETS = ('qa-exact', 'json-extract', 'tool-calls')


class DatasetError(RuntimeError):
    """Invalid dataset command arguments or import failure."""


def _fail(message):
    raise DatasetError(message)


def _print_json(doc):
    print(json.dumps(doc, ensure_ascii=False))


def _note(args, text):
    print(text, file=sys.stderr if args.json else sys.stdout)


def _count_prompts(path):
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    items = doc.get('prompts') if isinstance(doc, dict) else doc
    return len(items) if isinstance(items, list) else 0


def _count_cases(path):
    return workloads.load_workload(str(path))['caseCount']


def resolve_workload(entry):
    """'preset:qa-exact' -> bundled workload path; other entries pass through."""
    if not entry.startswith('preset:'):
        return entry
    name = entry[len('preset:'):]
    if not name or not all(c.isalnum() or c in '-_' for c in name):
        _fail(f'invalid workload preset name {name!r}')
    if name not in PROBLEM_SETS:
        _fail(f'unknown workload preset {name!r}; available: {", ".join(PROBLEM_SETS)}')
    try:
        return paths.resource_str(f'workloads/{name}.jsonl')
    except FileNotFoundError:
        _fail(f'bundled workload preset {name!r} is missing from this install')


def add_parsers(sub):
    p = sub.add_parser('dataset', help='inspect/import Hugging Face datasets, list bundled sets')
    dsub = p.add_subparsers(dest='dataset_cmd', required=True)

    q = dsub.add_parser('inspect', help='configs, splits, features, preview and pinned commit')
    q.add_argument('link', help='Hugging Face dataset link or owner/name')
    q.add_argument('--config', default=None)
    q.add_argument('--split', default=None)
    q.add_argument('--json', action='store_true')

    q = dsub.add_parser('import', help='materialize prompts JSON and/or checked workload JSONL')
    q.add_argument('link', nargs='?', default=None, help='Hugging Face dataset link or owner/name')
    q.add_argument('--preset', default=None, choices=[p['id'] for p in hf_datasets.PRESETS])
    q.add_argument('--config', default=None)
    q.add_argument('--split', default=None)
    q.add_argument('--prompt-field', default=None)
    q.add_argument('--template', default=None)
    q.add_argument('--answer-field', default=None)
    q.add_argument('--choices-field', default=None)
    q.add_argument('--use', default=None, choices=hf_datasets.USE_AS)
    q.add_argument('--check', default=None, choices=hf_datasets.CHECK_PRESETS)
    q.add_argument('--rows', type=int, default=hf_datasets.DEFAULT_ROWS)
    q.add_argument('--seed', type=int, default=None)
    q.add_argument('--out', required=True, metavar='DIR')
    q.add_argument('--json', action='store_true')

    q = dsub.add_parser('list', help='bundled prompt sets and problem sets')
    q.add_argument('--json', action='store_true')


def dispatch(args, argv):
    """Run a `dataset` subcommand -> exit code, or None when args.cmd is not dataset."""
    if getattr(args, 'cmd', None) != 'dataset':
        return None
    try:
        name = args.dataset_cmd
        if name == 'inspect':
            return cmd_inspect(args, argv)
        if name == 'import':
            return cmd_import(args, argv)
        if name == 'list':
            return cmd_list(args, argv)
        raise DatasetError(f'unknown dataset command {name!r}')
    except (DatasetError, hf_datasets.HfDatasetsError, workloads.WorkloadError) as exc:
        if getattr(args, 'json', False):
            _print_json({'ok': False, 'error': str(exc)})
        else:
            print(f'error: {exc}', file=sys.stderr)
        return EXIT_USAGE


def cmd_inspect(args, argv):
    info = hf_datasets.inspect_dataset(args.link)
    config = args.config or info['config']
    split = args.split or info['split']
    if config != info['config'] or split != info['split']:
        info = hf_datasets.inspect_split(info, config, split)
    if args.json:
        _print_json({'ok': True, **info})
        return EXIT_OK
    print(f"{info['dataset']} [{info['config']}/{info['split']}] "
          f"{info.get('totalRows')} rows, commit {info.get('commit') or 'unpinned'}")
    for cfg in info['configs']:
        splits = ', '.join(f"{s['split']}={s['rows']}" for s in cfg['splits'])
        print(f"  config {cfg['config']}: {splits}")
    print('  features: ' + ', '.join(f['name'] for f in info.get('features') or []))
    for item in (info.get('preview') or [])[:2]:
        row = item.get('row') or {}
        cells = [f'{k}={hf_datasets.text_value(v)[:60]}' for k, v in list(row.items())[:4]]
        print('  preview: ' + ' | '.join(cells))
    return EXIT_OK


def _validate_fields(info, template, prompt_field, answer_field, choices_field):
    fmap = {f['name']: f for f in (info.get('features') or []) if isinstance(f, dict) and 'name' in f}
    for label, value in (('prompt field', prompt_field), ('answer field', answer_field),
                         ('choices field', choices_field)):
        if value and value not in fmap:
            _fail(f'{label} {value!r} not in this dataset; available: {list(fmap)}')
    if isinstance(template, str) and template.strip():
        missing = [n for n in hf_datasets.template_fields(template)
                   if n not in fmap and n != choices_field]
        if missing:
            _fail(f'template field(s) {missing} not in this dataset; available: {list(fmap)}')
    elif not prompt_field:
        _fail('choose --prompt-field or --template')


def cmd_import(args, argv):
    if args.preset and args.link:
        _fail('give either a link or --preset NAME, not both')
    preset = hf_datasets.preset(args.preset) if args.preset else None
    if args.preset and preset is None:
        _fail(f"unknown preset {args.preset!r}")
    if preset is None and not args.link:
        _fail('give a dataset link or --preset NAME')
    link = preset['dataset'] if preset else args.link
    info = hf_datasets.inspect_dataset(link)
    config = args.config or (preset['config'] if preset else None)
    split = args.split or (preset['split'] if preset else None)
    if (config and config != info['config']) or (split and split != info['split']):
        info = hf_datasets.inspect_split(info, config or info['config'], split or info['split'])
    template = args.template if args.template is not None else (preset['template'] if preset else None)
    prompt_field = args.prompt_field if args.prompt_field is not None else (
        (preset['promptField'] or None) if preset else None)
    answer_field = args.answer_field if args.answer_field is not None else (
        (preset['answerField'] or None) if preset else None)
    choices_field = args.choices_field if args.choices_field is not None else (
        (preset['choicesField'] or None) if preset else None)
    check = args.check if args.check is not None else (preset['check'] if preset else 'none')
    use_as = args.use if args.use is not None else (
        preset['useAs'] if preset else ('prompts' if check == 'none' else 'both'))
    max_tokens = preset['maxTokens'] if preset else hf_datasets.DEFAULT_MAX_TOKENS
    _validate_fields(info, template, prompt_field, answer_field, choices_field)
    result = hf_datasets.materialize(
        info, args.out, count=args.rows, seed=args.seed, mode='sample', use_as=use_as,
        prompt_field=prompt_field, template=template, answer_field=answer_field,
        choices_field=choices_field, check=check, max_tokens=max_tokens)
    prompts = result['promptsPath']
    workload = result['workloadPath']
    run_args = []
    if prompts:
        run_args += ['--prompts', str(prompts)]
    if workload:
        run_args += ['--workloads', str(workload)]
    doc = {
        'ok': True, 'prompts': str(prompts) if prompts else None,
        'workload': str(workload) if workload else None, 'rows': result['rowCount'],
        'provenance': result['meta'], 'provenancePath': str(result['metaPath']),
        'runArgs': run_args,
    }
    if args.json:
        _print_json(doc)
        return EXIT_OK
    print(f"imported {doc['rows']} rows from {info['dataset']} [{info['config']}/{info['split']}]")
    if prompts:
        print(f'  prompts: {prompts}')
    if workload:
        print(f'  workload: {workload}')
    print(f"  provenance: {result['metaPath']}")
    return EXIT_OK


def cmd_list(args, argv):
    prompt_sets = []
    for name, rel in PROMPT_SETS:
        path = paths.resource_str(rel)
        prompt_sets.append({'name': name, 'path': path, 'count': _count_prompts(path)})
    problem_sets = []
    for name in PROBLEM_SETS:
        path = paths.resource_str(f'workloads/{name}.jsonl')
        problem_sets.append({'name': name, 'preset': f'preset:{name}', 'path': path,
                             'count': _count_cases(path)})
    doc = {'ok': True, 'promptSets': prompt_sets, 'problemSets': problem_sets}
    if args.json:
        _print_json(doc)
        return EXIT_OK
    print('prompt sets:')
    for item in prompt_sets:
        print(f"  {item['name']}: {item['count']} prompts ({item['path']})")
    print('problem sets:')
    for item in problem_sets:
        print(f"  {item['preset']}: {item['count']} cases ({item['path']})")
    return EXIT_OK

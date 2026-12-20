"""Import Hugging Face datasets as fidelity prompts or checked problem sets.

Reads the public Hugging Face datasets-server JSON API with urllib only; no
dataset code is downloaded or executed and `datasets`/`pyarrow` are not needed:

    /splits?dataset=owner/name
    /info?dataset=owner/name
    /first-rows?dataset=...&config=...&split=...
    /rows?dataset=...&config=...&split=...&offset=...&length=...

The pinned commit sha comes from huggingface_hub when it is installed
(optional; without it imports still work with commit=None).

Materialized files (written under the run's output dir, never overwritten):
    hf-<dataset>-<config>-<split>-<rows>-<hash>.prompts.json  {"prompts": [{"id","prompt"}]}
    hf-<dataset>-<config>-<split>-<rows>-<hash>.jsonl         workload cases (workloads.py)
    hf-<dataset>-<config>-<split>-<rows>-<hash>.meta.json     provenance sidecar
"""
import hashlib
import json
import random
import re
import time
from pathlib import Path
from string import Formatter
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlencode, urlsplit
from urllib.request import Request, urlopen

from . import checks, workloads

HF_API = 'https://datasets-server.huggingface.co'
HF_HOSTS = ('huggingface.co', 'www.huggingface.co')
TIMEOUT = 20
MAX_RESPONSE_BYTES = 64 << 20
ROWS_PAGE = 100          # datasets-server caps `length` at 100 rows per call
DEFAULT_ROWS = 100
MAX_ROWS = 2000
DEFAULT_MAX_TOKENS = 64
META_FORMAT = 'quantcheck-hf-import/1'
USER_AGENT = 'quantcheck-hf-datasets'
CHECK_PRESETS = ('none', 'exact', 'contains', 'number', 'choice')
USE_AS = ('prompts', 'problems', 'both')
LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'

PRESETS = (
    {'id': 'gsm8k', 'label': 'GSM8K math (number)', 'dataset': 'openai/gsm8k',
     'config': 'main', 'split': 'test', 'promptField': 'question', 'template': '',
     'answerField': 'answer', 'choicesField': '', 'check': 'number', 'maxTokens': 512,
     'useAs': 'both'},
    {'id': 'mmlu', 'label': 'MMLU multiple choice', 'dataset': 'cais/mmlu',
     'config': 'all', 'split': 'test', 'promptField': 'question', 'template': '',
     'answerField': 'answer', 'choicesField': 'choices', 'check': 'choice', 'maxTokens': 8,
     'useAs': 'both'},
    {'id': 'alpaca', 'label': 'Alpaca instructions (prompts only)', 'dataset': 'tatsu-lab/alpaca',
     'config': 'default', 'split': 'train', 'promptField': 'instruction',
     'template': '{instruction}\\n\\n{input}', 'answerField': '', 'choicesField': '',
     'check': 'none', 'maxTokens': 64, 'useAs': 'prompts'},
)

_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
_REV_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._/-]*$')
_FIELD_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_NUMBER_DTYPES = ('int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64',
                  'float16', 'float32', 'float64', 'float', 'double', 'decimal')


class HfDatasetsError(RuntimeError):
    """A dataset link, the datasets server response or an import is invalid."""


def preset(preset_id):
    """Preset by id ('gsm8k', 'mmlu', 'alpaca') or None."""
    for item in PRESETS:
        if item['id'] == preset_id:
            return dict(item)
    return None


def _clip(text, limit=240):
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit] + '...'


# ------------------------------------------------------------------ transport

def _error_detail(exc):
    try:
        body = exc.read(4096)
    except Exception:
        body = b''
    try:
        doc = json.loads(body.decode('utf-8', 'replace'))
        if isinstance(doc, dict) and doc.get('error'):
            return _clip(doc['error'])
    except (ValueError, TypeError):
        pass
    return _clip(body.decode('utf-8', 'replace')) or f'HTTP {exc.code}'


def http_json(url, params=None, *, timeout=TIMEOUT):
    """GET a JSON document from the datasets server with a timeout."""
    if params:
        url = f'{url}?{urlencode(params)}'
    request = Request(url, headers={'User-Agent': USER_AGENT, 'Accept': 'application/json'})
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read(MAX_RESPONSE_BYTES)
    except HTTPError as exc:
        detail = _error_detail(exc)
        if exc.code in (401, 403):
            raise HfDatasetsError('this dataset is gated, private or does not exist — accept its '
                                  'terms on huggingface.co, then retry') from None
        if exc.code == 404:
            raise HfDatasetsError(f'the datasets server has no data for this dataset ({detail})') from None
        raise HfDatasetsError(f'datasets server error {exc.code}: {detail}') from None
    except (URLError, OSError, TimeoutError) as exc:
        raise HfDatasetsError('cannot reach the Hugging Face datasets server: '
                              f'{_clip(getattr(exc, "reason", exc))}') from None
    try:
        return json.loads(body.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HfDatasetsError(f'invalid JSON from the datasets server: {exc}') from None


def hub_commit(repo, revision=None):
    """Pinned commit sha for a dataset repo via huggingface_hub (optional)."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return {'sha': None, 'gated': None, 'private': None, 'note': 'huggingface_hub is not installed'}
    try:
        info = HfApi().dataset_info(repo, revision=revision or 'main')
    except Exception as exc:
        return {'sha': None, 'gated': None, 'private': None, 'note': _clip(exc, 160)}
    gated = getattr(info, 'gated', None)
    return {'sha': getattr(info, 'sha', None),
            'gated': None if gated is None else bool(gated),
            'private': bool(getattr(info, 'private', False)), 'note': None}


# ------------------------------------------------------------------ link parsing

def _check_name(part, what):
    if not isinstance(part, str) or not _NAME_RE.match(part) or '..' in part or len(part) > 96:
        raise HfDatasetsError(f'invalid {what} {part!r}')
    return part


def _check_part(value, what):
    if (not isinstance(value, str) or not value or len(value) > 100 or '..' in value
            or any(ord(ch) < 32 for ch in value)):
        raise HfDatasetsError(f'invalid {what} {value!r}')
    return value


def parse_link(text):
    """Parse a dataset link or id -> {'url','dataset','config','split','revision'}.

    Accepted: https://huggingface.co/datasets/owner/name (optional /viewer/<config>/<split>,
    /tree/<rev>, ?config=&split=&revision=), bare owner/name, owner/name/config and
    owner/name/config/split. Raises HfDatasetsError for other hosts or bad names.
    """
    if not isinstance(text, str):
        raise HfDatasetsError('enter a Hugging Face dataset link or owner/name')
    raw = text.strip()
    if not raw:
        raise HfDatasetsError('enter a Hugging Face dataset link or owner/name')
    if any(ch in raw for ch in ('\x00', '\n', '\r', '\t')):
        raise HfDatasetsError('the link contains control characters')
    config = split = revision = None
    if '://' in raw or raw.lower().startswith(('http:', 'https:')):
        try:
            parts = urlsplit(raw)
            port = parts.port
        except ValueError:
            raise HfDatasetsError('invalid Hugging Face URL') from None
        if parts.scheme != 'https' or parts.username or parts.password or port not in (None, 443):
            raise HfDatasetsError('only https://huggingface.co/datasets links are supported')
        if parts.hostname not in HF_HOSTS:
            raise HfDatasetsError(f'not a Hugging Face link: {parts.hostname or raw}')
        path = unquote(parts.path)
        if '\\' in path or '..' in path:
            raise HfDatasetsError('the link path must not contain . or .. segments')
        segments = [s for s in path.split('/') if s]
        if not segments or segments[0] != 'datasets':
            raise HfDatasetsError('use a huggingface.co/datasets/owner/name link')
        segments = segments[1:]
        if len(segments) < 2:
            raise HfDatasetsError('a dataset link needs owner/name')
        owner, name, rest = segments[0], segments[1], segments[2:]
        if rest:
            if rest[0] == 'viewer':
                if len(rest) > 1:
                    config = rest[1]
                if len(rest) > 2:
                    split = rest[2]
            elif rest[0] in ('tree', 'blob', 'resolve'):
                if len(rest) < 2:
                    raise HfDatasetsError(f'a {rest[0]} link needs a revision: /{rest[0]}/<revision>')
                revision = rest[1]
            else:
                raise HfDatasetsError(f'unsupported link path /{rest[0]}; use a dataset, viewer, tree '
                                      'or blob link')
        query = parse_qs(parts.query)
        for key in ('config', 'split', 'revision'):
            if query.get(key):
                value = query[key][0]
                if key == 'config':
                    config = value
                elif key == 'split':
                    split = value
                else:
                    revision = value
    else:
        if any(ch in raw for ch in ('\\', ':', '?', '#', ' ')):
            raise HfDatasetsError('enter a huggingface.co/datasets link or owner/name')
        segments = [s for s in raw.split('/') if s]
        if not 2 <= len(segments) <= 4:
            raise HfDatasetsError('enter owner/name (optionally owner/name/config/split)')
        owner, name = segments[0], segments[1]
        if len(segments) > 2:
            config = segments[2]
        if len(segments) > 3:
            split = segments[3]
    owner = _check_name(owner, 'owner')
    name = _check_name(name, 'dataset name')
    if config is not None:
        _check_part(config, 'config')
    if split is not None:
        _check_part(split, 'split')
    if revision is not None:
        if not _REV_RE.match(revision) or '..' in revision:
            raise HfDatasetsError(f'invalid revision {revision!r}')
    return {'url': raw, 'dataset': f'{owner}/{name}', 'config': config, 'split': split,
            'revision': revision}


# ------------------------------------------------------------------ features

def feature_kind(spec):
    """datasets-server type object -> {'kind', 'names'?}."""
    if not isinstance(spec, dict):
        return {'kind': 'other'}
    kind = spec.get('_type')
    if kind == 'Value':
        dtype = str(spec.get('dtype') or '')
        if dtype == 'string':
            return {'kind': 'text'}
        if dtype in _NUMBER_DTYPES or dtype.startswith(('int', 'uint', 'float')):
            return {'kind': 'number'}
        if dtype == 'bool':
            return {'kind': 'bool'}
        return {'kind': 'other'}
    if kind == 'ClassLabel':
        names = spec.get('names')
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names, key=lambda x: int(x) if str(x).isdigit() else x)]
        if not isinstance(names, list):
            names = []
        return {'kind': 'class', 'names': [str(n) for n in names]}
    if kind == 'List':
        inner = feature_kind(spec.get('feature'))
        return {'kind': 'list', 'of': inner['kind'] if inner['kind'] in ('text', 'number') else 'other'}
    return {'kind': 'other'}


def _features_from_info(mapping):
    out = []
    if isinstance(mapping, dict):
        for name, spec in mapping.items():
            if isinstance(name, str):
                out.append({'name': name, **feature_kind(spec)})
    return out


def _features_from_rows(items):
    out = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and isinstance(item.get('name'), str):
                out.append({'name': item['name'], **feature_kind(item.get('type'))})
    return out


def _as_map(features):
    return {f['name']: f for f in features if isinstance(f, dict) and isinstance(f.get('name'), str)}


def convert_row(features, row):
    """Row dict -> display values (ClassLabel ints become their names)."""
    fmap = _as_map(features)
    out = {}
    if isinstance(row, dict):
        for name, value in row.items():
            spec = fmap.get(name) or {}
            if spec.get('kind') == 'class' and isinstance(value, int) and not isinstance(value, bool):
                names = spec.get('names') or []
                out[name] = names[value] if 0 <= value < len(names) else value
            else:
                out[name] = value
    return out


def text_value(value):
    """Display text for a cell: None -> '', lists joined, objects as JSON."""
    if value is None:
        return ''
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return ', '.join(text_value(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


# ------------------------------------------------------------------ inspection

def _find_config(configs, name):
    for cfg in configs:
        if cfg['config'] == name:
            return cfg
    return None


def _split_info(config, name):
    for item in config['splits']:
        if item['split'] == name:
            return item
    return None


def _with_preview(info, fetch, config=None, split=None):
    config = config or info['config']
    split = split or info['split']
    doc = fetch(f'{HF_API}/first-rows',
                {'dataset': info['dataset'], 'config': config, 'split': split})
    features = _features_from_rows(doc.get('features')) if isinstance(doc, dict) else []
    cfg = _find_config(info.get('configs') or [], config)
    if not features and cfg:
        features = list(cfg['features'])
    preview = []
    rows = doc.get('rows') if isinstance(doc, dict) else None
    if isinstance(rows, list):
        for item in rows[:2]:
            if isinstance(item, dict) and isinstance(item.get('row'), dict):
                preview.append({'rowIdx': item.get('row_idx'),
                                'row': convert_row(features, item['row'])})
    sinfo = _split_info(cfg, split) if cfg else None
    out = dict(info)
    out.update({'config': config, 'split': split, 'features': features, 'preview': preview,
                'totalRows': sinfo['rows'] if sinfo and sinfo['rows'] is not None else info.get('totalRows')})
    return out


def inspect_dataset(text, *, fetch=None, commit=None):
    """Read-only lookup: configs, splits, features, 2-row preview and commit sha."""
    fetch = http_json if fetch is None else fetch
    commit = hub_commit if commit is None else commit
    parsed = parse_link(text)
    repo = parsed['dataset']
    splits_doc = fetch(f'{HF_API}/splits', {'dataset': repo})
    pairs = []
    if isinstance(splits_doc, dict):
        for item in splits_doc.get('splits') or []:
            if (isinstance(item, dict) and isinstance(item.get('config'), str)
                    and isinstance(item.get('split'), str)):
                pairs.append((item['config'], item['split']))
    if not pairs:
        raise HfDatasetsError(f'{repo}: the datasets server lists no splits for this dataset '
                              '(it may be empty or have no viewer)')
    info_doc = fetch(f'{HF_API}/info', {'dataset': repo})
    dataset_info = info_doc.get('dataset_info') if isinstance(info_doc, dict) else None
    if not isinstance(dataset_info, dict):
        dataset_info = {}
    configs = []
    raws = {}
    for config_name, split_name in pairs:
        cfg = _find_config(configs, config_name)
        if cfg is None:
            raw = dataset_info.get(config_name)
            raw = raw if isinstance(raw, dict) else {}
            cfg = {'config': config_name, 'features': _features_from_info(raw.get('features')),
                   'splits': []}
            configs.append(cfg)
            raws[config_name] = raw
        raw_splits = raws[config_name].get('splits')
        meta = raw_splits.get(split_name) if isinstance(raw_splits, dict) else None
        rows = meta.get('num_examples') if isinstance(meta, dict) else None
        cfg['splits'].append({'split': split_name,
                              'rows': rows if isinstance(rows, int) and not isinstance(rows, bool) else None})
    wanted_config = parsed['config']
    cfg = _find_config(configs, wanted_config) if wanted_config else None
    if wanted_config and cfg is None:
        names = ', '.join(c['config'] for c in configs[:6]) + (' ...' if len(configs) > 6 else '')
        raise HfDatasetsError(f'{repo}: no config {wanted_config!r}; available: {names}')
    if cfg is None:
        cfg = configs[0]
    wanted_split = parsed['split']
    sinfo = _split_info(cfg, wanted_split) if wanted_split else None
    if wanted_split and sinfo is None:
        names = ', '.join(s['split'] for s in cfg['splits'])
        raise HfDatasetsError(f'{repo} [{cfg["config"]}]: no split {wanted_split!r}; available: {names}')
    if sinfo is None:
        sinfo = cfg['splits'][0]
    pin = commit(repo, parsed['revision'])
    pin = pin if isinstance(pin, dict) else {}
    info = {
        'url': parsed['url'], 'dataset': repo, 'revision': parsed['revision'] or 'main',
        'commit': pin.get('sha'), 'gated': pin.get('gated'), 'private': pin.get('private'),
        'commitNote': pin.get('note'), 'configs': configs, 'config': cfg['config'],
        'split': sinfo['split'], 'totalRows': sinfo['rows'], 'features': cfg['features'],
        'preview': [],
    }
    return _with_preview(info, fetch)


def inspect_split(info, config, split, *, fetch=None):
    """Refresh features/preview/totalRows for another config/split of an inspected dataset."""
    fetch = http_json if fetch is None else fetch
    cfg = _find_config(info.get('configs') or [], config)
    if cfg is None:
        raise HfDatasetsError(f"{info.get('dataset')}: no config {config!r}")
    if _split_info(cfg, split) is None:
        raise HfDatasetsError(f"{info.get('dataset')} [{config}]: no split {split!r}")
    return _with_preview(info, fetch, config, split)


# ------------------------------------------------------------------ rows

def seed_for(dataset, config, split):
    """Deterministic default seed from the dataset coordinates."""
    blob = f'{dataset}\n{config}\n{split}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], 'big')


def sample_indices(total, count, seed=0, *, mode='sample'):
    """Sorted row indices: the first `count` rows or a seeded sample without replacement."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise HfDatasetsError('the selected split has no rows')
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_ROWS:
        raise HfDatasetsError(f'rows must be a whole number from 1 to {MAX_ROWS}')
    if mode not in ('sample', 'first'):
        raise HfDatasetsError(f'sampling mode must be sample or first, got {mode!r}')
    count = min(count, total)
    if mode == 'first' or count == total:
        return list(range(count))
    return sorted(random.Random(seed).sample(range(total), count))


def _runs(indices):
    runs = []
    for index in indices:
        if runs and index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    return runs


def fetch_rows(dataset, config, split, indices, *, fetch=None, features=None, page=ROWS_PAGE):
    """Rows for the given row indices, in order; ClassLabel ints become names."""
    fetch = http_json if fetch is None else fetch
    wanted = sorted({int(i) for i in indices})
    if not wanted:
        return []
    if wanted[0] < 0:
        raise HfDatasetsError('row indices must not be negative')
    out = []
    for run in _runs(wanted):
        pos = 0
        while pos < len(run):
            chunk = run[pos:pos + page]
            offset = chunk[0]
            length = chunk[-1] - chunk[0] + 1
            doc = fetch(f'{HF_API}/rows', {'dataset': dataset, 'config': config, 'split': split,
                                           'offset': offset, 'length': length})
            rows = doc.get('rows') if isinstance(doc, dict) else None
            if not isinstance(rows, list):
                raise HfDatasetsError('the datasets server returned no rows')
            by_idx = {r.get('row_idx'): r.get('row')
                      for r in rows if isinstance(r, dict) and isinstance(r.get('row'), dict)}
            for index in chunk:
                row = by_idx.get(index)
                if row is None:
                    raise HfDatasetsError(f'row {index} is missing from the datasets server response')
                out.append({'rowIdx': index, 'row': convert_row(features, row) if features else row})
            pos += len(chunk)
    return out


# ------------------------------------------------------------------ prompts and checks

def template_fields(template):
    """Field names referenced by a '{field}' template; rejects other braces."""
    if not isinstance(template, str):
        raise HfDatasetsError('template must be a string')
    text = template.replace('\\n', '\n')
    names = []
    try:
        parts = list(Formatter().parse(text))
    except ValueError as exc:
        raise HfDatasetsError(f'template is malformed: {exc}') from None
    for _literal, field, spec, conversion in parts:
        if field is None:
            continue
        if not _FIELD_RE.match(field):
            raise HfDatasetsError(f'template placeholder {{{field}}} must be a plain field name')
        if spec or conversion:
            raise HfDatasetsError(f'template placeholder {{{field}}} cannot have a format or conversion')
        if field not in names:
            names.append(field)
    return names


def _expand(template, values):
    text = template.replace('\\n', '\n')
    out = []
    for literal, field, _spec, _conversion in Formatter().parse(text):
        out.append(literal)
        if field is not None:
            out.append(values[field])
    return ''.join(out)


def format_choices(choices):
    """['x', 'y'] -> 'A. x\\nB. y'."""
    if not isinstance(choices, list) or not choices:
        raise HfDatasetsError('choices must be a non-empty list')
    if len(choices) > len(LETTERS):
        raise HfDatasetsError(f'more than {len(LETTERS)} choices')
    return '\n'.join(f'{LETTERS[i]}. {text_value(c).strip()}' for i, c in enumerate(choices))


def render_prompt(row, features, *, prompt_field=None, template=None, choices_field=None):
    """One row -> prompt text from a field or a '{field}' template (with choices appended)."""
    fmap = _as_map(features)
    choices = row.get(choices_field) if choices_field else None
    if isinstance(template, str) and template.strip():
        names = template_fields(template)
        missing = [n for n in names if n not in fmap and n != choices_field]
        if missing:
            raise HfDatasetsError(f'template field(s) {missing} not in this dataset; '
                                  f'available: {list(fmap)[:8]}')
        values = {}
        for name in fmap:
            value = row.get(name)
            if name == choices_field and isinstance(value, list):
                values[name] = format_choices(value)
            else:
                values[name] = text_value(value)
        prompt = _expand(template, values)
        if choices_field and choices_field not in names and isinstance(choices, list):
            prompt = prompt.rstrip() + '\n\n' + format_choices(choices)
        prompt = prompt.strip()
    else:
        if not prompt_field:
            raise HfDatasetsError('choose a prompt field or a template')
        if prompt_field not in fmap:
            raise HfDatasetsError(f'prompt field {prompt_field!r} not in this dataset; '
                                  f'available: {list(fmap)[:8]}')
        prompt = text_value(row.get(prompt_field)).strip()
        if isinstance(choices, list):
            prompt = (prompt + '\n\n' + format_choices(choices)).strip()
    if not prompt:
        raise HfDatasetsError(f'empty prompt from {prompt_field or template!r}')
    return prompt


def _answer_letter(answer, row, choices_field):
    text = answer.strip()
    if len(text) == 1 and text.isascii() and text.isalpha():
        return text.upper()
    if text.isdigit() and choices_field:
        choices = row.get(choices_field)
        index = int(text)
        if isinstance(choices, list) and 0 <= index < len(choices) and index < len(LETTERS):
            return LETTERS[index]
    raise HfDatasetsError(f'answer {answer[:60]!r} is not a choice letter (A-Z); '
                          'pick a letter answer field or a choices field')


def build_check(check, row, features, *, answer_field=None, choices_field=None):
    """Check spec for one row from the preset ('none' -> None)."""
    if check not in CHECK_PRESETS:
        raise HfDatasetsError(f'check must be one of {CHECK_PRESETS}, got {check!r}')
    if check == 'none':
        return None
    answer = text_value(row.get(answer_field)).strip() if answer_field else ''
    if not answer:
        raise HfDatasetsError(f"row needs an answer field for the {check!r} check")
    if check in ('exact', 'contains'):
        spec = {'type': check, 'answer': answer}
    elif check == 'number':
        number = checks.extract_final_number(answer)
        if number is None:
            raise HfDatasetsError(f'answer {answer[:60]!r} has no number for the number check')
        spec = {'type': 'number', 'answer': number.replace(',', '')}
    else:
        spec = {'type': 'choice', 'answer': _answer_letter(answer, row, choices_field)}
    try:
        return checks.validate_spec(spec)
    except checks.ChecksError as exc:
        raise HfDatasetsError(str(exc)) from None


# ------------------------------------------------------------------ materialization

def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def _sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _safe_stem(dataset, config, split, count):
    parts = []
    for raw in (dataset.split('/', 1)[-1], config, split):
        part = re.sub(r'[^A-Za-z0-9._-]+', '-', str(raw)).strip('.-')[:32]
        if part:
            parts.append(part)
    return 'hf-' + '-'.join(parts + [str(count)])


def build_import(info, rows, *, use_as='both', prompt_field=None, template=None, answer_field=None,
                 choices_field=None, check='none', max_tokens=DEFAULT_MAX_TOKENS, chat=False,
                 mode='sample', seed=None, id_prefix=None):
    """Rows -> {'stem','label','prompts','cases','meta',...}. No files are written."""
    if use_as not in USE_AS:
        raise HfDatasetsError(f'use-as must be one of {USE_AS}, got {use_as!r}')
    if check not in CHECK_PRESETS:
        raise HfDatasetsError(f'check must be one of {CHECK_PRESETS}, got {check!r}')
    if use_as in ('problems', 'both') and check == 'none':
        raise HfDatasetsError("problem sets need a check preset (exact, contains, number or choice); "
                              "choose Prompts to import prompts only")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= workloads.MAX_TOKENS:
        raise HfDatasetsError(f'max_tokens must be a whole number from 1 to {workloads.MAX_TOKENS}')
    features = info.get('features') or []
    fmap = _as_map(features)
    for label, value in (('prompt field', prompt_field), ('answer field', answer_field),
                         ('choices field', choices_field)):
        if value and value not in fmap:
            raise HfDatasetsError(f'{label} {value!r} not in this dataset; available: {list(fmap)}')
    if not rows:
        raise HfDatasetsError('no rows to import')
    prefix = id_prefix or f"{info['split']}-"
    prompts, cases, indices = [], [], []
    seen = set()
    for position, item in enumerate(rows):
        row_idx = item.get('rowIdx') if isinstance(item, dict) else None
        row = item.get('row') if isinstance(item, dict) else None
        if not isinstance(row, dict):
            raise HfDatasetsError('row is not an object')
        if isinstance(row_idx, int) and not isinstance(row_idx, bool):
            indices.append(row_idx)
        ident = f'{prefix}{row_idx if row_idx is not None else position}'
        if ident in seen:
            raise HfDatasetsError(f'duplicate row id {ident!r}')
        seen.add(ident)
        prompt = render_prompt(row, features, prompt_field=prompt_field, template=template,
                               choices_field=choices_field)
        if use_as in ('prompts', 'both'):
            prompts.append({'id': ident, 'prompt': prompt})
        if use_as in ('problems', 'both'):
            spec = build_check(check, row, features, answer_field=answer_field,
                               choices_field=choices_field)
            if chat:
                case = {'id': ident, 'messages': [{'role': 'user', 'content': prompt}],
                        'max_tokens': max_tokens, 'check': spec}
            else:
                case = {'id': ident, 'prompt': prompt, 'max_tokens': max_tokens, 'check': spec}
            try:
                cases.append(workloads.validate_case(case, f'row {row_idx}'))
            except workloads.WorkloadError as exc:
                raise HfDatasetsError(str(exc)) from None
    content = {}
    if prompts:
        content['prompts'] = prompts
    if cases:
        content['cases'] = cases
    content_sha = _sha256(_canonical(content))
    seed_value = seed if seed is not None else seed_for(info['dataset'], info['config'], info['split'])
    identity = {
        'dataset': info['dataset'], 'config': info['config'], 'split': info['split'],
        'commit': info.get('commit'), 'rowIndices': indices, 'contentSha256': content_sha,
        'promptField': prompt_field or None, 'template': template or None,
        'answerField': answer_field or None, 'choicesField': choices_field or None,
        'check': check, 'useAs': use_as, 'chat': bool(chat), 'maxTokens': max_tokens,
    }
    import_sha = _sha256(_canonical(identity))
    stem = f"{_safe_stem(info['dataset'], info['config'], info['split'], len(rows))}-{import_sha[:8]}"
    meta = {
        'format': META_FORMAT, **identity,
        'revision': info.get('revision'), 'rowCount': len(rows), 'sampling': mode,
        'seed': seed_value, 'promptCount': len(prompts), 'caseCount': len(cases),
    }
    return {'stem': stem, 'name': stem,
            'label': f"{info['dataset']} {info['config']}/{info['split']}",
            'prompts': {'prompts': prompts} if prompts else None, 'cases': cases or None,
            'meta': meta, 'rowCount': len(rows), 'promptCount': len(prompts),
            'caseCount': len(cases)}


def _write_new(path, payload):
    """Write text without overwriting; identical existing content is reused -> wrote?"""
    try:
        with open(path, 'x', encoding='utf-8', newline='\n') as stream:
            stream.write(payload)
        return True
    except FileExistsError:
        try:
            existing = Path(path).read_text(encoding='utf-8')
        except OSError as exc:
            raise HfDatasetsError(f'cannot read existing {path}: {exc}') from None
        if existing == payload:
            return False
        raise HfDatasetsError(f'cannot write {path}: a different file with that name exists') from None
    except OSError as exc:
        raise HfDatasetsError(f'cannot write {path}: {exc}') from None


def write_import(imported, out_dir):
    """Write prompts/workload/meta under out_dir (never overwrites) -> paths dict."""
    out = Path(out_dir)
    stem = imported['stem']
    files = {}
    prompts_path = workload_path = None
    meta_path = out / f'{stem}.meta.json'
    doc = dict(imported['meta'])
    try:
        out.mkdir(parents=True, exist_ok=True)
        if imported.get('prompts'):
            prompts_path = out / f'{stem}.prompts.json'
            payload = json.dumps(imported['prompts'], ensure_ascii=False, indent=1)
            _write_new(prompts_path, payload)
            files['prompts'] = {'file': prompts_path.name, 'sha256': _sha256(payload),
                                'count': imported['promptCount']}
        if imported.get('cases'):
            workload_path = out / f'{stem}.jsonl'
            payload = ''.join(json.dumps(case, ensure_ascii=False) + '\n'
                              for case in imported['cases'])
            _write_new(workload_path, payload)
            files['workload'] = {'file': workload_path.name, 'sha256': _sha256(payload),
                                 'count': imported['caseCount']}
        doc['files'] = files
        doc.setdefault('createdUtc', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        if not meta_path.exists():
            _write_new(meta_path, json.dumps(doc, ensure_ascii=False, indent=1) + '\n')
    except OSError as exc:
        raise HfDatasetsError(f'cannot write to {out}: {exc}') from None
    return {'promptsPath': prompts_path, 'workloadPath': workload_path, 'metaPath': meta_path,
            'meta': doc}


def materialize(info, out_dir, *, count=DEFAULT_ROWS, seed=None, mode='sample', fetch=None,
                use_as='both', prompt_field=None, template=None, answer_field=None,
                choices_field=None, check='none', max_tokens=DEFAULT_MAX_TOKENS, chat=False):
    """Fetch rows, build the import and write it under out_dir -> paths + counts."""
    fetch = http_json if fetch is None else fetch
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_ROWS:
        raise HfDatasetsError(f'rows must be a whole number from 1 to {MAX_ROWS}')
    total = info.get('totalRows')
    if not isinstance(total, int) or isinstance(total, bool) or total < 1:
        raise HfDatasetsError('the datasets server did not report the row count for this split')
    if seed is None:
        seed = seed_for(info['dataset'], info['config'], info['split'])
    indices = sample_indices(total, count, seed, mode=mode)
    rows = fetch_rows(info['dataset'], info['config'], info['split'], indices, fetch=fetch,
                      features=info.get('features') or [])
    imported = build_import(info, rows, use_as=use_as, prompt_field=prompt_field, template=template,
                            answer_field=answer_field, choices_field=choices_field, check=check,
                            max_tokens=max_tokens, chat=chat, mode=mode, seed=seed)
    written = write_import(imported, out_dir)
    return {**written, 'import': imported, 'rowCount': imported['rowCount'],
            'promptCount': imported['promptCount'], 'caseCount': imported['caseCount']}

"""Workload JSONL: one case per line (docs/quant-check/workloads.md).

Line shape:
  {"id": str, "messages": [{"role","content"}...], "tools": [...]?, "max_tokens": int,
   "check": {...}, "enable_thinking": bool?}          chat case (rendered by the GGUF template)
  {"id": str, "prompt": str, "max_tokens": int, "check": {...}}   raw case (no template)

Fail closed: bad JSON, unknown fields, duplicate ids, both or neither of
messages/prompt, bad roles, bad max_tokens or a bad check spec raise
WorkloadError naming the file and line.
"""
import hashlib
import json
from pathlib import Path

from . import checks
from .template import ALLOWED_ROLES

MAX_TOKENS = 1024      # tools/qc_logits.cpp kCtx
CASE_FIELDS = ('id', 'messages', 'prompt', 'tools', 'max_tokens', 'check', 'enable_thinking')


class WorkloadError(RuntimeError):
    """A workload file is unreadable or a case is malformed."""


def validate_tools(tools, where):
    if not isinstance(tools, list) or not tools:
        raise WorkloadError(f'{where}: must be a non-empty list of tool schemas')
    out = []
    for i, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise WorkloadError(f'{where}[{i}]: must be an object')
        if tool.get('type', 'function') != 'function':
            raise WorkloadError(f"{where}[{i}]: type must be 'function'")
        fn = tool.get('function', tool)
        if not isinstance(fn, dict):
            raise WorkloadError(f'{where}[{i}]: function must be an object')
        if not isinstance(fn.get('name'), str) or not fn['name'].strip():
            raise WorkloadError(f'{where}[{i}]: function.name must be a non-empty string')
        if 'description' in fn and not isinstance(fn['description'], str):
            raise WorkloadError(f'{where}[{i}]: function.description must be a string')
        if 'parameters' in fn and not isinstance(fn['parameters'], dict):
            raise WorkloadError(f'{where}[{i}]: function.parameters must be an object')
        out.append(tool)
    names = [t.get('function', t)['name'] for t in out]
    if len(set(names)) != len(names):
        raise WorkloadError(f'{where}: duplicate tool names')
    return out


def validate_case(obj, where):
    """One parsed JSONL line -> normalized case dict. Raises WorkloadError."""
    if not isinstance(obj, dict):
        raise WorkloadError(f'{where}: must be a JSON object')
    unknown = sorted(set(obj) - set(CASE_FIELDS))
    if unknown:
        raise WorkloadError(f'{where}: unknown field(s) {unknown}')
    cid = obj.get('id')
    if not isinstance(cid, str) or not cid.strip():
        raise WorkloadError(f'{where}: id must be a non-empty string')
    has_messages = 'messages' in obj
    has_prompt = 'prompt' in obj
    if has_messages == has_prompt:
        raise WorkloadError(f'{where}: give exactly one of messages or prompt')
    case = {'id': cid}
    if has_messages:
        msgs = obj['messages']
        if not isinstance(msgs, list) or not msgs:
            raise WorkloadError(f'{where}: messages must be a non-empty list')
        out = []
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or set(m) - {'role', 'content'}:
                raise WorkloadError(f'{where}.messages[{i}]: expected {{"role","content"}}')
            if m.get('role') not in ALLOWED_ROLES:
                raise WorkloadError(f'{where}.messages[{i}]: role {m.get("role")!r} not in {ALLOWED_ROLES}')
            if not isinstance(m.get('content'), str):
                raise WorkloadError(f'{where}.messages[{i}]: content must be a string')
            out.append({'role': m['role'], 'content': m['content']})
        case['messages'] = out
        if 'tools' in obj:
            case['tools'] = validate_tools(obj['tools'], f'{where}.tools')
        if 'enable_thinking' in obj:
            if not isinstance(obj['enable_thinking'], bool):
                raise WorkloadError(f'{where}.enable_thinking: must be a boolean')
            case['enable_thinking'] = obj['enable_thinking']
    else:
        prompt = obj['prompt']
        if not isinstance(prompt, str) or not prompt:
            raise WorkloadError(f'{where}: prompt must be a non-empty string')
        if 'tools' in obj:
            raise WorkloadError(f'{where}: tools require messages')
        if 'enable_thinking' in obj:
            raise WorkloadError(f'{where}: enable_thinking requires messages')
        case['prompt'] = prompt
    mt = obj.get('max_tokens')
    if isinstance(mt, bool) or not isinstance(mt, int) or not 1 <= mt <= MAX_TOKENS:
        raise WorkloadError(f'{where}: max_tokens must be an integer in 1..{MAX_TOKENS}')
    case['max_tokens'] = mt
    if 'check' not in obj:
        raise WorkloadError(f'{where}: missing check')
    try:
        case['check'] = checks.validate_spec(obj['check'])
    except checks.ChecksError as exc:
        raise WorkloadError(f'{where}.check: {exc}') from None
    return case


def load_workload(path):
    """Read a workload JSONL file -> {'path','cases','sha256','caseCount'}."""
    p = Path(path)
    try:
        text = p.read_text(encoding='utf-8')
    except OSError as exc:
        raise WorkloadError(f'cannot read workload {path}: {exc}') from None
    cases = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise WorkloadError(f'{path}:{lineno}: invalid JSON ({exc})') from None
        cases.append(validate_case(obj, f'{path}:{lineno}'))
    if not cases:
        raise WorkloadError(f'{path}: no cases')
    ids = [c['id'] for c in cases]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise WorkloadError(f'{path}: duplicate case ids {dup}')
    return {'path': str(path).replace('\\', '/'), 'cases': cases,
            'sha256': workload_sha256(cases), 'caseCount': len(cases)}


def workload_sha256(cases):
    """sha256 of the canonical case list (provenance for result files)."""
    blob = json.dumps(cases, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()

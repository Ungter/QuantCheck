"""Outcome checks for free generation (roadmap step 3).

A check spec is a JSON object with a `type`:
  exact        {type, answer, accept?: [str]}        normalized answer equality
  regex        {type, pattern, flags?: "ims", fullmatch?: bool}
  json_schema  {type, schema}                        parse JSON + validate against a
                                                     minimal JSON-Schema subset
  tool_call    {type, name, arguments?: {...}}       one tool call, name + argument
                                                     AST match (order-insensitive)
  unit_test    {type, command: [argv...], timeout_s?}  user command hook: stdin is
                                                     the output, exit 0 = pass

Supported schema keywords: type, properties, required, additionalProperties,
items, enum, const, minimum, maximum, minLength, maxLength, minItems, maxItems,
pattern, description, title, $schema, default. Anything else is rejected when
the workload is loaded (fail closed), never silently ignored.

Tool calls are parsed in LFM3's syntax, the one its GGUF chat template renders:
  <tool_call>
  <function=NAME>
  <parameter=ARG>
  VALUE
  </parameter>
  </function>
  </tool_call>
Values are JSON when they look like JSON (numbers, true/false/null, quoted
strings, objects, arrays), otherwise the raw text is the string value.
"""
import json
import math
import re
import subprocess
import unicodedata

CHECK_TYPES = ('exact', 'regex', 'json_schema', 'tool_call', 'unit_test')
DEFAULT_UNIT_TEST_TIMEOUT_S = 10
MAX_UNIT_TEST_TIMEOUT_S = 300

SCHEMA_KEYWORDS = ('type', 'properties', 'required', 'additionalProperties', 'items', 'enum',
                   'const', 'minimum', 'maximum', 'minLength', 'maxLength', 'minItems', 'maxItems',
                   'pattern', 'description', 'title', '$schema', 'default')
JSON_TYPES = ('object', 'array', 'string', 'number', 'integer', 'boolean', 'null')


class ChecksError(ValueError):
    """A check spec is malformed or the output cannot be evaluated."""


# ---------------------------------------------------------------- JSON values

def ast_equal(a, b):
    """Strict JSON value equality: objects order-insensitive, bool != number."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and a == b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(ast_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(ast_equal(a[k], b[k]) for k in a)
    return False


def normalize_answer(text):
    """NFKC, lowercase, collapsed whitespace, no wrapping quotes, no trailing .!"""
    if not isinstance(text, str):
        raise ChecksError('answer text must be a string')
    s = unicodedata.normalize('NFKC', text).strip().lower()
    s = re.sub(r'\s+', ' ', s)
    while len(s) >= 2 and s[0] == s[-1] and s[0] in '"\'`':
        s = s[1:-1].strip()
    s = s.rstrip('.!').strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in '"\'`':
        s = s[1:-1].strip()
    return s


# ---------------------------------------------------------------- JSON schema subset

def validate_schema(schema, where='schema'):
    """Reject schemas that use keywords outside the supported subset."""
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise ChecksError(f'{where}: schema must be an object or a boolean')
    unknown = sorted(set(schema) - set(SCHEMA_KEYWORDS))
    if unknown:
        raise ChecksError(f'{where}: unsupported schema keyword(s) {unknown}')
    if 'type' in schema:
        t = schema['type']
        ts = [t] if isinstance(t, str) else t
        if not isinstance(ts, list) or not ts or any(x not in JSON_TYPES for x in ts):
            raise ChecksError(f'{where}.type: expected one of {JSON_TYPES} or a list of them')
    if 'properties' in schema:
        if not isinstance(schema['properties'], dict):
            raise ChecksError(f'{where}.properties: must be an object')
        for key, sub in schema['properties'].items():
            validate_schema(sub, f'{where}.properties.{key}')
    if 'required' in schema:
        req = schema['required']
        if not isinstance(req, list) or any(not isinstance(x, str) for x in req):
            raise ChecksError(f'{where}.required: must be a list of strings')
    if 'additionalProperties' in schema:
        ap = schema['additionalProperties']
        if not isinstance(ap, bool):
            validate_schema(ap, f'{where}.additionalProperties')
    if 'items' in schema:
        validate_schema(schema['items'], f'{where}.items')
    if 'enum' in schema:
        if not isinstance(schema['enum'], list) or not schema['enum']:
            raise ChecksError(f'{where}.enum: must be a non-empty list')
    for key in ('minimum', 'maximum'):
        if key in schema:
            v = schema[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ChecksError(f'{where}.{key}: must be a number')
    for key in ('minLength', 'maxLength', 'minItems', 'maxItems'):
        if key in schema:
            v = schema[key]
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ChecksError(f'{where}.{key}: must be a non-negative integer')
    if 'pattern' in schema:
        if not isinstance(schema['pattern'], str):
            raise ChecksError(f'{where}.pattern: must be a string')
        try:
            re.compile(schema['pattern'])
        except re.error as exc:
            raise ChecksError(f'{where}.pattern: invalid regex ({exc})') from None


def _type_matches(value, name):
    if name == 'object':
        return isinstance(value, dict)
    if name == 'array':
        return isinstance(value, list)
    if name == 'string':
        return isinstance(value, str)
    if name == 'boolean':
        return isinstance(value, bool)
    if name == 'null':
        return value is None
    if name == 'integer':
        return isinstance(value, int) and not isinstance(value, bool)
    if name == 'number':
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value))
    return False


def validate_instance(value, schema, where='$'):
    """Validate a JSON value against the supported schema subset -> [errors]."""
    if schema is True:
        return []
    if schema is False:
        return [f'{where}: schema is false']
    errors = []
    if 'type' in schema:
        t = schema['type']
        ts = [t] if isinstance(t, str) else t
        if not any(_type_matches(value, name) for name in ts):
            return [f'{where}: expected type {t!r}, got {type(value).__name__}']
    if 'enum' in schema and not any(ast_equal(value, e) for e in schema['enum']):
        errors.append(f'{where}: value not in enum {schema["enum"]!r}')
    if 'const' in schema and not ast_equal(value, schema['const']):
        errors.append(f'{where}: value != const {schema["const"]!r}')
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if 'minimum' in schema and value < schema['minimum']:
            errors.append(f'{where}: {value} < minimum {schema["minimum"]}')
        if 'maximum' in schema and value > schema['maximum']:
            errors.append(f'{where}: {value} > maximum {schema["maximum"]}')
    if isinstance(value, str):
        if 'minLength' in schema and len(value) < schema['minLength']:
            errors.append(f'{where}: length {len(value)} < minLength {schema["minLength"]}')
        if 'maxLength' in schema and len(value) > schema['maxLength']:
            errors.append(f'{where}: length {len(value)} > maxLength {schema["maxLength"]}')
        if 'pattern' in schema and not re.search(schema['pattern'], value):
            errors.append(f'{where}: {value[:40]!r} does not match {schema["pattern"]!r}')
    if isinstance(value, list):
        if 'minItems' in schema and len(value) < schema['minItems']:
            errors.append(f'{where}: {len(value)} items < minItems {schema["minItems"]}')
        if 'maxItems' in schema and len(value) > schema['maxItems']:
            errors.append(f'{where}: {len(value)} items > maxItems {schema["maxItems"]}')
        if 'items' in schema:
            for i, item in enumerate(value):
                errors.extend(validate_instance(item, schema['items'], f'{where}[{i}]'))
    if isinstance(value, dict):
        props = schema.get('properties', {})
        for key in schema.get('required', []):
            if key not in value:
                errors.append(f'{where}: missing required property {key!r}')
        for key, item in value.items():
            if key in props:
                errors.extend(validate_instance(item, props[key], f'{where}.{key}'))
            elif schema.get('additionalProperties', True) is False:
                errors.append(f'{where}: unexpected property {key!r}')
            elif isinstance(schema.get('additionalProperties'), dict):
                errors.extend(validate_instance(item, schema['additionalProperties'], f'{where}.{key}'))
    return errors


# ---------------------------------------------------------------- JSON extraction

def extract_json(text):
    """Parse the output as one JSON value (raw, or inside a single ``` fence)."""
    if not isinstance(text, str):
        raise ChecksError('output text must be a string')
    s = text.strip()
    if s.startswith('```') and s.endswith('```') and s.count('```') == 2 and len(s) >= 6:
        inner = s[3:-3]
        if '\n' in inner:
            first, rest = inner.split('\n', 1)
            if re.fullmatch(r'[A-Za-z0-9_+-]*', first.strip()):
                inner = rest
        s = inner.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError as exc:
        raise ChecksError(f'output is not valid JSON ({exc})') from None


# ---------------------------------------------------------------- tool calls

_THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)
_TOOL_CALL_RE = re.compile(r'<tool_call>\s*<function=([^>\n]+)>\s*\n(.*?)</function>\s*</tool_call>',
                           re.DOTALL)
_PARAM_RE = re.compile(r'<parameter=([^>\n]+)>\n(.*?)\n</parameter>', re.DOTALL)
_NUMBER_RE = re.compile(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?')


def _parse_arg_value(raw):
    s = raw.strip()
    if s.startswith(('{', '[', '"')):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return raw
    if s in ('true', 'false', 'null'):
        return json.loads(s)
    if _NUMBER_RE.fullmatch(s):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return raw
    return raw


def parse_tool_calls(text):
    """LFM3 tool-call syntax -> ([{'name','arguments'}], leftover text).

    Reasoning before the answer is dropped first, same rule as
    outcomes.answer_text: everything up to the last </think> marker."""
    if not isinstance(text, str):
        raise ChecksError('output text must be a string')
    body = text.rsplit('</think>', 1)[1] if '</think>' in text else text
    body = _THINK_RE.sub('', body)
    calls = []
    for m in _TOOL_CALL_RE.finditer(body):
        name = m.group(1).strip()
        if not name:
            raise ChecksError('tool call with an empty function name')
        inner = m.group(2)
        args = {}
        for pm in _PARAM_RE.finditer(inner):
            arg = pm.group(1).strip()
            if arg in args:
                raise ChecksError(f'duplicate tool argument {arg!r}')
            args[arg] = _parse_arg_value(pm.group(2))
        leftover_inner = _PARAM_RE.sub('', inner).strip()
        if leftover_inner:
            raise ChecksError(f'unexpected text inside a tool call: {leftover_inner[:60]!r}')
        calls.append({'name': name, 'arguments': args})
    leftover = _TOOL_CALL_RE.sub('', body).strip()
    return calls, leftover


# ---------------------------------------------------------------- specs

def _check_keys(spec, allowed, kind):
    unknown = sorted(set(spec) - set(allowed))
    if unknown:
        raise ChecksError(f'{kind}: unknown field(s) {unknown}')


def validate_spec(spec):
    """Validate and normalize a check spec. Raises ChecksError."""
    if not isinstance(spec, dict):
        raise ChecksError('check spec must be an object')
    kind = spec.get('type')
    if kind not in CHECK_TYPES:
        raise ChecksError(f'unknown check type {kind!r}; expected one of {CHECK_TYPES}')
    if kind == 'exact':
        _check_keys(spec, ('type', 'answer', 'accept'), kind)
        if not isinstance(spec.get('answer'), str) or not spec['answer'].strip():
            raise ChecksError('exact: answer must be a non-empty string')
        accept = spec.get('accept', [])
        if not isinstance(accept, list) or any(not isinstance(a, str) for a in accept):
            raise ChecksError('exact: accept must be a list of strings')
        return {'type': 'exact', 'answer': spec['answer'], 'accept': list(accept)}
    if kind == 'regex':
        _check_keys(spec, ('type', 'pattern', 'flags', 'fullmatch'), kind)
        pattern = spec.get('pattern')
        if not isinstance(pattern, str) or not pattern:
            raise ChecksError('regex: pattern must be a non-empty string')
        flags = spec.get('flags', '')
        if not isinstance(flags, str) or any(c not in 'ims' for c in flags):
            raise ChecksError("regex: flags must be a subset of 'ims'")
        fullmatch = spec.get('fullmatch', False)
        if not isinstance(fullmatch, bool):
            raise ChecksError('regex: fullmatch must be a boolean')
        try:
            re.compile(pattern, _re_flags(flags))
        except re.error as exc:
            raise ChecksError(f'regex: invalid pattern ({exc})') from None
        return {'type': 'regex', 'pattern': pattern, 'flags': flags, 'fullmatch': fullmatch}
    if kind == 'json_schema':
        _check_keys(spec, ('type', 'schema'), kind)
        if 'schema' not in spec:
            raise ChecksError('json_schema: missing schema')
        validate_schema(spec['schema'])
        return {'type': 'json_schema', 'schema': spec['schema']}
    if kind == 'tool_call':
        _check_keys(spec, ('type', 'name', 'arguments'), kind)
        if not isinstance(spec.get('name'), str) or not spec['name'].strip():
            raise ChecksError('tool_call: name must be a non-empty string')
        args = spec.get('arguments', {})
        if not isinstance(args, dict):
            raise ChecksError('tool_call: arguments must be an object')
        return {'type': 'tool_call', 'name': spec['name'], 'arguments': args}
    # unit_test
    _check_keys(spec, ('type', 'command', 'timeout_s'), kind)
    command = spec.get('command')
    if (not isinstance(command, list) or not command
            or any(not isinstance(c, str) or not c for c in command)):
        raise ChecksError('unit_test: command must be a non-empty list of strings')
    timeout_s = spec.get('timeout_s', DEFAULT_UNIT_TEST_TIMEOUT_S)
    if (not isinstance(timeout_s, int) or isinstance(timeout_s, bool)
            or not 1 <= timeout_s <= MAX_UNIT_TEST_TIMEOUT_S):
        raise ChecksError(f'unit_test: timeout_s must be an integer in 1..{MAX_UNIT_TEST_TIMEOUT_S}')
    return {'type': 'unit_test', 'command': list(command), 'timeout_s': timeout_s}


def _re_flags(flags):
    value = 0
    if 'i' in flags:
        value |= re.IGNORECASE
    if 'm' in flags:
        value |= re.MULTILINE
    if 's' in flags:
        value |= re.DOTALL
    return value


# ---------------------------------------------------------------- evaluation

def run_unit_test(command, text, timeout_s):
    """Run the user's command with the output on stdin. Exit 0 = pass."""
    try:
        res = subprocess.run(list(command), input=text, capture_output=True, text=True,
                             timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {'passed': False, 'reason': f'unit test timed out after {timeout_s}s',
                'returncode': None}
    except OSError as exc:
        raise ChecksError(f'cannot run unit test command: {exc}') from None
    if res.returncode == 0:
        return {'passed': True, 'reason': 'unit test passed', 'returncode': 0}
    detail = (res.stderr or res.stdout or '').strip().splitlines()
    tail = detail[-1][:160] if detail else ''
    return {'passed': False, 'reason': f'unit test exited {res.returncode}: {tail}',
            'returncode': res.returncode}


def evaluate(spec, text, *, run_command=None):
    """Evaluate one check spec against generated output -> {'type','passed','reason',...}."""
    spec = validate_spec(spec)
    if not isinstance(text, str):
        raise ChecksError('output text must be a string')
    kind = spec['type']
    if kind == 'exact':
        got = normalize_answer(text)
        accepted = [spec['answer']] + spec['accept']
        ok = any(got == normalize_answer(a) for a in accepted)
        reason = 'exact match' if ok else f'normalized answer {got[:80]!r} not accepted'
        return {'type': kind, 'passed': ok, 'reason': reason, 'value': got[:200]}
    if kind == 'regex':
        pattern = re.compile(spec['pattern'], _re_flags(spec['flags']))
        subject = text.strip()
        m = pattern.fullmatch(subject) if spec['fullmatch'] else pattern.search(text)
        ok = m is not None
        reason = 'regex matched' if ok else f'pattern {spec["pattern"]!r} did not match'
        return {'type': kind, 'passed': ok, 'reason': reason}
    if kind == 'json_schema':
        try:
            value = extract_json(text)
        except ChecksError as exc:
            return {'type': kind, 'passed': False, 'reason': str(exc)}
        errors = validate_instance(value, spec['schema'])
        ok = not errors
        reason = 'schema valid' if ok else '; '.join(errors[:5])
        return {'type': kind, 'passed': ok, 'reason': reason, 'errors': errors[:20]}
    if kind == 'tool_call':
        try:
            calls, leftover = parse_tool_calls(text)
        except ChecksError as exc:
            return {'type': kind, 'passed': False, 'reason': str(exc)}
        if leftover:
            return {'type': kind, 'passed': False,
                    'reason': f'text outside tool calls: {leftover[:80]!r}'}
        if len(calls) != 1:
            return {'type': kind, 'passed': False,
                    'reason': f'{len(calls)} tool calls, expected exactly 1'}
        call = calls[0]
        if call['name'] != spec['name']:
            return {'type': kind, 'passed': False,
                    'reason': f'tool name {call["name"]!r} != {spec["name"]!r}', 'call': call}
        if not ast_equal(call['arguments'], spec['arguments']):
            got = json.dumps(call['arguments'], sort_keys=True, ensure_ascii=False)
            want = json.dumps(spec['arguments'], sort_keys=True, ensure_ascii=False)
            return {'type': kind, 'passed': False,
                    'reason': f'arguments {got[:160]} != {want[:160]}', 'call': call}
        return {'type': kind, 'passed': True, 'reason': 'tool call matched', 'call': call}
    runner = run_command or run_unit_test
    res = runner(spec['command'], text, spec['timeout_s'])
    if not isinstance(res, dict) or 'passed' not in res:
        raise ChecksError('unit test runner returned a malformed result')
    return {'type': kind, 'passed': bool(res['passed']), 'reason': str(res.get('reason', '')),
            'returncode': res.get('returncode')}

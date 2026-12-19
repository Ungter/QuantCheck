"""Tests for quantcheck.checks: every outcome check type (no model, no GPU).

    python -m unittest discover -s test -p "test_*.py"
"""
import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import checks  # noqa: E402

PY = sys.executable


class TestNormalizeAndAst(unittest.TestCase):
    def test_normalize_answer(self):
        self.assertEqual(checks.normalize_answer('  Paris. '), 'paris')
        self.assertEqual(checks.normalize_answer('"Tokyo"'), 'tokyo')
        self.assertEqual(checks.normalize_answer('`yes`!'), 'yes')
        self.assertEqual(checks.normalize_answer('New   York'), 'new york')
        self.assertEqual(checks.normalize_answer('H2O'), 'h2o')
        with self.assertRaises(checks.ChecksError):
            checks.normalize_answer(None)

    def test_ast_equal(self):
        self.assertTrue(checks.ast_equal({'a': 1, 'b': [1, 2]}, {'b': [1, 2], 'a': 1}))
        self.assertTrue(checks.ast_equal(3, 3.0))
        self.assertFalse(checks.ast_equal(True, 1))
        self.assertFalse(checks.ast_equal([1, 2], [1, 2, 3]))
        self.assertFalse(checks.ast_equal({'a': 1}, {'a': 1, 'b': 2}))
        self.assertFalse(checks.ast_equal('1', 1))


class TestExact(unittest.TestCase):
    def test_pass_and_normalized_pass(self):
        spec = {'type': 'exact', 'answer': 'Paris'}
        self.assertTrue(checks.evaluate(spec, 'Paris')['passed'])
        self.assertTrue(checks.evaluate(spec, '  paris.\n')['passed'])
        self.assertTrue(checks.evaluate(spec, '"PARIS"')['passed'])

    def test_fail(self):
        res = checks.evaluate({'type': 'exact', 'answer': 'Paris'}, 'London')
        self.assertFalse(res['passed'])
        self.assertIn('london', res['reason'])

    def test_accept_aliases(self):
        spec = {'type': 'exact', 'answer': 'Autumn', 'accept': ['fall']}
        self.assertTrue(checks.evaluate(spec, 'Fall')['passed'])

    def test_bad_spec(self):
        for bad in ({'type': 'exact'}, {'type': 'exact', 'answer': ''},
                    {'type': 'exact', 'answer': 'x', 'accept': 'y'},
                    {'type': 'exact', 'answer': 'x', 'extra': 1}):
            with self.assertRaises(checks.ChecksError):
                checks.validate_spec(bad)


class TestRegex(unittest.TestCase):
    def test_search_and_fullmatch(self):
        spec = {'type': 'regex', 'pattern': r'\b42\b'}
        self.assertTrue(checks.evaluate(spec, 'the answer is 42.')['passed'])
        self.assertFalse(checks.evaluate(spec, 'the answer is 420.')['passed'])
        full = {'type': 'regex', 'pattern': r'[0-9]+', 'fullmatch': True}
        self.assertTrue(checks.evaluate(full, ' 123 ')['passed'])
        self.assertFalse(checks.evaluate(full, '123abc')['passed'])

    def test_flags(self):
        spec = {'type': 'regex', 'pattern': 'paris', 'flags': 'i'}
        self.assertTrue(checks.evaluate(spec, 'PARIS')['passed'])

    def test_bad_spec(self):
        for bad in ({'type': 'regex'}, {'type': 'regex', 'pattern': '('},
                    {'type': 'regex', 'pattern': 'x', 'flags': 'q'}):
            with self.assertRaises(checks.ChecksError):
                checks.validate_spec(bad)


class TestJsonSchema(unittest.TestCase):
    SCHEMA = {
        'type': 'object',
        'properties': {
            'name': {'type': 'string', 'minLength': 1},
            'age': {'type': 'integer', 'minimum': 0, 'maximum': 150},
            'tags': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1},
            'status': {'type': 'string', 'enum': ['ok', 'bad']},
            'code': {'type': 'string', 'pattern': r'^[A-Z]{2}$'},
        },
        'required': ['name', 'age'],
        'additionalProperties': False,
    }

    def test_valid_object(self):
        text = '{"name": "Maria", "age": 34, "tags": ["a"], "status": "ok", "code": "AB"}'
        self.assertTrue(checks.evaluate({'type': 'json_schema', 'schema': self.SCHEMA}, text)['passed'])

    def test_fenced_json(self):
        text = '```json\n{"name": "A", "age": 1}\n```'
        self.assertTrue(checks.evaluate({'type': 'json_schema', 'schema': self.SCHEMA}, text)['passed'])

    def test_invalid_json_fails(self):
        res = checks.evaluate({'type': 'json_schema', 'schema': self.SCHEMA}, 'not json')
        self.assertFalse(res['passed'])
        self.assertIn('not valid JSON', res['reason'])

    def test_violations(self):
        cases = [
            ('{"name": "A"}', 'missing required property'),
            ('{"name": "A", "age": "x"}', 'expected type'),
            ('{"name": "A", "age": true}', 'expected type'),
            ('{"name": "A", "age": 1, "extra": 1}', 'unexpected property'),
            ('{"name": "A", "age": 1, "status": "meh"}', 'not in enum'),
            ('{"name": "A", "age": 1, "tags": []}', 'minItems'),
            ('{"name": "A", "age": 200}', 'maximum'),
            ('{"name": "A", "age": 1, "code": "abc"}', 'does not match'),
            ('{"name": "", "age": 1}', 'minLength'),
        ]
        for text, needle in cases:
            with self.subTest(text=text):
                res = checks.evaluate({'type': 'json_schema', 'schema': self.SCHEMA}, text)
                self.assertFalse(res['passed'])
                self.assertIn(needle, res['reason'])

    def test_nested_schema_and_items(self):
        schema = {'type': 'object',
                  'properties': {'items': {'type': 'array', 'items': {
                      'type': 'object', 'properties': {'n': {'type': 'integer'}},
                      'required': ['n'], 'additionalProperties': False}}},
                  'required': ['items']}
        good = '{"items": [{"n": 1}, {"n": 2}]}'
        bad = '{"items": [{"n": 1}, {"n": "x"}]}'
        self.assertTrue(checks.evaluate({'type': 'json_schema', 'schema': schema}, good)['passed'])
        self.assertFalse(checks.evaluate({'type': 'json_schema', 'schema': schema}, bad)['passed'])

    def test_unsupported_keyword_rejected_at_validate(self):
        with self.assertRaises(checks.ChecksError):
            checks.validate_spec({'type': 'json_schema', 'schema': {
                'type': 'object', 'anyOf': [{'type': 'object'}]}})
        with self.assertRaises(checks.ChecksError):
            checks.validate_spec({'type': 'json_schema', 'schema': {'type': 'nope'}})

    def test_type_list_and_const(self):
        schema = {'type': ['string', 'null']}
        self.assertTrue(checks.evaluate({'type': 'json_schema', 'schema': schema}, 'null')['passed'])
        self.assertTrue(checks.evaluate({'type': 'json_schema', 'schema': schema}, '"x"')['passed'])
        self.assertFalse(checks.evaluate({'type': 'json_schema', 'schema': schema}, '3')['passed'])
        schema2 = {'const': {'a': 1}}
        self.assertTrue(checks.evaluate({'type': 'json_schema', 'schema': schema2},
                                        '{"a": 1}')['passed'])


class TestToolCalls(unittest.TestCase):
    def call(self, name='get_weather', params=(('city', 'Tokyo'), ('unit', 'celsius'))):
        body = ''.join(f'<parameter={k}>\n{v}\n</parameter>\n' for k, v in params)
        return f'<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>'

    def test_parse_and_match(self):
        spec = {'type': 'tool_call', 'name': 'get_weather',
                'arguments': {'unit': 'celsius', 'city': 'Tokyo'}}
        res = checks.evaluate(spec, self.call())
        self.assertTrue(res['passed'], res)
        self.assertEqual(res['call']['arguments'], {'city': 'Tokyo', 'unit': 'celsius'})

    def test_values_are_parsed_as_json(self):
        text = self.call('convert', (('amount', '100'), ('flag', 'true'), ('opts', '{"a": [1, 2]}')))
        calls, leftover = checks.parse_tool_calls(text)
        self.assertEqual(leftover, '')
        self.assertEqual(calls[0]['arguments'],
                         {'amount': 100, 'flag': True, 'opts': {'a': [1, 2]}})

    def test_wrong_name_and_arguments(self):
        spec = {'type': 'tool_call', 'name': 'get_weather', 'arguments': {'city': 'Tokyo'}}
        self.assertFalse(checks.evaluate(spec, self.call(name='set_alarm'))['passed'])
        res = checks.evaluate(spec, self.call(params=(('city', 'Osaka'),)))
        self.assertFalse(res['passed'])
        self.assertIn('arguments', res['reason'])

    def test_extra_text_and_multiple_calls(self):
        spec = {'type': 'tool_call', 'name': 'get_weather', 'arguments': {'city': 'Tokyo'}}
        res = checks.evaluate(spec, 'Sure! ' + self.call())
        self.assertFalse(res['passed'])
        self.assertIn('outside tool calls', res['reason'])
        res = checks.evaluate(spec, self.call() + '\n' + self.call())
        self.assertFalse(res['passed'])
        self.assertIn('2 tool calls', res['reason'])

    def test_thinking_block_is_ignored(self):
        spec = {'type': 'tool_call', 'name': 'get_weather',
                'arguments': {'city': 'Tokyo', 'unit': 'celsius'}}
        text = 'I should call get_weather for Tokyo.</think>' + self.call()
        self.assertTrue(checks.evaluate(spec, text)['passed'])

    def test_missing_argument_fails(self):
        spec = {'type': 'tool_call', 'name': 'get_weather',
                'arguments': {'city': 'Tokyo', 'unit': 'celsius'}}
        self.assertFalse(checks.evaluate(spec, self.call(params=(('city', 'Tokyo'),)))['passed'])

    def test_duplicate_parameter_raises(self):
        with self.assertRaises(checks.ChecksError):
            checks.parse_tool_calls(self.call(params=(('city', 'a'), ('city', 'b'))))

    def test_bad_spec(self):
        for bad in ({'type': 'tool_call'}, {'type': 'tool_call', 'name': 'x', 'arguments': []}):
            with self.assertRaises(checks.ChecksError):
                checks.validate_spec(bad)


class TestUnitTestHook(unittest.TestCase):
    def test_pass_and_fail_from_stdin(self):
        spec = {'type': 'unit_test', 'command': [PY, '-c', 'import sys; sys.exit(0 if "ok" in sys.stdin.read() else 1)']}
        self.assertTrue(checks.evaluate(spec, 'ok')['passed'])
        res = checks.evaluate(spec, 'nope')
        self.assertFalse(res['passed'])
        self.assertIn('exited 1', res['reason'])

    def test_timeout(self):
        spec = {'type': 'unit_test', 'command': [PY, '-c', 'import time; time.sleep(5)'], 'timeout_s': 1}
        t0 = time.monotonic()
        res = checks.evaluate(spec, 'x')
        self.assertFalse(res['passed'])
        self.assertIn('timed out', res['reason'])
        self.assertLess(time.monotonic() - t0, 4.0)

    def test_missing_executable_raises(self):
        spec = {'type': 'unit_test', 'command': ['no-such-program-qc']}
        with self.assertRaises(checks.ChecksError):
            checks.evaluate(spec, 'x')

    def test_injected_runner_is_used(self):
        seen = {}

        def runner(command, text, timeout_s):
            seen['cmd'] = command
            seen['text'] = text
            seen['timeout'] = timeout_s
            return {'passed': True, 'reason': 'fake pass'}

        spec = {'type': 'unit_test', 'command': ['x'], 'timeout_s': 3}
        res = checks.evaluate(spec, 'output', run_command=runner)
        self.assertTrue(res['passed'])
        self.assertEqual(seen, {'cmd': ['x'], 'text': 'output', 'timeout': 3})

    def test_bad_spec(self):
        for bad in ({'type': 'unit_test'}, {'type': 'unit_test', 'command': []},
                    {'type': 'unit_test', 'command': 'x'},
                    {'type': 'unit_test', 'command': ['x'], 'timeout_s': 0}):
            with self.assertRaises(checks.ChecksError):
                checks.validate_spec(bad)


class TestEvaluateGeneral(unittest.TestCase):
    def test_unknown_type_and_bad_text(self):
        with self.assertRaises(checks.ChecksError):
            checks.validate_spec({'type': 'nope'})
        with self.assertRaises(checks.ChecksError):
            checks.validate_spec('exact')
        with self.assertRaises(checks.ChecksError):
            checks.evaluate({'type': 'exact', 'answer': 'x'}, None)

    def test_evaluate_validates_spec(self):
        with self.assertRaises(checks.ChecksError):
            checks.evaluate({'type': 'exact'}, 'x')


if __name__ == '__main__':
    unittest.main()

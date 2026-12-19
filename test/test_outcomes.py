"""Tests for workloads, template rendering, gen-text parsing and outcome logic.

No model and no GPU: test/fake_qc_logits.py stands in for build/bin/qc_logits
and a hand-built minimal GGUF provides a real chat template.

    python -m unittest discover -s test -p "test_*.py"
"""
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import fake_qc_logits as fake  # noqa: E402
from quantcheck import checks, engine, outcomes, template, workloads  # noqa: E402

FAKE_BIN = [sys.executable, str(ROOT / 'test' / 'fake_qc_logits.py')]

MINI_TMPL = (
    "{{- bos_token -}}"
    "{%- for m in messages -%}"
    "{%- if m.role == 'system' -%}"
    "<|im_start|>system\n{{ m.content }}"
    "{%- if tools %}\n<tools>\n"
    "{%- for t in tools %}{{ (t.function if t.function is defined else t) | tojson }}\n{% endfor -%}"
    "</tools>{% endif -%}"
    "<|im_end|>\n"
    "{%- elif m.role == 'user' -%}"
    "<|im_start|>user\n{{ m.content }}<|im_end|>\n"
    "{%- elif m.role == 'assistant' -%}"
    "{% generation %}<|im_start|>assistant\n{{ m.content }}<|im_end|>\n{% endgeneration %}"
    "{%- else -%}"
    "<|im_start|>tool\n{{ m.content }}<|im_end|>\n"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "<|im_start|>assistant\n<think>{{ '</think>' if not enable_thinking else '' }}"
    "{%- endif -%}"
)


def write_mini_gguf(path, template, version=3):
    """A minimal valid GGUF with a chat template and a small token table."""
    def s(x):
        b = x.encode('utf-8')
        return struct.pack('<Q', len(b)) + b

    tokens = ['<pad>', '<|im_end|>', '<|startoftext|>']
    kvs = [
        ('general.architecture', 4, struct.pack('<I', 1)),
        ('tokenizer.chat_template', 8, s(template)),
        ('tokenizer.ggml.tokens', 9, struct.pack('<IQ', 8, len(tokens)) + b''.join(s(t) for t in tokens)),
        ('tokenizer.ggml.bos_token_id', 4, struct.pack('<I', 2)),
        ('tokenizer.ggml.eos_token_id', 4, struct.pack('<I', 1)),
    ]
    out = struct.pack('<IIQQ', 0x46554747, version, 0, len(kvs))
    for key, vtype, val in kvs:
        out += s(key) + struct.pack('<I', vtype) + val
    Path(path).write_bytes(out)


def write_workload(path, cases):
    lines = [json.dumps(c, ensure_ascii=False) for c in cases]
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def make_case(cid, user_text, check=None, tools=None, max_tokens=4):
    case = {'id': cid, 'max_tokens': max_tokens,
            'messages': [{'role': 'system', 'content': 'sys'},
                         {'role': 'user', 'content': user_text}]}
    if tools:
        case['tools'] = tools
    case['check'] = check or {'type': 'exact', 'answer': 'zzz'}
    return case


class TmpDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='qc-outcomes-')
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def run_fault(self, fault):
        os.environ['FAKE_QC_FAULT'] = fault
        self.addCleanup(os.environ.pop, 'FAKE_QC_FAULT', None)


class TestGgufMeta(unittest.TestCase):
    def test_read_metadata_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'mini.gguf'
            write_mini_gguf(p, MINI_TMPL)
            meta = template.gguf_meta.read_metadata(
                p, ['tokenizer.chat_template', 'tokenizer.ggml.tokens',
                    'tokenizer.ggml.bos_token_id'])
        self.assertEqual(meta['tokenizer.chat_template'], MINI_TMPL)
        self.assertEqual(meta['tokenizer.ggml.bos_token_id'], 2)
        self.assertEqual(meta['tokenizer.ggml.tokens'][1], '<|im_end|>')

    def test_bad_magic_and_missing_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad.gguf'
            p.write_bytes(b'NOTGGUF0000')
            with self.assertRaises(template.gguf_meta.GgufError):
                template.gguf_meta.read_metadata(p, ['tokenizer.chat_template'])
            p2 = Path(tmp) / 'trunc.gguf'
            p2.write_bytes(struct.pack('<IIQQ', 0x46554747, 3, 0, 4) + b'\x00')
            with self.assertRaises(template.gguf_meta.GgufError):
                template.gguf_meta.read_metadata(p2, ['tokenizer.chat_template'])


class TestTemplate(TmpDir):
    def setUp(self):
        super().setUp()
        self.gguf = self.dir / 'mini.gguf'
        write_mini_gguf(self.gguf, MINI_TMPL)
        self.info = template.load_chat_template(self.gguf)

    def test_load_chat_template(self):
        self.assertEqual(self.info['bosToken'], '<|startoftext|>')
        self.assertEqual(self.info['eosToken'], '<|im_end|>')
        self.assertEqual(self.info['template'], MINI_TMPL)
        self.assertEqual(self.info['modelPath'].replace('\\', '/'),
                         str(self.gguf).replace('\\', '/'))

    def test_render_messages_tools_and_thinking(self):
        tools = [{'type': 'function', 'function': {'name': 'get_weather',
                                                   'parameters': {'type': 'object'}}}]
        out = template.render_chat(MINI_TMPL, [{'role': 'system', 'content': 'sys'},
                                                {'role': 'user', 'content': 'hi'}],
                                   tools, bos_token='<|startoftext|>', eos_token='<|im_end|>',
                                   enable_thinking=False)
        self.assertTrue(out.startswith('<|startoftext|><|im_start|>system\nsys<tools>'))
        self.assertIn('\n</tools><|im_end|>', out)
        self.assertIn('"name": "get_weather"', out)
        self.assertTrue(out.endswith('<|im_start|>assistant\n<think></think>'))
        on = template.render_chat(MINI_TMPL, [{'role': 'user', 'content': 'hi'}],
                                  bos_token='<|startoftext|>', enable_thinking=True)
        self.assertTrue(on.endswith('<|im_start|>assistant\n<think>'))

    def test_render_generation_block_and_roles(self):
        out = template.render_chat(MINI_TMPL, [{'role': 'assistant', 'content': 'prior'},
                                                {'role': 'tool', 'content': 'result'},
                                                {'role': 'user', 'content': 'hi'}],
                                   bos_token='<|startoftext|>')
        self.assertIn('<|im_start|>assistant\nprior<|im_end|>', out)
        self.assertIn('<|im_start|>tool\nresult<|im_end|>', out)

    def test_render_errors(self):
        with self.assertRaises(template.TemplateError):
            template.render_chat('', [{'role': 'user', 'content': 'x'}])
        with self.assertRaises(template.TemplateError):
            template.render_chat(MINI_TMPL, [])
        with self.assertRaises(template.TemplateError):
            template.render_chat(MINI_TMPL, [{'role': 'nope', 'content': 'x'}])
        with self.assertRaises(template.TemplateError):
            template.render_chat(MINI_TMPL, [{'role': 'user', 'content': 1}])
        bad = '{{ messages[0].role | no_such_filter }}'
        with self.assertRaises(template.TemplateError):
            template.render_chat(bad, [{'role': 'user', 'content': 'x'}])
        raiser = '{{ raise_exception("boom") }}'
        with self.assertRaises(template.TemplateError):
            template.render_chat(raiser, [{'role': 'user', 'content': 'x'}])

    def test_render_case(self):
        kind, text = template.render_case(self.info,
                                           {'prompt': 'raw text', 'id': 'r'})
        self.assertEqual((kind, text), ('raw', 'raw text'))
        kind, text = template.render_case(self.info, make_case('c', 'hi'))
        self.assertEqual(kind, 'chat')
        self.assertTrue(text.startswith('<|startoftext|>'))
        with self.assertRaises(template.TemplateError):
            template.render_case(self.info, {'id': 'x'})


class TestWorkloads(TmpDir):
    def base_case(self):
        return make_case('c1', 'hi', {'type': 'exact', 'answer': 'hello'})

    def test_load_ok_and_hash_stable(self):
        p = write_workload(self.dir / 'w.jsonl', [self.base_case(), make_case('c2', 'yo')])
        wl = workloads.load_workload(p)
        self.assertEqual(wl['caseCount'], 2)
        self.assertEqual(wl['sha256'], workloads.workload_sha256(wl['cases']))
        again = workloads.load_workload(p)
        self.assertEqual(again['sha256'], wl['sha256'])

    def test_blank_lines_and_case_normalization(self):
        p = self.dir / 'w.jsonl'
        p.write_text('\n' + json.dumps(self.base_case()) + '\n\n', encoding='utf-8')
        wl = workloads.load_workload(p)
        self.assertEqual(wl['caseCount'], 1)
        self.assertEqual(wl['cases'][0]['max_tokens'], 4)

    def test_failures_name_the_line(self):
        cases = [
            ('not json', 'invalid JSON'),
            (json.dumps({'id': 'x', 'messages': [], 'max_tokens': 4, 'check': {}}), 'non-empty list'),
            (json.dumps({'id': 'x', 'max_tokens': 4, 'check': {}}), 'exactly one'),
            (json.dumps({'id': 'x', 'messages': [{'role': 'user', 'content': 'a'}],
                         'prompt': 'b', 'max_tokens': 4, 'check': {}}), 'exactly one'),
            (json.dumps({'id': 'x', 'prompt': 'p', 'tools': [], 'max_tokens': 4, 'check': {}}), 'tools require'),
            (json.dumps({'id': 'x', 'prompt': 'p', 'max_tokens': 4}), 'missing check'),
            (json.dumps({'id': 'x', 'prompt': 'p', 'max_tokens': 0, 'check': {}}), 'max_tokens'),
            (json.dumps({'id': 'x', 'prompt': 'p', 'max_tokens': 4, 'check': {'type': 'nope'}}), 'unknown check'),
            (json.dumps({'id': 'x', 'prompt': 'p', 'max_tokens': 4, 'check': {}, 'extra': 1}), 'unknown field'),
            (json.dumps({'id': 'x', 'messages': [{'role': 'dev', 'content': 'a'}], 'max_tokens': 4,
                         'check': {}}), 'not in'),
        ]
        for i, (line, needle) in enumerate(cases, start=1):
            p = self.dir / f'w{i}.jsonl'
            p.write_text(line + '\n', encoding='utf-8')
            with self.subTest(case=i):
                with self.assertRaises(workloads.WorkloadError) as ctx:
                    workloads.load_workload(p)
                self.assertIn(f'w{i}.jsonl:1', str(ctx.exception))
                self.assertIn(needle, str(ctx.exception))

    def test_duplicate_ids_and_empty_file(self):
        p = write_workload(self.dir / 'w.jsonl', [self.base_case(), self.base_case()])
        with self.assertRaises(workloads.WorkloadError) as ctx:
            workloads.load_workload(p)
        self.assertIn('duplicate case ids', str(ctx.exception))
        empty = self.dir / 'empty.jsonl'
        empty.write_text('\n\n', encoding='utf-8')
        with self.assertRaises(workloads.WorkloadError):
            workloads.load_workload(empty)

    def test_tools_validation(self):
        case = make_case('c', 'hi', tools=[{'type': 'function', 'function': {'name': 'a'}},
                                           {'function': {'name': 'a'}}])
        p = write_workload(self.dir / 'w.jsonl', [case])
        with self.assertRaises(workloads.WorkloadError) as ctx:
            workloads.load_workload(p)
        self.assertIn('duplicate tool names', str(ctx.exception))

    def test_missing_file(self):
        with self.assertRaises(workloads.WorkloadError):
            workloads.load_workload(self.dir / 'nope.jsonl')


class TestGenTextParsing(TmpDir):
    def _jsonl(self, lines):
        p = self.dir / 'g.jsonl'
        p.write_text('\n'.join(json.dumps(x) for x in lines) + '\n', encoding='utf-8')
        return p.read_text(encoding='utf-8')

    def _base(self, with_gen_text=True):
        lines = [
            {'type': 'header', 'tool': 'qc_logits/1', 'mode': 'gen', 'model': 'm', 'k': 4,
             'chat': False, 'threads': 8, 'threads_batch': 8, 'n_ctx': 1024, 'n_vocab': 64,
             'backend': 'CPU', 'n_gpu_layers': 0, 'device': '-'},
            {'type': 'prompt', 'index': 0, 'id': 'a', 'n_prompt': 2, 'n_positions': 2,
             'chat': False, 'prompt_ids': [1, 2]},
        ]
        for pos, tok in enumerate((5, 6)):
            lines.append({'type': 'pos', 'prompt': 0, 'pos': pos, 'token': tok, 'lse': 3.0,
                          'margin': 1.0, 'topk_ids': [tok, 9], 'topk_logprobs': [-2.0, -3.0]})
        if with_gen_text:
            lines.append({'type': 'gen_text', 'prompt': 0, 'tokens': 2, 'text': 'hi'})
        lines.append({'type': 'end', 'prompts': 1, 'positions': 2})
        return lines

    def test_gen_text_collected(self):
        parsed = engine.parse_jsonl(self._jsonl(self._base()))
        self.assertEqual(parsed['texts'], {0: 'hi'})

    def test_gen_text_missing_is_allowed(self):
        parsed = engine.parse_jsonl(self._jsonl(self._base(with_gen_text=False)))
        self.assertEqual(parsed['texts'], {})

    def test_gen_text_faults(self):
        bad = [
            ('tokens mismatch', [{'type': 'gen_text', 'prompt': 0, 'tokens': 3, 'text': 'x'}]),
            ('duplicate', [{'type': 'gen_text', 'prompt': 0, 'tokens': 2, 'text': 'x'},
                           {'type': 'gen_text', 'prompt': 0, 'tokens': 2, 'text': 'y'}]),
            ('pos after gen_text', [{'type': 'gen_text', 'prompt': 0, 'tokens': 2, 'text': 'x'},
                                    {'type': 'pos', 'prompt': 0, 'pos': 1, 'token': 6,
                                     'lse': 3.0, 'margin': 1.0, 'topk_ids': [6, 9],
                                     'topk_logprobs': [-0.1, -1.0]}]),
        ]
        for name, extra in bad:
            with self.subTest(name=name):
                lines = self._base()[:-1] + extra + [self._base()[-1]]
                with self.assertRaises(engine.EngineError):
                    engine.parse_jsonl(self._jsonl(lines))


class TestDivergenceAndClassification(unittest.TestCase):
    def test_first_divergence(self):
        same = outcomes.first_divergence([1, 2, 3], [1, 2, 3])
        self.assertEqual(same, {'position': None, 'kind': 'identical', 'refToken': None,
                                'quantToken': None})
        tok = outcomes.first_divergence([1, 2, 3], [1, 9, 3])
        self.assertEqual((tok['position'], tok['kind'], tok['refToken'], tok['quantToken']),
                         (1, 'token', 2, 9))
        ln = outcomes.first_divergence([1, 2], [1, 2, 3])
        self.assertEqual((ln['position'], ln['kind']), (2, 'length'))
        self.assertEqual(outcomes.first_divergence([5], [9])['position'], 0)
        with self.assertRaises(outcomes.OutcomesError):
            outcomes.first_divergence([True], [1])
        with self.assertRaises(outcomes.OutcomesError):
            outcomes.first_divergence('no', 'list')

    def test_classify_outcome(self):
        self.assertEqual(outcomes.classify_outcome(True, True), 'unchanged_pass')
        self.assertEqual(outcomes.classify_outcome(False, False), 'unchanged_fail')
        self.assertEqual(outcomes.classify_outcome(True, False), 'regression')
        self.assertEqual(outcomes.classify_outcome(False, True), 'improvement')
        with self.assertRaises(outcomes.OutcomesError):
            outcomes.classify_outcome(True, None)

    def test_answer_text(self):
        self.assertEqual(outcomes.answer_text('plain'), 'plain')
        self.assertEqual(outcomes.answer_text('reason</think>answer'), 'answer')
        self.assertEqual(outcomes.answer_text('a</think>b</think>c'), 'c')
        with self.assertRaises(outcomes.OutcomesError):
            outcomes.answer_text(None)


class TestGenerateAndCompare(TmpDir):
    def setUp(self):
        super().setUp()
        self.gguf = self.dir / 'mini.gguf'
        write_mini_gguf(self.gguf, MINI_TMPL)
        self.info = template.load_chat_template(self.gguf)
        self.cases = [
            make_case('chat1', 'hi', {'type': 'exact', 'answer': 'ab'}),
            make_case('chat2', 'yo', {'type': 'regex', 'pattern': 'a+'}),
            {'id': 'raw1', 'prompt': 'prefix', 'max_tokens': 3,
             'check': {'type': 'exact', 'answer': 'x'}},
        ]
        self.prepared = outcomes.prepare_cases(self.info, self.cases)
        # dummy model files: qc_logits only gets a path, the fake never loads it
        for name in ('BF16.gguf', 'Q4_K_M.gguf'):
            (self.dir / name).write_bytes(b'fake model')
        # dummy model files: qc_logits only gets a path, the fake never loads it
        for name in ('BF16.gguf', 'Q4_K_M.gguf'):
            (self.dir / name).write_bytes(b'fake model')
        self.bf16 = str(self.dir / 'BF16.gguf')
        self.q4 = str(self.dir / 'Q4_K_M.gguf')
        for p in self.prepared:
            p['promptIds'] = fake.tokenize(p['promptText'], fake.DEFAULT_VOCAB)

    def test_generate_and_compare_end_to_end(self):
        gen = outcomes.generate(self.bf16, self.prepared, self.dir / 'work',
                                binary=FAKE_BIN, k=8, threads=8, ngl=0)
        self.assertEqual([g['id'] for g in gen['cases']], ['chat1', 'chat2', 'raw1'])
        self.assertEqual(gen['cases'][2]['kind'], 'raw')
        for g in gen['cases']:
            self.assertTrue(g['tokens'])
            self.assertEqual(len(g['tokens']), g['nPositions'])
            self.assertEqual(g['text'], fake.fake_detokenize(g['tokens']))
        rows = outcomes.evaluate_cases(self.prepared, gen)
        self.assertEqual(len(rows), 3)
        cmp = outcomes.compare(self.prepared, gen, gen)
        self.assertEqual(cmp['summary']['outcomes']['unchanged_pass'] +
                         cmp['summary']['outcomes']['unchanged_fail'], 3)
        self.assertEqual(cmp['summary']['outcomes']['regression'], 0)
        self.assertEqual(cmp['summary']['outcomes']['improvement'], 0)
        for row in cmp['cases']:
            self.assertEqual(row['firstDivergence'], {'position': None, 'kind': 'identical',
                                                      'refToken': None, 'quantToken': None})

    def test_compare_classifies_regressions_and_improvements(self):
        ref = outcomes.generate(self.bf16, self.prepared, self.dir / 'wref',
                                binary=FAKE_BIN, k=8, threads=8, ngl=0)
        # quant: same prompt ids, different generated tokens via FAKE_QC_NOISE
        os.environ['FAKE_QC_NOISE'] = '2.0'
        self.addCleanup(os.environ.pop, 'FAKE_QC_NOISE', None)
        quant = outcomes.generate(self.q4, self.prepared, self.dir / 'wq',
                                  binary=FAKE_BIN, k=8, threads=8, ngl=0)
        cmp = outcomes.compare(self.prepared, ref, quant)
        s = cmp['summary']
        self.assertEqual(s['cases'], 3)
        self.assertEqual(s['outcomes']['unchanged_pass'] + s['outcomes']['unchanged_fail'] +
                         s['outcomes']['regression'] + s['outcomes']['improvement'], 3)
        self.assertGreaterEqual(s['divergence']['diverged'], 1)
        for row in cmp['cases']:
            if row['class'] in ('regression', 'improvement'):
                self.assertIsNotNone(row['firstDivergence']['position'])
            self.assertIn('refTokens', row)

    def test_compare_rejects_tokenizer_mismatch(self):
        ref = outcomes.generate(self.bf16, self.prepared, self.dir / 'wref',
                                binary=FAKE_BIN, k=8, threads=8, ngl=0)
        bad = json.loads(json.dumps(ref))
        bad['cases'][0]['promptIds'] = [1] + bad['cases'][0]['promptIds'][1:]
        with self.assertRaises(outcomes.OutcomesError) as ctx:
            outcomes.compare(self.prepared, ref, bad)
        self.assertIn('tokenized the prompt differently', str(ctx.exception))

    def test_stop_eog_and_gen_text_faults(self):
        os.environ['FAKE_QC_EOG_STEP'] = '2'
        self.addCleanup(os.environ.pop, 'FAKE_QC_EOG_STEP', None)
        gen = outcomes.generate(self.bf16, self.prepared, self.dir / 'wstop',
                                binary=FAKE_BIN, k=8, threads=8, ngl=0)
        for g in gen['cases']:
            self.assertEqual(g['nPositions'], 3)
        self.run_fault('missing_gen_text')
        with self.assertRaises(outcomes.OutcomesError) as ctx:
            outcomes.generate(self.bf16, self.prepared, self.dir / 'wmiss',
                              binary=FAKE_BIN, k=8, threads=8, ngl=0)
        self.assertIn('gen_text line missing', str(ctx.exception))

    def test_stale_binary_header_fails(self):
        self.run_fault('stale_header')
        with self.assertRaises(outcomes.OutcomesError) as ctx:
            outcomes.generate(self.bf16, self.prepared, self.dir / 'wstale',
                              binary=FAKE_BIN, k=8, threads=8, ngl=0)
        self.assertIn('stop_eog', str(ctx.exception))

    def test_generate_missing_model_and_empty_cases(self):
        with self.assertRaises(outcomes.OutcomesError):
            outcomes.generate('no-such.gguf', self.prepared, self.dir / 'w')
        with self.assertRaises(outcomes.OutcomesError):
            outcomes.generate(self.bf16, [], self.dir / 'w', binary=FAKE_BIN)

    def test_unit_test_hook_flows_through_compare(self):
        def runner(command, text, timeout_s):
            return {'passed': command == ['ok'], 'reason': 'hook'}

        case = make_case('u', 'hi', {'type': 'unit_test', 'command': ['ok']})
        prepared = outcomes.prepare_cases(self.info, [case])
        gen = outcomes.generate(self.bf16, prepared, self.dir / 'wu',
                                binary=FAKE_BIN, k=8, threads=8, ngl=0)
        rows = outcomes.evaluate_cases(prepared, gen, run_command=runner)
        self.assertEqual(rows[0]['passed'], True)
        cmp = outcomes.compare(prepared, gen, gen, run_command=runner)
        self.assertEqual(cmp['summary']['outcomes']['unchanged_pass'], 1)


if __name__ == '__main__':
    unittest.main()

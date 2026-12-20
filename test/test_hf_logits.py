"""Tests for quantcheck/hf_logits.py: the Transformers/EXL3 engine speaking the
qc_logits JSONL protocol.

Offline: in-process fakes (synthetic torch tensors) cover the protocol,
validation and both runtimes; a tiny locally generated random Llama model
covers TransformersModel and the engine.run integration (skipped when
transformers/safetensors are missing). No downloads, no installs.

    python -m unittest discover -s test -p "test_*.py"
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import engine, hf_logits as hf  # noqa: E402

HAS_TORCH = hf.torch is not None
HAS_TRANSFORMERS = HAS_TORCH and all(
    __import__('importlib.util', fromlist=['find_spec']).find_spec(name)
    for name in ('transformers', 'safetensors'))
VOCAB = 16
K = 4


class FakeTokenizer:
    """Deterministic local tokenizer: chars -> 1..14, BOS 15, EOS 0."""

    chat_template = 'user: {{ message }}\nassistant:'
    eos_token_id = 0

    def __init__(self):
        self.encode_calls = []

    def encode(self, text, add_special_tokens=True):
        self.encode_calls.append((text, add_special_tokens))
        ids = [1 + (ord(c) % 14) for c in text]
        return ([15] if add_special_tokens else []) + ids

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(ord('a') + (i % 26)) for i in ids
                       if not (skip_special_tokens and i in (0, 15)))

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return f"<|user|>{messages[0]['content']}<|assistant|>"


class FakeModel:
    """Synthetic logits derived from the prefix sum; records every prefix."""

    version = 'fake-1'

    def __init__(self, vocab=VOCAB):
        self.vocab_size = vocab
        self.calls = []

    def logits_for(self, ids):
        base = sum(ids) % 5
        return hf.torch.tensor([float(((base + 3 * t) % 11) - 5) / 2.0
                                for t in range(self.vocab_size)])

    def next_logits(self, ids):
        self.calls.append(list(ids))
        return self.logits_for(ids)


@unittest.skipUnless(HAS_TORCH, 'torch not installed')
class TestAnalyzeRow(unittest.TestCase):
    def test_topk_lse_margin_and_tie_order(self):
        logits = hf.torch.tensor([0.0, 2.0, 2.0, -1.0, 0.5], dtype=hf.torch.float32)
        st = hf.analyze_row(logits, 3)
        x = logits.to(hf.torch.float64)
        lse = hf.torch.logsumexp(x, 0)
        self.assertAlmostEqual(st['lse'], float(lse), places=12)
        # ties break by ascending id: 1 then 2, then 4
        self.assertEqual(st['ids'], [1,2,4])
        self.assertEqual(st['top1'], 1)
        self.assertAlmostEqual(st['margin'], 0.0, places=12)
        self.assertEqual(st['lps'], [float(x[i] - lse) for i in st['ids']])

    def test_ref_logprob_and_rank(self):
        logits = hf.torch.tensor([1.0, 3.0, 3.0, 0.0])
        st = hf.analyze_row(logits, 2, ref=2)
        lse = float(hf.torch.logsumexp(logits.to(hf.torch.float64), 0))
        self.assertAlmostEqual(st['ref_lp'], 3.0 - lse, places=12)
        self.assertEqual(st['ref_rank'], 1)   # a tie is not strictly greater
        self.assertEqual(hf.analyze_row(logits, 2, ref=1)['ref_rank'], 1)
        self.assertEqual(hf.analyze_row(logits, 2, ref=0)['ref_rank'], 3)
        self.assertEqual(hf.analyze_row(logits, 2, ref=3)['ref_rank'], 4)

    def test_fail_closed(self):
        with self.assertRaises(hf.HfError) as ctx:
            hf.analyze_row(hf.torch.tensor([0.0, float('nan')]), 1)
        self.assertIn('non-finite logit at token 1', str(ctx.exception))
        with self.assertRaises(hf.HfError):
            hf.analyze_row(hf.torch.tensor([0.0, 1.0]), 3)
        with self.assertRaises(hf.HfError):
            hf.analyze_row(hf.torch.tensor([0.0]), 1)
        with self.assertRaises(hf.HfError):
            hf.analyze_row(hf.torch.tensor([0.0, 1.0]), 1, ref=5)


class TestRequests(unittest.TestCase):
    def test_parse_args(self):
        cfg = hf.parse_args(['--mode', 'gen', '--model', 'm', '--prompts', 'p.json',
                             '--out', 'o.jsonl', '--k', '8', '--steps', '4', '--chat',
                             '--no-bos', '--stop-eog'])
        self.assertEqual((cfg['mode'], cfg['k'], cfg['steps'], cfg['chat'], cfg['no_bos'],
                          cfg['stop_eog']), ('gen', 8, 4, True, True, True))
        for bad in (['--mode', 'gen', '--model', 'm', '--prompts', 'p', '--out', 'o', '--bogus'],
                    ['--mode', 'gen', '--model', 'm', '--prompts', 'p', '--out', 'o', '--k', '0'],
                    ['--mode', 'gen', '--model', 'm', '--prompts', 'p', '--out', 'o', '--k', 'x'],
                    ['--mode', 'gen', '--model', 'm', '--prompts', 'p', '--out', 'o',
                     '--steps', '1025'],
                    ['--mode', 'force', '--model', 'm', '--prompts', 'p', '--out', 'o',
                     '--stop-eog'],
                    ['--mode', 'gen', '--model', 'm', '--prompts', 'p', '--out', 'o', '--k'],
                    ['--mode', 'nope', '--model', 'm', '--prompts', 'p', '--out', 'o'],
                    ['--mode', 'gen', '--model', 'm']):
            with self.assertRaises(hf.HfError, msg=bad):
                hf.parse_args(bad)

    def test_parse_env(self):
        self.assertEqual(hf.parse_env({}), (24, 0, 'default'))
        self.assertEqual(hf.parse_env({'QC_THREADS': '8'}), (8, 0, 'QC_THREADS'))
        self.assertEqual(hf.parse_env({'CERTHEAD_THREADS': '4', 'QC_NGL': '99'}),
                         (4, 99, 'CERTHEAD_THREADS'))
        self.assertEqual(hf.parse_env({'QC_THREADS': '4', 'CERTHEAD_THREADS': 'x'}),
                         (4, 0, 'QC_THREADS'))
        for env in ({'QC_THREADS': '0'}, {'QC_THREADS': '513'}, {'QC_THREADS': ''},
                    {'QC_NGL': '1000'}, {'QC_NGL': '-1'}):
            with self.assertRaises(hf.HfError, msg=env):
                hf.parse_env(env)

    def test_load_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            def write(doc):
                p = Path(tmp) / 'prompts.json'
                p.write_text(json.dumps(doc), encoding='utf-8')
                return p
            specs = hf.load_prompts(write({'prompts': [
                {'id': 'a', 'prompt': 'hi', 'steps': 2}, {'prompt_ids': [1, 2]}]}), False)
            self.assertEqual([s['id'] for s in specs], ['a', 'p1'])
            self.assertEqual(specs[0]['steps'], 2)
            specs = hf.load_prompts(write({'prompts': [
                {'prompt_ids': [1], 'reference': [2, 3]}]}), True)
            self.assertEqual(specs[0]['reference'], [2, 3])
            bad_gen = [{'prompts': []}, {}, {'prompts': []}, {'prompts': [{}]},
                       {'prompts': [{'prompt': 'a', 'prompt_ids': [1]}]},
                       {'prompts': [{'prompt': 'a', 'reference': [1]}]},
                       {'prompts': [{'prompt': 'a', 'steps': 0}]},
                       {'prompts': [{'prompt': 'a', 'steps': True}]},
                       {'prompts': [{'prompt': 5}]}, {'prompts': [{'prompt': 'a', 'x': 1}]},
                       {'prompts': [{'prompt_ids': [1.5]}]},
                       {'prompts': [{'prompt_ids': [-1]}]},
                       {'prompts': [{'prompt_ids': 'x'}]}]
            for doc in bad_gen:
                with self.assertRaises(hf.HfError, msg=doc):
                    hf.load_prompts(write(doc), False)
            for doc in ({'prompts': [{'prompt': 'a', 'reference': []}]},
                        {'prompts': [{'prompt_ids': [1], 'reference': [2], 'steps': 2}]}):
                with self.assertRaises(hf.HfError, msg=doc):
                    hf.load_prompts(write(doc), True)
            dup = Path(tmp) / 'dup.json'
            dup.write_text('{"prompts": [{"prompt": "a", "prompt": "b"}]}', encoding='utf-8')
            with self.assertRaises(hf.HfError):
                hf.load_prompts(dup, False)
            with self.assertRaises(hf.HfError):
                hf.load_prompts(Path(tmp) / 'missing.json', False)


@unittest.skipUnless(HAS_TORCH, 'torch not installed')
class TestRunProtocol(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def prompts(self, specs):
        p = self.dir / 'prompts.json'
        p.write_text(json.dumps({'prompts': specs}), encoding='utf-8')
        return p

    def run_hf(self, argv, model=None, tok=None, env=None, runtime='transformers'):
        model = model or FakeModel()
        tok = tok or FakeTokenizer()
        base = {'QC_THREADS': '4'}
        if env:
            base.update(env)
        err = io.StringIO()
        with mock.patch.object(hf, 'runtime_for', return_value=runtime), \
                mock.patch.object(hf, 'tokenizer_for', return_value=tok), \
                mock.patch.object(hf, 'open_model', return_value=model), \
                contextlib.redirect_stderr(err):
            code = hf.main(argv, base)
        return code, err.getvalue(), model, tok

    def args(self, mode, prompts, out='out.jsonl', extra=()):
        return ['--mode', mode, '--model', str(self.dir / 'model'), '--prompts', str(prompts),
                '--out', str(self.dir / out), '--k', str(K), *extra]

    def parsed(self, out='out.jsonl', mode='gen', k=K):
        text = (self.dir / out).read_text(encoding='utf-8')
        return engine.parse_jsonl(text, expect_mode=mode, k=k), text

    def test_gen_matches_engine_validations_and_preserves_alignment(self):
        prompts = self.prompts([{'id': 'a', 'prompt': 'hi', 'steps': 2},
                                {'prompt': 'abc', 'steps': 1}])
        code, err, model, tok = self.run_hf(self.args('gen', prompts))
        self.assertEqual(code, 0, err)
        parsed, _ = self.parsed()
        hdr = parsed['header']
        engine._check_request(hdr, chat=False, no_bos=False, stop_eog=False, threads=4, ngl=0)
        self.assertEqual(engine.check_stderr_header(err, hdr),
                         {'source': 'QC_THREADS', 'device': 'CPU'})
        self.assertEqual(hdr['tool'], engine.TOOL_VERSION)
        self.assertEqual(hdr['runtime'], 'transformers')
        self.assertEqual(hdr['runtime_version'], 'fake-1')
        self.assertEqual(hdr['torch_version'], str(hf.torch.__version__))
        self.assertEqual(hdr['n_vocab'], VOCAB)
        self.assertEqual(hdr['n_ctx'], 1024)
        # prompt ids preserved exactly (BOS added because not --chat/--no-bos)
        self.assertEqual([p['promptIds'] for p in parsed['prompts']],
                         [[15, 1 + ord('h') % 14, 1 + ord('i') % 14],
                          [15, 1 + ord('a') % 14, 1 + ord('b') % 14, 1 + ord('c') % 14]])
        self.assertEqual([p['id'] for p in parsed['prompts']], ['a', 'p1'])
        self.assertEqual([p['nPositions'] for p in parsed['prompts']], [2, 1])
        # greedy tokens and top-k match the full-logit computation
        model2 = FakeModel()
        first = [15, 1 + ord('h') % 14, 1 + ord('i') % 14]
        st0 = hf.analyze_row(model2.logits_for(first), K)
        st1 = hf.analyze_row(model2.logits_for(first + [st0['top1']]), K)
        p0 = parsed['positions'][0]
        self.assertEqual(p0['token'], st0['top1'])
        self.assertEqual(p0['topkIds'], st0['ids'])
        for a, b in zip(p0['topkLogprobs'], st0['lps']):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(p0['margin'], st0['margin'], places=9)
        self.assertEqual(parsed['positions'][1]['token'], st1['top1'])
        self.assertEqual(parsed['texts'][0], tok.decode([st0['top1'], st1['top1']]))
        self.assertEqual(model.calls, [first, first + [st0['top1']], [15, 1 + ord('a') % 14,
                                     1 + ord('b') % 14, 1 + ord('c') % 14]])

    def test_chat_and_no_bos_tokenization(self):
        prompts = self.prompts([{'prompt': 'hi', 'steps': 1}])
        code, err, _, tok = self.run_hf(self.args('gen', prompts, out='chat.jsonl', extra=['--chat']))
        self.assertEqual(code, 0, err)
        parsed, _ = self.parsed('chat.jsonl')
        hdr = parsed['header']
        self.assertTrue(hdr['chat'])
        self.assertTrue(hdr['chat_template'])
        engine._check_request(hdr, chat=True, no_bos=False, stop_eog=False, threads=4, ngl=0)
        self.assertEqual(parsed['prompts'][0]['text'], '<|user|>hi<|assistant|>')
        self.assertEqual(parsed['prompts'][0]['promptIds'],
                         [1 + (ord(c) % 14) for c in '<|user|>hi<|assistant|>'])
        self.assertEqual(tok.encode_calls[-1][1], False)   # chat: no special tokens
        code, err, _, tok = self.run_hf(self.args('gen', prompts, out='nobos.jsonl',
                                                  extra=['--no-bos']))
        self.assertEqual(code, 0, err)
        parsed, _ = self.parsed('nobos.jsonl')
        engine._check_request(parsed['header'], chat=False, no_bos=True, stop_eog=False,
                              threads=4, ngl=0)
        self.assertEqual(parsed['prompts'][0]['promptIds'], [1 + ord('h') % 14, 1 + ord('i') % 14])
        self.assertEqual(tok.encode_calls[-1][1], False)

    def test_stop_eog_ends_early(self):
        class EogModel(FakeModel):
            def next_logits(self, ids):
                x = super().next_logits(ids)
                if len(self.calls) >= 2:
                    x[0] = 100.0   # EOS becomes top-1 after the first step
                return x
        prompts = self.prompts([{'prompt': 'hi', 'steps': 5}])
        model = EogModel()
        code, err, _, tok = self.run_hf(self.args('gen', prompts, extra=['--stop-eog']), model=model)
        self.assertEqual(code, 0, err)
        parsed, _ = self.parsed()
        engine._check_request(parsed['header'], chat=False, no_bos=False, stop_eog=True,
                              threads=4, ngl=0)
        self.assertTrue(parsed['header']['stop_eog'])
        self.assertEqual(parsed['prompts'][0]['nPositions'], 2)
        self.assertEqual(parsed['prompts'][0]['steps'], 5)
        self.assertEqual([p['token'] for p in parsed['positions']][1], 0)
        self.assertEqual(parsed['texts'][0], tok.decode([parsed['positions'][0]['token'], 0]))
        self.assertEqual(len(model.calls), 2)

    def test_force_mode_reference_fields(self):
        prompts = self.prompts([{'id': 'f', 'prompt_ids': [1, 2, 3], 'reference': [4, 5, 6]}])
        model = FakeModel()
        code, err, _, _ = self.run_hf(self.args('force', prompts, extra=[]), model=model)
        self.assertEqual(code, 0, err)
        parsed, _ = self.parsed(mode='force')
        engine._check_request(parsed['header'], chat=False, no_bos=False, stop_eog=False,
                              threads=4, ngl=0)
        self.assertEqual(model.calls, [[1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5]])
        self.assertEqual(parsed['prompts'][0]['nPositions'], 3)
        self.assertIsNone(parsed['prompts'][0]['steps'])
        for i, ref in enumerate([4, 5, 6]):
            st = hf.analyze_row(model.logits_for(model.calls[i]), K, ref)
            pos = parsed['positions'][i]
            self.assertEqual(pos['token'], ref)
            self.assertEqual(pos['refRank'], st['ref_rank'])
            self.assertAlmostEqual(pos['refLogprob'], st['ref_lp'], places=9)
            self.assertEqual(pos['topkIds'], st['ids'])
            self.assertNotIn('genTextTokens', parsed['prompts'][0])

    def test_failures_print_clean_errors(self):
        prompts = self.prompts([{'prompt': 'hi', 'steps': 1}])
        code, err, _, _ = self.run_hf(self.args('gen', prompts, extra=['--k', '99']))
        self.assertEqual(code, 1)
        self.assertIn('--k 99 exceeds n_vocab 16', err)
        code, err, _, _ = self.run_hf(self.args('gen', prompts), env={'QC_THREADS': 'soon'})
        self.assertEqual(code, 1)
        self.assertIn('invalid QC_THREADS', err)

        class NoChat(FakeTokenizer):
            chat_template = None
        code, err, _, _ = self.run_hf(self.args('gen', prompts, extra=['--chat']), tok=NoChat())
        self.assertEqual(code, 1)
        self.assertIn('no chat template', err)

        class NanModel(FakeModel):
            def next_logits(self, ids):
                x = super().next_logits(ids)
                x[3] = float('nan')
                return x
        code, err, _, _ = self.run_hf(self.args('gen', prompts), model=NanModel())
        self.assertEqual(code, 1)
        self.assertIn('prompt 0 step 0: non-finite logit at token 3', err)

        class ShortModel(FakeModel):
            def next_logits(self, ids):
                return hf.torch.zeros(3)
        code, err, _, _ = self.run_hf(self.args('gen', prompts), model=ShortModel())
        self.assertEqual(code, 1)
        self.assertIn('expected n_vocab 16', err)

        code, err, _, _ = self.run_hf(['--mode', 'gen', '--model', 'm', '--prompts', 'p',
                                       '--out', str(self.dir / 'x.jsonl')], runtime='bogus')
        self.assertEqual(code, 1)

    def test_exllamav3_runtime_selection(self):
        with self.assertRaises(hf.HfError) as ctx:
            hf.open_model('m', 'exllamav3', max_seq_len=16, device='cpu')
        self.assertIn('requires CUDA', str(ctx.exception))

        created = {}

        class FakeExl3:
            version = '0.0.9'

            def __init__(self, path, max_seq_len):
                created['args'] = (path, max_seq_len)
                self.vocab_size = VOCAB

            def next_logits(self, ids):
                return FakeModel().logits_for(ids)

        exl3 = types.ModuleType('quantcheck.exl3')
        exl3.Exl3Model = FakeExl3
        prompts = self.prompts([{'prompt': 'hi', 'steps': 1}])
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {'quantcheck.exl3': exl3}), \
                mock.patch.object(hf, 'runtime_for', return_value='exllamav3'), \
                mock.patch.object(hf, 'tokenizer_for', return_value=FakeTokenizer()), \
                mock.patch.object(hf.torch.cuda, 'is_available', return_value=True), \
                mock.patch.object(hf.torch.cuda, 'get_device_name', return_value='Fake GPU'), \
                contextlib.redirect_stderr(err):
            code = hf.main(self.args('gen', prompts), {'QC_THREADS': '4', 'QC_NGL': '99'})
        self.assertEqual(code, 0, err.getvalue())
        parsed, _ = self.parsed()
        hdr = parsed['header']
        self.assertEqual((hdr['runtime'], hdr['runtime_version']), ('exllamav3', '0.0.9'))
        self.assertEqual((hdr['backend'], hdr['n_gpu_layers'], hdr['device']),
                         ('CUDA', 99, 'Fake GPU'))
        self.assertEqual(created['args'], (str(self.dir / 'model'), 1024))
        engine._check_request(hdr, chat=False, no_bos=False, stop_eog=False, threads=4, ngl=99)


@unittest.skipUnless(HAS_TRANSFORMERS, 'transformers/safetensors not installed')
class TestTransformersModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import LlamaConfig, LlamaForCausalLM
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                          max_position_embeddings=64, bos_token_id=1, eos_token_id=2)
        hf.torch.manual_seed(0)
        LlamaForCausalLM(cfg).save_pretrained(cls.dir, safe_serialization=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_local_safetensors_only(self):
        self.assertTrue((self.dir / 'model.safetensors').is_file())
        self.assertFalse((self.dir / 'pytorch_model.bin').exists())
        with self.assertRaises(hf.HfError):
            hf.TransformersModel(str(self.dir / 'missing'), 16, 'cpu')

    def test_next_logits_and_kv_cache(self):
        model = hf.TransformersModel(str(self.dir), 64, 'cpu')
        self.assertEqual(model.vocab_size, 32)
        self.assertIsInstance(model.version, str)
        logits = model.next_logits([1, 2, 3])
        self.assertEqual(tuple(logits.shape), (32,))
        self.assertTrue(bool(hf.torch.isfinite(logits).all()))
        # incremental prefix equals a fresh full forward pass
        inc = model.next_logits([1, 2, 3, 4])
        fresh = hf.TransformersModel(str(self.dir), 64, 'cpu').next_logits([1, 2, 3, 4])
        self.assertTrue(bool(hf.torch.allclose(inc, fresh, atol=1e-4)))
        # a different prefix resets the cache
        other = model.next_logits([5, 6])
        self.assertTrue(bool(hf.torch.allclose(
            other, hf.TransformersModel(str(self.dir), 64, 'cpu').next_logits([5, 6]), atol=1e-4)))
        with self.assertRaises(hf.HfError):
            model.next_logits([1] * 65)
        with self.assertRaises(hf.HfError):
            model.next_logits([])

    def test_engine_run_gen_streaming_and_chat(self):
        bootstrap = """
import runpy, sys, types
sys.path.insert(0, __ROOT__)

class Tok:
    chat_template = 'user: x'
    eos_token_id = 0
    def encode(self, text, add_special_tokens=True):
        ids = [1 + (ord(c) % 30) for c in text]
        return ([31] if add_special_tokens else []) + ids
    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(97 + (i % 26)) for i in ids
                       if not (skip_special_tokens and i in (0, 31)))
    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return '<|user|>' + messages[0]['content'] + '<|assistant|>'

mod = types.ModuleType('quantcheck.checkpoints')
mod.runtime_for = lambda path: 'transformers'
mod.tokenizer_for = lambda path: Tok()
sys.modules['quantcheck.checkpoints'] = mod
sys.argv = ['quantcheck.hf_logits'] + sys.argv[1:]
runpy.run_module('quantcheck.hf_logits', run_name='__main__')
""".replace('__ROOT__', repr(str(ROOT)))
        binary = [sys.executable, '-c', bootstrap]
        prompts = self.dir / 'prompts.json'
        prompts.write_text(json.dumps({'prompts': [{'id': 'a', 'prompt': 'hi', 'steps': 2}]}),
                           encoding='utf-8')
        out = self.dir / 'gen.jsonl'
        parsed = engine.run(binary, 'gen', self.dir, prompts, out, k=4, steps=2, threads=4,
                            ngl=0, timeout=180)
        hdr = parsed['header']
        self.assertEqual(hdr['runtime'], 'transformers')
        self.assertEqual(hdr['tool'], engine.TOOL_VERSION)
        self.assertEqual(hdr['n_vocab'], 32)
        self.assertEqual(hdr['threads'], 4)
        self.assertEqual(parsed['prompts'][0]['promptIds'][0], 31)
        self.assertEqual(parsed['prompts'][0]['nPositions'], 2)
        self.assertIsInstance(parsed['texts'][0], str)
        self.assertEqual(parsed['end'], {'type': 'end', 'prompts': 1, 'positions': 2})

        # streaming + chat through the same engine validations
        records = []
        out2 = self.dir / 'chat.jsonl'
        parsed2 = engine.run(binary, 'gen', self.dir, prompts, out2, k=4, steps=2, chat=True,
                             threads=4, ngl=0, timeout=180, on_record=records.append)
        self.assertEqual([r['type'] for r in records],
                         ['header', 'prompt', 'pos', 'pos', 'gen_text', 'end'])
        self.assertTrue(parsed2['header']['chat'])
        self.assertEqual(parsed2['prompts'][0]['text'], '<|user|>hi<|assistant|>')
        self.assertNotEqual(parsed2['prompts'][0]['promptIds'][0], 31)


if __name__ == '__main__':
    unittest.main()

"""Checkpoint folders: runtime selection, comparability checks and an offline CLI run."""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import test_cli as tc  # noqa: E402
from quantcheck import checkpoints, receipt, replay  # noqa: E402
from quantcheck.tui.state import RunState  # noqa: E402

HAS_HF = all(importlib.util.find_spec(n) for n in ('torch', 'transformers', 'tokenizers', 'safetensors'))
WORDS = ['<unk>', '<s>', '</s>', 'two', 'plus', 'is', 'four', 'the', 'cat', 'sat', 'on', 'mat']


def write_checkpoint(path, *, seed=0, noise=0.0, words=WORDS, chat=False):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token='<s>', eos_token='</s>',
                                   unk_token='<unk>')
    if chat:
        fast.chat_template = '{% for m in messages %}{{ m.content }} {% endfor %}'
    torch.manual_seed(seed)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(words), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=1100,
        bos_token_id=1, eos_token_id=2))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(noise * torch.randn_like(p))
    model.save_pretrained(path, safe_serialization=True)
    fast.save_pretrained(path)
    return Path(path)


class TestRuntime(unittest.TestCase):
    def test_config_selects_the_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf = root / 'm.gguf'
            gguf.write_bytes(b'GGUF')
            self.assertEqual(checkpoints.runtime_for(gguf), 'llama.cpp')
            for name, quant, expected in (('plain', None, 'transformers'),
                                          ('nf4', {'quant_method': 'bitsandbytes'}, 'transformers'),
                                          ('exl3', {'quant_method': 'EXL3'}, 'exllamav3')):
                folder = root / name
                folder.mkdir()
                config = {'model_type': 'llama'}
                if quant:
                    config['quantization_config'] = quant
                (folder / 'config.json').write_text(json.dumps(config), encoding='utf-8')
                self.assertEqual(checkpoints.runtime_for(folder), expected)
            (root / 'exl2').mkdir()
            (root / 'exl2' / 'config.json').write_text(
                json.dumps({'quantization_config': {'quant_method': 'exl2'}}), encoding='utf-8')
            with self.assertRaisesRegex(checkpoints.CheckpointError, 'EXL2'):
                checkpoints.runtime_for(root / 'exl2')
            with self.assertRaisesRegex(checkpoints.CheckpointError, 'config.json'):
                checkpoints.runtime_for(root)

    def test_snapshot_folders_show_the_repository_name(self):
        state = RunState()
        state.start = {'reference': 'Reference', 'models': {'Reference': {
            'path': 'cache/hub/models--org--Model-1.5B/snapshots/' + 'a' * 40}}}
        self.assertEqual(state.model_name(), 'Model-1.5B')
        state.start['models']['Reference']['path'] = 'models/Llama-3.1-8B'
        self.assertEqual(state.model_name(), 'Llama-3.1-8B')


@unittest.skipUnless(HAS_HF, 'transformers dependencies not installed')
class TestCheckpointRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix='qc-ckpt-')
        cls.dir = Path(cls._tmp.name)
        cls.ref = write_checkpoint(cls.dir / 'ref')
        cls.quant = write_checkpoint(cls.dir / 'quant', noise=0.01)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_only_comparable_groups_are_accepted(self):
        self.assertEqual(checkpoints.validate_group(self.ref, {'Q': self.quant}, ['cpu'], needs_chat=False),
                         {str(self.ref): 'transformers', str(self.quant): 'transformers'})
        gguf = self.dir / 'q.gguf'
        gguf.write_bytes(b'GGUF')
        with self.assertRaisesRegex(checkpoints.CheckpointError, 'Mixed GGUF'):
            checkpoints.validate_group(self.ref, {'Q': gguf}, ['cpu'], needs_chat=False)
        with self.assertRaisesRegex(checkpoints.CheckpointError, 'chat template'):
            checkpoints.validate_group(self.ref, {'Q': self.quant}, ['cpu'], needs_chat=True)
        other = write_checkpoint(self.dir / 'other-vocab', words=list(reversed(WORDS)))
        with self.assertRaisesRegex(checkpoints.CheckpointError, 'tokenizer IDs differ'):
            checkpoints.validate_group(self.ref, {'Q': other}, ['cpu'], needs_chat=False)
        exl3 = self.dir / 'exl3'
        shutil.copytree(self.quant, exl3)
        config = json.loads((exl3 / 'config.json').read_text(encoding='utf-8'))
        config['quantization_config'] = {'quant_method': 'exl3', 'version': '1.7.1'}
        (exl3 / 'config.json').write_text(json.dumps(config), encoding='utf-8')
        with self.assertRaisesRegex(checkpoints.CheckpointError, 'EXL3 requires CUDA'):
            checkpoints.validate_group(self.ref, {'Q': exl3}, ['cpu'], needs_chat=False)

    def test_cli_scores_checkpoint_folders_with_a_verifiable_receipt(self):
        prompts = self.dir / 'prompts.json'
        prompts.write_text(json.dumps({'prompts': [{'id': 'p0', 'prompt': 'the cat sat'}]}),
                           encoding='utf-8')
        cases = self.dir / 'mini.jsonl'
        cases.write_text(json.dumps({'id': 'c0', 'prompt': 'two plus two is', 'max_tokens': 3,
                                     'check': {'type': 'regex', 'pattern': '.*'}}) + '\n',
                         encoding='utf-8')
        config = self.dir / 'quantcheck.toml'
        config.write_text('max_kld = 10\nmax_confident_flip_rate = 1\nmax_outcome_regressions = 1\n',
                          encoding='utf-8')
        out = self.dir / 'run'
        code, stdout, stderr = tc.run_cli([
            'run', '--reference', str(self.ref), '--quant', f'NF={self.quant}', '--prompts', str(prompts),
            '--workloads', str(cases), '--out', str(out), '--k', '4', '--steps', '3', '--gen-k', '4',
            '--backend', 'cpu', '--threads', '2', '--config', str(config)])
        self.assertEqual(code, 0, stdout + stderr)
        start = replay.load_events(out / 'events.jsonl')[0]
        self.assertEqual((start['reference'], start['provenance']['runtimes']), ('Reference', ['transformers']))
        self.assertIsNone(start['provenance']['llamaCommit'])
        checked = receipt.verify_receipt(out / 'receipt.json')
        self.assertTrue(checked['ok'], checked['failures'])
        doc = checked['receipt']
        self.assertEqual([m['name'] for m in doc['models']], ['Reference', 'NF'])
        self.assertEqual({m['kind'] for m in doc['models']}, {'directory'})
        self.assertEqual(doc['engine']['runtime'], 'transformers')
        self.assertIn('transformers', (out / 'report.html').read_text(encoding='utf-8'))
        config_file = self.quant / 'generation_config.json'
        original = config_file.read_bytes()
        try:
            config_file.write_bytes(original + b'\n')
            changed = receipt.verify_receipt(out / 'receipt.json')
            self.assertEqual([(f['reason'], f.get('asset')) for f in changed['failures']],
                             [('sha256 mismatch', 'generation_config.json')])
        finally:
            config_file.write_bytes(original)


if __name__ == '__main__':
    unittest.main()

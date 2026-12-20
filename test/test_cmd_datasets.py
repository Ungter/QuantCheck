"""Headless `dataset` commands and --prompt / preset: workloads (no network)."""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from quantcheck import cmd_datasets, hf_datasets  # noqa: E402
import test_cli  # noqa: E402

ROWS = [
    {'row_idx': 0, 'row': {'question': '2+2?', 'answer': '4', 'choices': ['3', '4']}},
    {'row_idx': 1, 'row': {'question': '3+3?', 'answer': '6', 'choices': ['5', '6']}},
]
FEATURES = [
    {'name': 'question', 'type': {'_type': 'Value', 'dtype': 'string'}},
    {'name': 'answer', 'type': {'_type': 'Value', 'dtype': 'string'}},
    {'name': 'choices', 'type': {'_type': 'List', 'feature': {'_type': 'Value', 'dtype': 'string'}}},
]


def fake_fetch(url, params=None, **kw):
    if url.endswith('/splits'):
        return {'splits': [{'config': 'main', 'split': 'test'}, {'config': 'main', 'split': 'train'}]}
    if url.endswith('/info'):
        return {'dataset_info': {'main': {
            'features': {f['name']: f['type'] for f in FEATURES},
            'splits': {'test': {'num_examples': 2}, 'train': {'num_examples': 1}}}}}
    if url.endswith('/first-rows'):
        return {'features': FEATURES, 'rows': ROWS}
    if url.endswith('/rows'):
        off, length = int(params['offset']), int(params['length'])
        return {'rows': [r for r in ROWS if off <= r['row_idx'] < off + length]}
    raise AssertionError(f'unexpected url {url}')


def fake_commit(repo, revision=None):
    return {'sha': 'a' * 40, 'gated': False, 'private': False, 'note': None}


class DatasetBase(test_cli.TmpDir):
    def run_ds(self, argv):
        with mock.patch.object(hf_datasets, 'http_json', fake_fetch), \
                mock.patch.object(hf_datasets, 'hub_commit', fake_commit):
            return test_cli.run_cli(argv)

    def json_ok(self, argv):
        code, stdout, stderr = self.run_ds(argv + ['--json'])
        self.assertEqual(code, 0, stdout + stderr)
        doc = json.loads(stdout)
        self.assertIs(doc['ok'], True)
        return doc

    def json_err(self, argv):
        code, stdout, stderr = self.run_ds(argv + ['--json'])
        self.assertEqual(code, 2, stdout + stderr)
        doc = json.loads(stdout)
        self.assertIs(doc['ok'], False)
        return doc


class TestDatasetInspect(DatasetBase):
    def test_inspect_json_shape(self):
        doc = self.json_ok(['dataset', 'inspect', 'acme/toy'])
        self.assertEqual(doc['dataset'], 'acme/toy')
        self.assertEqual(doc['config'], 'main')
        self.assertEqual(doc['split'], 'test')
        self.assertEqual(doc['commit'], 'a' * 40)
        splits = {s['split']: s['rows'] for s in doc['configs'][0]['splits']}
        self.assertEqual(splits, {'test': 2, 'train': 1})
        self.assertEqual([f['name'] for f in doc['features']], ['question', 'answer', 'choices'])
        self.assertEqual(len(doc['preview']), 2)

    def test_inspect_bad_split_fails_closed(self):
        doc = self.json_err(['dataset', 'inspect', 'acme/toy', '--split', 'nope'])
        self.assertIn('no split', doc['error'])


class TestDatasetImport(DatasetBase):
    def test_import_prompts(self):
        out = self.dir / 'imp'
        doc = self.json_ok(['dataset', 'import', 'acme/toy', '--prompt-field', 'question',
                            '--rows', '2', '--seed', '1', '--out', str(out)])
        self.assertIsNone(doc['workload'])
        self.assertEqual(doc['rows'], 2)
        prompts = Path(doc['prompts'])
        self.assertTrue(prompts.is_file())
        self.assertEqual(len(json.loads(prompts.read_text(encoding='utf-8'))['prompts']), 2)
        self.assertEqual(doc['runArgs'], ['--prompts', str(prompts)])
        self.assertEqual(doc['provenance']['dataset'], 'acme/toy')
        self.assertTrue(Path(doc['provenancePath']).is_file())

    def test_import_problems_exact(self):
        out = self.dir / 'imp'
        doc = self.json_ok(['dataset', 'import', 'acme/toy', '--prompt-field', 'question',
                            '--answer-field', 'answer', '--check', 'exact', '--use', 'both',
                            '--rows', '2', '--seed', '1', '--out', str(out)])
        workload = Path(doc['workload'])
        self.assertTrue(workload.is_file())
        self.assertEqual(doc['runArgs'], ['--prompts', doc['prompts'], '--workloads', str(workload)])
        cases = [json.loads(line) for line in workload.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[0]['check']['type'], 'exact')

    def test_import_field_validation(self):
        out = self.dir / 'imp'
        doc = self.json_err(['dataset', 'import', 'acme/toy', '--prompt-field', 'nope',
                             '--out', str(out)])
        self.assertIn('prompt field', doc['error'])
        doc = self.json_err(['dataset', 'import', 'acme/toy', '--template', '{missing} x',
                             '--out', str(out)])
        self.assertIn('template field', doc['error'])
        doc = self.json_err(['dataset', 'import', 'acme/toy', '--prompt-field', 'question',
                             '--use', 'problems', '--out', str(out)])
        self.assertIn('check preset', doc['error'])
        doc = self.json_err(['dataset', 'import', '--preset', 'gsm8k', 'acme/toy', '--out', str(out)])
        self.assertIn('either', doc['error'])

    def test_import_never_overwrites(self):
        out = self.dir / 'imp'
        argv = ['dataset', 'import', 'acme/toy', '--prompt-field', 'question',
                '--rows', '2', '--seed', '1', '--out', str(out)]
        doc = self.json_ok(argv)
        self.json_ok(argv)  # identical content is reused
        Path(doc['prompts']).write_text('{"prompts": []}', encoding='utf-8')
        err = self.json_err(argv)
        self.assertIn('exists', err['error'])


class TestDatasetList(DatasetBase):
    def test_list_bundled_sets(self):
        doc = self.json_ok(['dataset', 'list'])
        prompts = {s['name']: s for s in doc['promptSets']}
        self.assertEqual(prompts['lfm3']['count'], 16)
        self.assertGreater(prompts['speed-200']['count'], 0)
        problems = {s['name']: s for s in doc['problemSets']}
        self.assertEqual(problems['qa-exact']['preset'], 'preset:qa-exact')
        self.assertGreater(problems['qa-exact']['count'], 0)

    def test_resolve_workload_preset(self):
        path = cmd_datasets.resolve_workload('preset:qa-exact')
        self.assertTrue(Path(path).is_file())
        with self.assertRaises(cmd_datasets.DatasetError):
            cmd_datasets.resolve_workload('preset:nope')
        self.assertEqual(cmd_datasets.resolve_workload('a.jsonl'), 'a.jsonl')


class TestTypedPromptsAndPresets(test_cli.TmpDir):
    def setUp(self):
        super().setUp()
        self.ref = self.dir / 'LFM3-1.7B-BF16.gguf'
        self.q8 = self.dir / 'LFM3-1.7B-Q8_0.gguf'
        test_cli.write_mini_gguf(self.ref)
        test_cli.write_mini_gguf(self.q8, pad=4096)
        self.build = self.dir / 'build'
        self.build.mkdir()
        (self.build / 'CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')

    def common(self):
        return ['--backend', 'cpu', '--threads', '4', '--llama-repo', str(ROOT),
                '--build-dir', str(self.build)] + ['--bin'] + test_cli.FAKE_BIN[:1] + \
            ['--bin', test_cli.FAKE_BIN[1]]

    def test_refpack_prompt_materialization_and_conflict(self):
        out = self.dir / 'pack'
        argv = ['refpack', '--model', str(self.ref), '--prompt', 'hello world',
                '--prompt', 'second prompt', '--out', str(out), '--k', '4', '--steps', '3'] + self.common()
        code, _stdout, stderr = test_cli.run_cli(argv, env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, stderr)
        typed = out / 'typed-prompts.json'
        doc = json.loads(typed.read_text(encoding='utf-8'))
        self.assertEqual([p['prompt'] for p in doc['prompts']], ['hello world', 'second prompt'])
        manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['workload']['positions'], 6)
        code, _, stderr = test_cli.run_cli(
            ['refpack', '--model', str(self.ref), '--prompt', 'other', '--out', str(out),
             '--k', '4', '--steps', '3'] + self.common())
        self.assertEqual(code, 2)
        self.assertIn('different content', stderr)

    def test_run_prompt_and_preset_workload(self):
        out = self.dir / 'run'
        argv = ['run', '--reference', str(self.ref), '--quant', f'Q8_0={self.q8}',
                '--prompt', 'hello world', '--workloads', 'preset:qa-exact',
                '--out', str(out), '--k', '4', '--steps', '3', '--gen-k', '4'] + self.common()
        code, _stdout, stderr = test_cli.run_cli(argv, env={'FAKE_QC_NOISE': '0'})
        self.assertEqual(code, 0, stderr)
        typed = out / 'typed-prompts.json'
        self.assertTrue(typed.is_file())
        self.assertEqual(json.loads(typed.read_text(encoding='utf-8'))['prompts'][0]['prompt'],
                         'hello world')
        fid = json.loads((out / 'fidelity.json').read_text(encoding='utf-8'))
        self.assertIn('typed-prompts.json', fid['promptsFile'])

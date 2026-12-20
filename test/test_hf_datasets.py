"""Offline tests for quantcheck.hf_datasets (Hugging Face datasets import).

No network: a FakeHub answers /splits, /info, /first-rows and /rows from memory.

    python -m unittest discover -s test -p "test_hf_datasets.py"
"""
import hashlib
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import checks, hf_datasets, refpack, workloads
from quantcheck.hf_datasets import HfDatasetsError

VALUE_STR = {'dtype': 'string', '_type': 'Value'}
CHOICES = {'feature': VALUE_STR, '_type': 'List'}
CLASS4 = {'names': ['A', 'B', 'C', 'D'], '_type': 'ClassLabel'}


class FakeHub:
    """In-memory datasets server for the four JSON endpoints."""

    def __init__(self):
        self.calls = []
        self.datasets = {
            'openai/gsm8k': {
                'splits': [('main', 'train'), ('main', 'test'), ('socratic', 'train')],
                'features': {'question': VALUE_STR, 'answer': VALUE_STR},
                'rows': {
                    ('main', 'train'): [{'question': f'Q{i}', 'answer': f'work\n#### {i * 10}'}
                                        for i in range(6)],
                    ('main', 'test'): [{'question': f'T{i}', 'answer': f'work\n#### {i + 1}'}
                                       for i in range(4)],
                    ('socratic', 'train'): [{'question': f'S{i}', 'answer': f'#### {i}'}
                                            for i in range(2)],
                },
            },
            'cais/mmlu': {
                'splits': [('abstract_algebra', 'test'), ('all', 'test'), ('all', 'validation')],
                'features': {'question': VALUE_STR, 'subject': VALUE_STR, 'choices': CHOICES,
                             'answer': CLASS4},
                'rows': {
                    ('abstract_algebra', 'test'): [
                        {'question': f'AQ{i}', 'subject': 'algebra', 'choices': ['0', '4', '2', '6'],
                         'answer': i % 4} for i in range(2)],
                    ('all', 'test'): [
                        {'question': f'MQ{i}', 'subject': 'math', 'choices': ['w', 'x', 'y', 'z'],
                         'answer': (i + 1) % 4} for i in range(5)],
                    ('all', 'validation'): [
                        {'question': 'VQ', 'subject': 'math', 'choices': ['w', 'x', 'y', 'z'],
                         'answer': 0}],
                },
            },
            'tatsu-lab/alpaca': {
                'splits': [('default', 'train')],
                'features': {'instruction': VALUE_STR, 'input': VALUE_STR, 'output': VALUE_STR,
                             'text': VALUE_STR},
                'rows': {('default', 'train'): [
                    {'instruction': f'Do {i}', 'input': '' if i == 0 else f'in {i}',
                     'output': f'out {i}', 'text': 'below'} for i in range(3)]},
            },
        }
        self.gated = {'org/gated', 'meta/private'}

    def __call__(self, url, params=None, timeout=None):
        params = dict(params or {})
        endpoint = url.rsplit('/', 1)[-1]
        self.calls.append((endpoint, params))
        repo = params.get('dataset')
        if repo in self.gated:
            raise HfDatasetsError('this dataset is gated, private or does not exist — accept its '
                                  'terms on huggingface.co, then retry')
        ds = self.datasets.get(repo)
        if ds is None:
            raise HfDatasetsError(f'the datasets server has no data for this dataset (unknown {repo})')
        if endpoint == 'splits':
            return {'splits': [{'dataset': repo, 'config': c, 'split': s} for c, s in ds['splits']],
                    'pending': [], 'failed': []}
        if endpoint == 'info':
            dataset_info = {}
            for config, split in ds['splits']:
                entry = dataset_info.setdefault(config, {'features': ds['features'], 'splits': {}})
                entry['splits'][split] = {'num_examples': len(ds['rows'][(config, split)])}
            return {'dataset_info': dataset_info}
        config, split = params.get('config'), params.get('split')
        if (config, split) not in ds['rows']:
            raise HfDatasetsError(f'no split {config}/{split}')
        rows = ds['rows'][(config, split)]
        features = [{'feature_idx': i, 'name': name, 'type': spec}
                    for i, (name, spec) in enumerate(ds['features'].items())]
        if endpoint == 'first-rows':
            return {'dataset': repo, 'config': config, 'split': split, 'features': features,
                    'rows': [{'row_idx': i, 'row': row, 'truncated_cells': []}
                             for i, row in enumerate(rows[:100])]}
        if endpoint == 'rows':
            offset, length = int(params['offset']), int(params['length'])
            if length > 100:
                raise AssertionError('rows page larger than 100')
            return {'features': features, 'rows': [
                {'row_idx': i, 'row': rows[i], 'truncated_cells': []}
                for i in range(offset, min(offset + length, len(rows)))]}
        raise AssertionError(f'unexpected endpoint {endpoint}')


def fake_commit(repo, revision=None):
    blob = repo if revision in (None, 'main') else f'{repo}@{revision}'
    return {'sha': hashlib.sha1(blob.encode('utf-8')).hexdigest(), 'gated': False,
            'private': False, 'note': None}


def inspect(text, hub=None, **kwargs):
    return hf_datasets.inspect_dataset(text, fetch=hub or FakeHub(), commit=fake_commit, **kwargs)


class TestParseLink(unittest.TestCase):
    def test_url_and_bare_forms(self):
        cases = {
            'https://huggingface.co/datasets/openai/gsm8k': ('openai/gsm8k', None, None, None),
            'https://huggingface.co/datasets/openai/gsm8k/': ('openai/gsm8k', None, None, None),
            'https://huggingface.co/datasets/cais/mmlu/viewer/all/test':
                ('cais/mmlu', 'all', 'test', None),
            'https://huggingface.co/datasets/cais/mmlu/viewer/all':
                ('cais/mmlu', 'all', None, None),
            'https://huggingface.co/datasets/openai/gsm8k?config=main&split=test':
                ('openai/gsm8k', 'main', 'test', None),
            'https://huggingface.co/datasets/openai/gsm8k/tree/v1.0/data':
                ('openai/gsm8k', None, None, 'v1.0'),
            'openai/gsm8k': ('openai/gsm8k', None, None, None),
            '  openai/gsm8k/main  ': ('openai/gsm8k', 'main', None, None),
            'openai/gsm8k/main/test': ('openai/gsm8k', 'main', 'test', None),
        }
        for text, (dataset, config, split, revision) in cases.items():
            with self.subTest(text=text):
                parsed = hf_datasets.parse_link(text)
                self.assertEqual(parsed['dataset'], dataset)
                self.assertEqual(parsed['config'], config)
                self.assertEqual(parsed['split'], split)
                self.assertEqual(parsed['revision'], revision)

    def test_bad_links_fail_closed(self):
        bad = ['', '   ', 'openai', 'a/b/c/d/e', 'https://example.com/datasets/a/b',
               'http://huggingface.co/datasets/a/b', 'https://huggingface.co/models/a/b',
               'https://huggingface.co/datasets/onlyowner', 'https://huggingface.co/datasets/a/b/other/x',
               'https://huggingface.co/datasets/a/b/../../x', 'a/b/../c', 'a\\b', 'a/b\nc',
               'https://user@huggingface.co/datasets/a/b', 'https://huggingface.co/datasets/a/b/tree/../x']
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(HfDatasetsError):
                    hf_datasets.parse_link(text)


class TestInspect(unittest.TestCase):
    def test_inspect_lists_configs_splits_features_preview_and_commit(self):
        hub = FakeHub()
        info = inspect('https://huggingface.co/datasets/cais/mmlu', hub)
        self.assertEqual(info['dataset'], 'cais/mmlu')
        self.assertEqual(info['config'], 'abstract_algebra')
        self.assertEqual(info['split'], 'test')
        self.assertEqual(info['totalRows'], 2)
        self.assertEqual(info['commit'], fake_commit('cais/mmlu')['sha'])
        self.assertEqual([c['config'] for c in info['configs']],
                         ['abstract_algebra', 'all'])
        all_cfg = info['configs'][1]
        self.assertEqual([(s['split'], s['rows']) for s in all_cfg['splits']],
                         [('test', 5), ('validation', 1)])
        kinds = {f['name']: f['kind'] for f in info['features']}
        self.assertEqual(kinds, {'question': 'text', 'subject': 'text', 'choices': 'list',
                                 'answer': 'class'})
        self.assertEqual(len(info['preview']), 2)
        self.assertEqual(info['preview'][0]['rowIdx'], 0)
        self.assertEqual(info['preview'][0]['row']['answer'], 'A')   # ClassLabel 0 -> 'A'
        self.assertEqual(info['preview'][1]['row']['answer'], 'B')

    def test_requested_config_and_split(self):
        info = inspect('cais/mmlu/all/test', FakeHub())
        self.assertEqual((info['config'], info['split'], info['totalRows']), ('all', 'test', 5))
        info = inspect('https://huggingface.co/datasets/cais/mmlu?config=all&split=validation', FakeHub())
        self.assertEqual((info['config'], info['split'], info['totalRows']), ('all', 'validation', 1))

    def test_unknown_config_or_split_fails_with_choices(self):
        with self.assertRaisesRegex(HfDatasetsError, "no config 'nope'.*abstract_algebra, all"):
            inspect('cais/mmlu/nope', FakeHub())
        with self.assertRaisesRegex(HfDatasetsError, "no split 'train'.*test, validation"):
            inspect('cais/mmlu/all/train', FakeHub())

    def test_gated_and_unknown_datasets_fail_with_clear_message(self):
        with self.assertRaisesRegex(HfDatasetsError, 'gated, private or does not exist'):
            inspect('org/gated', FakeHub())
        with self.assertRaisesRegex(HfDatasetsError, 'no data for this dataset'):
            inspect('nobody/none', FakeHub())

    def test_inspect_split_refreshes_preview_and_rows(self):
        hub = FakeHub()
        info = inspect('cais/mmlu', hub)
        fresh = hf_datasets.inspect_split(info, 'all', 'validation', fetch=hub)
        self.assertEqual((fresh['config'], fresh['split'], fresh['totalRows']), ('all', 'validation', 1))
        self.assertEqual(fresh['preview'][0]['row']['question'], 'VQ')
        self.assertEqual(info['split'], 'test')      # original untouched
        with self.assertRaises(HfDatasetsError):
            hf_datasets.inspect_split(info, 'all', 'train', fetch=hub)

    def test_commit_falls_back_when_huggingface_hub_is_missing(self):
        with mock.patch.dict(sys.modules, {'huggingface_hub': None}):
            pin = hf_datasets.hub_commit('openai/gsm8k')
        self.assertIsNone(pin['sha'])
        self.assertIn('not installed', pin['note'])

    def test_commit_uses_huggingface_hub_dataset_info(self):
        class Info:
            sha = 'a' * 40
            gated = 'auto'
            private = False

        class Api:
            calls = []

            def dataset_info(self, repo, revision=None):
                Api.calls.append((repo, revision))
                return Info()

        fake_module = mock.Mock(HfApi=Api)
        with mock.patch.dict(sys.modules, {'huggingface_hub': fake_module}):
            pin = hf_datasets.hub_commit('org/data', 'v2')
        self.assertEqual(pin, {'sha': 'a' * 40, 'gated': True, 'private': False, 'note': None})
        self.assertEqual(Api.calls, [('org/data', 'v2')])


class TestHttp(unittest.TestCase):
    class Resp:
        def __init__(self, body):
            self.body = body

        def read(self, n=-1):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def http_error(self, code, payload):
        return urllib.error.HTTPError('https://x', code, 'err', {}, io.BytesIO(payload))

    def test_params_are_encoded_and_json_parsed(self):
        seen = {}

        def fake_urlopen(request, timeout=None):
            seen['url'] = request.full_url
            seen['timeout'] = timeout
            return self.Resp(b'{"splits": []}')

        with mock.patch.object(hf_datasets, 'urlopen', fake_urlopen):
            doc = hf_datasets.http_json('https://api/splits', {'dataset': 'a/b', 'x': '1'}, timeout=7)
        self.assertEqual(doc, {'splits': []})
        self.assertEqual(seen['url'], 'https://api/splits?dataset=a%2Fb&x=1')
        self.assertEqual(seen['timeout'], 7)

    def test_http_errors_map_to_clear_messages(self):
        cases = [
            (self.http_error(401, b'{"error": "private or gated"}'), 'gated, private or does not exist'),
            (self.http_error(404, b'{"error": "no such dataset"}'), 'no data for this dataset'),
            (self.http_error(500, b'{"error": "boom"}'), 'datasets server error 500: boom'),
        ]
        for error, fragment in cases:
            with self.subTest(code=error.code):
                with mock.patch.object(hf_datasets, 'urlopen', side_effect=error):
                    with self.assertRaisesRegex(HfDatasetsError, fragment):
                        hf_datasets.http_json('https://api/x')

    def test_network_error_and_invalid_json(self):
        with mock.patch.object(hf_datasets, 'urlopen',
                               side_effect=urllib.error.URLError('offline')):
            with self.assertRaisesRegex(HfDatasetsError, 'cannot reach the Hugging Face datasets server'):
                hf_datasets.http_json('https://api/x')
        with mock.patch.object(hf_datasets, 'urlopen', lambda *a, **k: self.Resp(b'not json')):
            with self.assertRaisesRegex(HfDatasetsError, 'invalid JSON'):
                hf_datasets.http_json('https://api/x')


class TestRows(unittest.TestCase):
    def test_sample_indices_are_deterministic_and_seeded(self):
        a = hf_datasets.sample_indices(1000, 10, 7)
        self.assertEqual(a, hf_datasets.sample_indices(1000, 10, 7))
        self.assertEqual(len(a), 10)
        self.assertEqual(a, sorted(set(a)))
        self.assertNotEqual(a, hf_datasets.sample_indices(1000, 10, 8))
        self.assertEqual(hf_datasets.sample_indices(5, 50, 1), [0, 1, 2, 3, 4])
        self.assertEqual(hf_datasets.sample_indices(5, 3, 1, mode='first'), [0, 1, 2])
        with self.assertRaises(HfDatasetsError):
            hf_datasets.sample_indices(0, 3, 1)
        for bad in (0, -1, hf_datasets.MAX_ROWS + 1, True, '3'):
            with self.subTest(count=bad):
                with self.assertRaises(HfDatasetsError):
                    hf_datasets.sample_indices(10, bad, 1)
        with self.assertRaises(HfDatasetsError):
            hf_datasets.sample_indices(10, 3, 1, mode='random')

    def test_seed_for_is_stable(self):
        seed = hf_datasets.seed_for('openai/gsm8k', 'main', 'test')
        self.assertEqual(seed, hf_datasets.seed_for('openai/gsm8k', 'main', 'test'))
        self.assertNotEqual(seed, hf_datasets.seed_for('openai/gsm8k', 'main', 'train'))

    def test_fetch_rows_groups_runs_and_pages(self):
        hub = FakeHub()
        rows = hf_datasets.fetch_rows('openai/gsm8k', 'main', 'train', [5, 0, 1, 2, 4], fetch=hub)
        self.assertEqual([r['rowIdx'] for r in rows], [0, 1, 2, 4, 5])
        self.assertEqual(rows[0]['row']['question'], 'Q0')
        row_calls = [c for c in hub.calls if c[0] == 'rows']
        # runs: 0-2 (one call) and 4-5 (one call)
        self.assertEqual([(c[1]['offset'], c[1]['length']) for c in row_calls],
                         [(0, 3), (4, 2)])
        hub.calls.clear()
        rows = hf_datasets.fetch_rows('openai/gsm8k', 'main', 'train', list(range(6)), fetch=hub, page=2)
        self.assertEqual([r['rowIdx'] for r in rows], list(range(6)))
        self.assertEqual([c[1]['length'] for c in hub.calls if c[0] == 'rows'], [2, 2, 2])

    def test_fetch_rows_converts_class_labels_and_fails_on_missing(self):
        hub = FakeHub()
        info = inspect('cais/mmlu/all/test', hub)
        rows = hf_datasets.fetch_rows('cais/mmlu', 'all', 'test', [0, 2], fetch=hub,
                                      features=info['features'])
        self.assertEqual([r['row']['answer'] for r in rows], ['B', 'D'])

        def short(url, params=None, timeout=None):
            return {'rows': [{'row_idx': 0, 'row': {'question': 'Q0', 'answer': 'x'}}]}

        with self.assertRaisesRegex(HfDatasetsError, 'row 1 is missing'):
            hf_datasets.fetch_rows('openai/gsm8k', 'main', 'train', [0, 1], fetch=short)
        with self.assertRaisesRegex(HfDatasetsError, 'no rows'):
            hf_datasets.fetch_rows('openai/gsm8k', 'main', 'train', [0], fetch=lambda *a, **k: {})


class TestPromptsAndChecks(unittest.TestCase):
    def setUp(self):
        self.gsm = inspect('openai/gsm8k/main/train', FakeHub())
        self.mmlu = inspect('cais/mmlu/all/test', FakeHub())
        self.alpaca = inspect('tatsu-lab/alpaca', FakeHub())

    def test_render_prompt_field_template_and_choices(self):
        row = {'question': 'What is 2+2?', 'choices': ['3', '4'], 'answer': 'B'}
        self.assertEqual(hf_datasets.render_prompt(row, self.mmlu['features'], prompt_field='question',
                                                   choices_field='choices'),
                         'What is 2+2?\n\nA. 3\nB. 4')
        self.assertEqual(hf_datasets.render_prompt(row, self.mmlu['features'],
                                                   template='{question}\n{choices}',
                                                   choices_field='choices'),
                         'What is 2+2?\nA. 3\nB. 4')
        self.assertEqual(hf_datasets.render_prompt({'instruction': 'Do', 'input': 'this'},
                                                   self.alpaca['features'],
                                                   template='{instruction}\\n\\n{input}'),
                         'Do\n\nthis')
        self.assertEqual(hf_datasets.render_prompt({'instruction': 'Do', 'input': ''},
                                                   self.alpaca['features'],
                                                   template='{instruction}\\n\\n{input}'), 'Do')
        with self.assertRaisesRegex(HfDatasetsError, 'not in this dataset'):
            hf_datasets.render_prompt(row, self.mmlu['features'], template='{missing}')
        with self.assertRaisesRegex(HfDatasetsError, 'empty prompt'):
            hf_datasets.render_prompt({'question': '  '}, self.gsm['features'], prompt_field='question')
        with self.assertRaises(HfDatasetsError):
            hf_datasets.template_fields('{a.__class__}')
        with self.assertRaises(HfDatasetsError):
            hf_datasets.template_fields('{a')
        with self.assertRaises(HfDatasetsError):
            hf_datasets.template_fields('{a:>3}')

    def test_build_check_presets(self):
        gsm_row = {'question': 'q', 'answer': 'So the answer is\n#### 1,319'}
        self.assertEqual(hf_datasets.build_check('number', gsm_row, self.gsm['features'],
                                                 answer_field='answer'),
                         {'type': 'number', 'answer': '1319', 'accept': []})
        self.assertEqual(hf_datasets.build_check('exact', gsm_row, self.gsm['features'],
                                                 answer_field='answer'),
                         {'type': 'exact', 'answer': 'So the answer is\n#### 1,319', 'accept': []})
        self.assertEqual(hf_datasets.build_check('contains', gsm_row, self.gsm['features'],
                                                 answer_field='answer')['type'], 'contains')
        mmlu_row = {'question': 'q', 'choices': ['w', 'x', 'y', 'z'], 'answer': 'C'}
        self.assertEqual(hf_datasets.build_check('choice', mmlu_row, self.mmlu['features'],
                                                 answer_field='answer', choices_field='choices'),
                         {'type': 'choice', 'answer': 'C', 'accept': []})
        self.assertEqual(hf_datasets.build_check('choice', {'choices': ['w', 'x'], 'answer': '1'},
                                                 self.mmlu['features'], answer_field='answer',
                                                 choices_field='choices')['answer'], 'B')
        self.assertIsNone(hf_datasets.build_check('none', mmlu_row, self.mmlu['features']))
        with self.assertRaisesRegex(HfDatasetsError, 'needs an answer field'):
            hf_datasets.build_check('exact', mmlu_row, self.mmlu['features'], answer_field=None)
        with self.assertRaisesRegex(HfDatasetsError, 'no number'):
            hf_datasets.build_check('number', {'answer': 'none here'}, self.gsm['features'],
                                    answer_field='answer')
        with self.assertRaisesRegex(HfDatasetsError, 'not a choice letter'):
            hf_datasets.build_check('choice', {'answer': 'paris'}, self.mmlu['features'],
                                    answer_field='answer')

    def test_new_check_types_validate_and_evaluate(self):
        self.assertIn('number', checks.CHECK_TYPES)
        self.assertIn('choice', checks.CHECK_TYPES)
        self.assertIn('contains', checks.CHECK_TYPES)
        number = checks.validate_spec({'type': 'number', 'answer': '72'})
        self.assertTrue(checks.evaluate(number, '48+24 = 72\n#### 72')['passed'])
        self.assertTrue(checks.evaluate(number, '#### 72.0')['passed'])
        self.assertFalse(checks.evaluate(number, 'I think 72.5')['passed'])
        self.assertFalse(checks.evaluate(number, 'no digits')['passed'])
        self.assertTrue(checks.evaluate({'type': 'number', 'answer': 72}, 'the answer is 72')['passed'])
        self.assertTrue(checks.evaluate({'type': 'number', 'answer': '72', 'accept': ['70']},
                                        'maybe 70')['passed'])
        for bad in ({'type': 'number', 'answer': 'abc'}, {'type': 'number', 'answer': True},
                    {'type': 'number'}, {'type': 'number', 'answer': '1', 'accept': ['x']},
                    {'type': 'number', 'answer': '1', 'command': ['x']}):
            with self.subTest(spec=bad):
                with self.assertRaises(checks.ChecksError):
                    checks.validate_spec(bad)
        choice = checks.validate_spec({'type': 'choice', 'answer': 'b'})
        self.assertEqual(choice['answer'], 'B')
        for text in ('B', 'b', 'The answer is B.', 'Answer: B', '(B)', 'B. 4'):
            with self.subTest(text=text):
                self.assertTrue(checks.evaluate(choice, text)['passed'], text)
        self.assertTrue(checks.evaluate(choice, 'B is right')['passed'])
        self.assertFalse(checks.evaluate(choice, 'The answer is C.')['passed'])
        self.assertFalse(checks.evaluate(choice, '42')['passed'])
        self.assertFalse(checks.evaluate({'type': 'choice', 'answer': 'B'}, 'I think it is c')['passed'])
        for bad in ({'type': 'choice', 'answer': 'BC'}, {'type': 'choice', 'answer': 1},
                    {'type': 'choice', 'answer': 'B', 'accept': ['1']}):
            with self.subTest(spec=bad):
                with self.assertRaises(checks.ChecksError):
                    checks.validate_spec(bad)
        contains = checks.validate_spec({'type': 'contains', 'answer': 'Paris'})
        self.assertTrue(checks.evaluate(contains, 'It is PARIS, France.')['passed'])
        self.assertFalse(checks.evaluate(contains, 'Lyon')['passed'])
        with self.assertRaises(checks.ChecksError):
            checks.validate_spec({'type': 'contains', 'answer': ''})


class TestMaterialize(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_presets_cover_the_shipped_datasets(self):
        ids = [p['id'] for p in hf_datasets.PRESETS]
        self.assertEqual(ids, ['gsm8k', 'mmlu', 'alpaca'])
        self.assertEqual(hf_datasets.preset('gsm8k')['dataset'], 'openai/gsm8k')
        self.assertEqual(hf_datasets.preset('mmlu')['check'], 'choice')
        self.assertEqual(hf_datasets.preset('alpaca')['check'], 'none')
        self.assertIsNone(hf_datasets.preset('nope'))
        for preset in hf_datasets.PRESETS:
            self.assertIn(preset['check'], hf_datasets.CHECK_PRESETS)
            self.assertIn(preset['useAs'], hf_datasets.USE_AS)
            self.assertIn(preset['id'], ('gsm8k', 'mmlu', 'alpaca'))

    def materialize_preset(self, preset_id, out_dir, count=3):
        hub = FakeHub()
        preset = hf_datasets.preset(preset_id)
        info = inspect(f"{preset['dataset']}/{preset['config']}/{preset['split']}", hub)
        return hf_datasets.materialize(
            info, out_dir, count=count, fetch=hub, use_as=preset['useAs'],
            prompt_field=preset['promptField'], template=preset['template'] or None,
            answer_field=preset['answerField'] or None,
            choices_field=preset['choicesField'] or None, check=preset['check'],
            max_tokens=preset['maxTokens']), hub

    def test_gsm8k_number_preset_writes_prompts_workload_and_provenance(self):
        result, hub = self.materialize_preset('gsm8k', self.tmp / 'run')
        prompts_path, workload_path, meta_path = (result['promptsPath'], result['workloadPath'],
                                                  result['metaPath'])
        self.assertTrue(prompts_path.is_file() and workload_path.is_file() and meta_path.is_file())
        self.assertTrue(prompts_path.name.startswith('hf-gsm8k-main-test-3-'))
        self.assertEqual(result['promptCount'], 3)
        self.assertEqual(result['caseCount'], 3)
        entries = refpack.load_prompts_file(prompts_path)
        doc = workloads.load_workload(workload_path)
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        self.assertEqual(len(entries), 3)
        self.assertEqual(doc['caseCount'], 3)
        for entry, case, idx in zip(entries, doc['cases'], meta['rowIndices']):
            self.assertEqual(entry['id'], f'test-{idx}')
            self.assertEqual(entry['prompt'], f'T{idx}')
            self.assertEqual(entry['prompt'], case['prompt'])
            self.assertEqual(case['id'], entry['id'])
            self.assertEqual(case['max_tokens'], 512)
            self.assertEqual(case['check']['type'], 'number')
            self.assertEqual(case['check']['answer'], str(idx + 1))
        self.assertEqual(meta['format'], 'quantcheck-hf-import/1')
        self.assertEqual((meta['dataset'], meta['config'], meta['split']),
                         ('openai/gsm8k', 'main', 'test'))
        self.assertEqual(meta['commit'], fake_commit('openai/gsm8k')['sha'])
        self.assertEqual(len(meta['rowIndices']), 3)
        self.assertEqual(meta['rowIndices'], sorted(set(meta['rowIndices'])))
        self.assertEqual(meta['seed'], hf_datasets.seed_for('openai/gsm8k', 'main', 'test'))
        self.assertEqual(meta['sampling'], 'sample')
        self.assertEqual(meta['check'], 'number')
        for kind, path in (('prompts', prompts_path), ('workload', workload_path)):
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(meta['files'][kind]['sha256'], sha)
            self.assertEqual(meta['files'][kind]['file'], path.name)
        # exactly the sampled rows were fetched, each page at most 100 rows
        row_calls = [c for c in hub.calls if c[0] == 'rows']
        self.assertTrue(row_calls)
        self.assertEqual(sum(c[1]['length'] for c in row_calls), 3)
        self.assertEqual({c[1]['dataset'] for c in row_calls}, {'openai/gsm8k'})
        self.assertEqual({c[1]['split'] for c in row_calls}, {'test'})

    def test_mmlu_choice_preset(self):
        result, _hub = self.materialize_preset('mmlu', self.tmp / 'run', count=4)
        doc = workloads.load_workload(result['workloadPath'])
        self.assertEqual(doc['caseCount'], 4)
        for case in doc['cases']:
            self.assertEqual(case['check']['type'], 'choice')
            self.assertIn(case['check']['answer'], 'ABCD')
            self.assertIn('\nA. w\nB. x\nC. y\nD. z', case['prompt'])
            self.assertEqual(case['max_tokens'], 8)
        meta = json.loads(result['metaPath'].read_text(encoding='utf-8'))
        self.assertEqual(meta['choicesField'], 'choices')
        self.assertEqual(meta['answerField'], 'answer')

    def test_alpaca_prompts_only_preset(self):
        result, _hub = self.materialize_preset('alpaca', self.tmp / 'run', count=2)
        self.assertIsNotNone(result['promptsPath'])
        self.assertIsNone(result['workloadPath'])
        entries = refpack.load_prompts_file(result['promptsPath'])
        meta = json.loads(result['metaPath'].read_text(encoding='utf-8'))
        self.assertEqual(len(entries), 2)
        for entry, idx in zip(entries, meta['rowIndices']):
            expected = f'Do {idx}' + (f'\n\nin {idx}' if idx else '')
            self.assertEqual(entry['prompt'], expected)
        self.assertEqual(meta['check'], 'none')
        self.assertEqual(meta['useAs'], 'prompts')
        self.assertEqual(list(meta['files']), ['prompts'])

    def test_chat_cases_and_sampling_modes(self):
        hub = FakeHub()
        info = inspect('openai/gsm8k/main/train', hub)
        result = hf_datasets.materialize(info, self.tmp / 'chat', count=2, mode='first',
                                         fetch=hub, use_as='problems', prompt_field='question',
                                         answer_field='answer', check='exact', chat=True)
        doc = workloads.load_workload(result['workloadPath'])
        self.assertEqual(doc['cases'][0]['messages'], [{'role': 'user', 'content': 'Q0'}])
        self.assertEqual(doc['cases'][0]['check']['type'], 'exact')
        self.assertEqual(doc['cases'][0]['max_tokens'], hf_datasets.DEFAULT_MAX_TOKENS)
        meta = json.loads(result['metaPath'].read_text(encoding='utf-8'))
        self.assertEqual(meta['rowIndices'], [0, 1])
        self.assertEqual(meta['sampling'], 'first')
        self.assertTrue(meta['chat'])

    def test_files_are_never_overwritten(self):
        result, _hub = self.materialize_preset('gsm8k', self.tmp / 'run')
        prompts_path = result['promptsPath']
        before = (prompts_path.stat().st_mtime_ns, prompts_path.read_bytes())
        again, _hub = self.materialize_preset('gsm8k', self.tmp / 'run')
        self.assertEqual(again['promptsPath'], prompts_path)
        self.assertEqual(before, (prompts_path.stat().st_mtime_ns, prompts_path.read_bytes()))
        # a tampered file with the same name is not overwritten
        prompts_path.write_text('{"prompts": []}', encoding='utf-8')
        with self.assertRaisesRegex(HfDatasetsError, 'cannot write'):
            self.materialize_preset('gsm8k', self.tmp / 'run')
        self.assertEqual(prompts_path.read_text(encoding='utf-8'), '{"prompts": []}')

    def test_different_imports_get_different_files(self):
        hub = FakeHub()
        info = inspect('openai/gsm8k/main/train', hub)
        out = self.tmp / 'run'
        first = hf_datasets.materialize(info, out, count=2, fetch=hub, use_as='prompts',
                                        prompt_field='question')
        second = hf_datasets.materialize(info, out, count=3, fetch=hub, use_as='prompts',
                                         prompt_field='question')
        self.assertNotEqual(first['promptsPath'].name, second['promptsPath'].name)
        self.assertTrue(first['promptsPath'].is_file() and second['promptsPath'].is_file())
        self.assertEqual(len(list(out.iterdir())), 4)   # 2 prompts + 2 meta

    def test_problems_without_check_or_answer_fail_closed(self):
        hub = FakeHub()
        info = inspect('openai/gsm8k/main/train', hub)
        rows = hf_datasets.fetch_rows('openai/gsm8k', 'main', 'train', [0], fetch=hub,
                                      features=info['features'])
        with self.assertRaisesRegex(HfDatasetsError, 'need a check preset'):
            hf_datasets.build_import(info, rows, use_as='problems', prompt_field='question',
                                     check='none')
        with self.assertRaisesRegex(HfDatasetsError, 'needs an answer field'):
            hf_datasets.build_import(info, rows, use_as='both', prompt_field='question',
                                     answer_field=None, check='exact')
        with self.assertRaisesRegex(HfDatasetsError, 'not in this dataset'):
            hf_datasets.build_import(info, rows, use_as='prompts', prompt_field='missing')
        with self.assertRaisesRegex(HfDatasetsError, 'no rows'):
            hf_datasets.build_import(info, [], use_as='prompts', prompt_field='question')
        with self.assertRaisesRegex(HfDatasetsError, 'max_tokens'):
            hf_datasets.build_import(info, rows, use_as='prompts', prompt_field='question',
                                     max_tokens=workloads.MAX_TOKENS + 1)
        with self.assertRaisesRegex(HfDatasetsError, 'row count'):
            hf_datasets.materialize({**info, 'totalRows': None}, self.tmp, fetch=hub,
                                    use_as='prompts', prompt_field='question')

    def test_write_import_is_atomic_per_file(self):
        hub = FakeHub()
        info = inspect('openai/gsm8k/main/train', hub)
        rows = hf_datasets.fetch_rows('openai/gsm8k', 'main', 'train', [0], fetch=hub,
                                      features=info['features'])
        imported = hf_datasets.build_import(info, rows, use_as='both', prompt_field='question',
                                            answer_field='answer', check='number')
        out = self.tmp / 'x'
        written = hf_datasets.write_import(imported, out)
        self.assertEqual(written['meta']['files']['prompts']['count'], 1)
        self.assertEqual(written['meta']['files']['workload']['count'], 1)
        # rebuilding the same import reproduces the same names and reuses the files
        again = hf_datasets.write_import(imported, out)
        self.assertEqual(again['promptsPath'], written['promptsPath'])
        self.assertEqual(again['workloadPath'], written['workloadPath'])


if __name__ == '__main__':
    unittest.main()

"""Regenerate test/fixtures/tui/events.jsonl: a small recorded run for the TUI tests.

Made with the fake binary (test/fake_qc_logits.py), no model and no GPU: three
quants (Q8_0 and Q5_K_M pass, Q3_K_M fails) on two backends ('cuda' with a fake
GPU, 'cpu'), 2 prompts x 6 positions, two outcome presets whose reference answers
come from a first pass, so the quants show near-tie and confident flips,
regressions and device disagreements.

    python test/make_tui_fixture.py
"""
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test'))

import test_cli as tc  # noqa: E402  (mini GGUF writer)
from quantcheck import cli, events, replay  # noqa: E402

OUT = ROOT / 'test' / 'fixtures' / 'tui' / 'events.jsonl'
FAKE = ROOT / 'test' / 'fake_qc_logits.py'
GPU = {'name': 'Fake GPU (fixture)', 'driver': '0.0'}
WORDS = ['<pad>', '<|im_end|>', '<|startoftext|>', '\u010a'] + [
    '\u0120' + w for w in (
        'the quick brown fox jumps over lazy dog and cat sat on mat a small town in north '
        'river runs past old mill where children play every summer day light falls through '
        'tall green trees while birds sing songs of morning sun warm wind blows soft rain '
        'clouds drift slowly').split()]
VOCAB = (WORDS + [f'\u0120w{i}' for i in range(64)])[:64]
PROMPTS = [{'id': 'story', 'prompt': 'Once upon a time'}, {'id': 'river', 'prompt': 'The river'}]
QUANTS = {'Q8_0': 6000, 'Q5_K_M': 4000, 'Q3_K_M': 2000}
ENV = {'FAKE_QC_NOISE': '0.6', 'FAKE_QC_NOISE_MAP': 'Q8_0=0.05,Q5_K_M=0.3,Q3_K_M=1.6',
       'FAKE_QC_ENV_NOISE': '0.08', 'FAKE_QC_STREAM_DELAY': '0.004'}
CONFIG = ('max_kld = 0.03\nmax_confident_flip_rate = 0.1\nmax_outcome_regressions = 0\n'
          '[preset_regressions]\nqa-exact = 1\n')
STEPS = '6'


def write_workloads(answers=None):
    """qa-exact.jsonl and format-regex.jsonl next to the fixture (the replay shows their checks)."""
    qa = []
    for i, q in enumerate(['first word?', 'say a color', 'count to three']):
        answer = (answers or {}).get(f'qa{i}', 'placeholder')
        qa.append({'id': f'qa{i}', 'messages': [{'role': 'user', 'content': q}], 'max_tokens': 4,
                   'check': {'type': 'exact', 'answer': answer}})
    fmt = [{'id': f'fmt{i}', 'prompt': p, 'max_tokens': 4,
            'check': {'type': 'regex', 'pattern': '^[a-p]'}}
           for i, p in enumerate(['Write a word:', 'Another word:', 'One more:'])]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    (OUT.parent / 'qa-exact.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in qa), encoding='utf-8',
                                               newline='\n')
    (OUT.parent / 'format-regex.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in fmt),
                                                   encoding='utf-8', newline='\n')


def run(argv):
    old = dict(os.environ)
    os.environ.update(ENV)
    try:
        with mock.patch('quantcheck.engine.gpu_info', return_value=GPU), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = cli.main(argv)
    finally:
        os.environ.clear()
        os.environ.update(old)
    if code not in (0, 1):
        raise SystemExit(f'run failed with exit {code}:\n{out.getvalue()}')
    return code


def base_args(out):
    return ['run', '--models', 'models.json', '--quants', ','.join(QUANTS), '--prompts', 'prompts.json',
            '--workloads', str(OUT.parent / 'qa-exact.jsonl'), str(OUT.parent / 'format-regex.jsonl'),
            '--out', out, '--k', '8',
            '--steps', STEPS, '--gen-k', '4', '--threads', '4', '--llama-repo', str(ROOT),
            '--build-dir', 'build', '--bin', sys.executable, '--bin', str(FAKE)]


def scrub(value):
    """Machine paths in run_start -> repo-relative placeholders."""
    if isinstance(value, str):
        for path, repl in ((sys.executable, 'python'), (str(ROOT) + os.sep, ''),
                           (ROOT.as_posix() + '/', ''), (str(ROOT), '.'), (ROOT.as_posix(), '.')):
            value = value.replace(path, repl)
        return value.replace('test\\fixtures\\tui\\', 'test/fixtures/tui/').replace(
            'test\\fake_qc_logits.py', 'test/fake_qc_logits.py')
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def main():
    with tempfile.TemporaryDirectory(prefix='qc-tui-fixture-') as tmp:
        os.chdir(tmp)
        tc.write_mini_gguf('LFM3-1.7B-BF16.gguf', pad=9000, vocab=VOCAB)
        for name, pad in QUANTS.items():
            tc.write_mini_gguf(f'LFM3-1.7B-{name}.gguf', pad=pad, vocab=VOCAB)
        Path('prompts.json').write_text(json.dumps({'prompts': PROMPTS}), encoding='utf-8')
        Path('models.json').write_text(json.dumps({
            'model': 'Fake/LFM3-1.7B', 'repo': 'Fake/LFM3-1.7B-GGUF', 'revision': 'fixture',
            'quants': dict({'BF16': {'path': 'LFM3-1.7B-BF16.gguf'}},
                           **{n: {'path': f'LFM3-1.7B-{n}.gguf'} for n in QUANTS})}), encoding='utf-8')
        Path('build').mkdir()
        Path('build/CMakeCache.txt').write_text('GGML_CUDA:BOOL=ON\n', encoding='utf-8')
        Path('quantcheck.toml').write_text(CONFIG, encoding='utf-8')
        write_workloads()
        run(base_args('pass1') + ['--backend', 'cpu'])
        answers = {e['id']: e['refText'] for e in replay.load_events('pass1/events.jsonl')
                   if e['type'] == 'case' and e['preset'] == 'qa-exact'}
        write_workloads(answers)
        code = run(base_args('run') + ['--backends', 'cuda,cpu', '--config', 'quantcheck.toml'])
        evs = replay.load_events(Path('run') / events.EVENTS_FILE)
        evs[0] = dict(evs[0], provenance=scrub(evs[0]['provenance']))
        os.chdir(ROOT)
    replay.check_sequence(evs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        for ev in evs:
            f.write(json.dumps(ev, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    kinds = [e['type'] for e in evs]
    print(f'wrote {OUT.relative_to(ROOT)}: {len(evs)} events, {kinds.count("position")} positions, '
          f'{kinds.count("case")} cases, exit {code}, {OUT.stat().st_size} bytes')
    for e in evs:
        if e['type'] == 'quant_summary':
            print(f"  {e['quant']:7} {e['backend']:4} agree {e['agree']}/{e['positions']} "
                  f"kld {e['meanKld']:.4f} near {e['nearTie']} conf {e['confident']}")
    v = evs[-1]
    print(f"  verdict passed={v['passed']} smallest={v['smallestQuant']} "
          + '; '.join(f"{q}: {len(r['failures'])} failures" for q, r in v['quants'].items()))
    for e in evs:
        if e['type'] == 'case' and e['class'] != 'unchanged_pass':
            print(f"  case {e['quant']} {e['backend']} {e['preset']}/{e['id']}: {e['class']}")


if __name__ == '__main__':
    main()

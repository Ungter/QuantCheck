"""Record the demo: stock and screened llama.cpp generate the same text (roadmap step 8).

Runs the patched llama_greedy twice — dense (screening off) and screened
(CERTHEAD_SCREEN=1) — on the first prompts of the LFM3 fixture set, checks the
greedy token IDs are identical, decodes both to text with the HF tokenizer and
writes docs/results/demo-transcript.md.

Validation (tools/llama_greedy_check.py) runs before the transcript is written:
expected prompt IDs and step counts, a full-row step-0 marker for the dense run
and a one-finite-logit marker for the screened run (stock llama.cpp never passes
as screened), equal finite step-0 scores and identical token IDs. Failure exits 1
with `validation failed: …`; --validation-out writes the JSON report either way.
Threads: CERTHEAD_THREADS (inherited by llama_greedy, default 24).

Usage: python tools/gguf_demo.py [--gguf PATH] [--prompts 3] [--steps 24] [--validation-out PATH]
"""
import argparse
import subprocess
from pathlib import Path

import llama_greedy_check as check


def run(bin_path, gguf, steps, prompts, screen, prompt_ids=None, vocab=None, threads=None,
        threads_explicit=False):
    """One llama_greedy run -> (runs, validation report)."""
    res = subprocess.run(check.greedy_command(bin_path, gguf, steps, prompts), capture_output=True,
                         env=check.greedy_env(screen))
    return check.check_greedy_output(
        res.stdout.decode('utf-8', errors='replace'), res.returncode, mode='screen' if screen else 'dense',
        steps=steps, prompts=prompts, prompt_ids=prompt_ids, vocab=vocab,
        stderr_text=res.stderr.decode('utf-8', errors='replace'), threads=threads,
        threads_explicit=threads_explicit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='cache/gguf/LFM3-1.7B-Q4_K_M.gguf')
    ap.add_argument('--meta', default='cache/lfm3/meta.json')
    ap.add_argument('--bin', default='build/llama_greedy')
    ap.add_argument('--prompts', type=check.positive_int, default=3)
    ap.add_argument('--steps', type=check.steps_arg, default=24)
    ap.add_argument('--out', default='docs/results/demo-transcript.md')
    ap.add_argument('--validation-out', help='write the JSON validation report here (pass or fail)')
    args = ap.parse_args()
    try:
        threads, meta, prompts, prompt_ids = check.prepare(args)
    except ValueError as exc:
        ap.error(str(exc))
    common = dict(prompt_ids=prompt_ids, vocab=meta.get('v'), threads=threads['requested'],
                  threads_explicit=threads['explicit'])
    dense, dense_rep = run(args.bin, args.gguf, args.steps, prompts, screen=False, **common)
    screen, screen_rep = run(args.bin, args.gguf, args.steps, prompts, screen=True, **common)
    pair = (check.compare_pair(dense, screen, require_identical=True)
            if dense_rep['ok'] and screen_rep['ok'] else None)
    report = check.combine(dense=dense_rep, screen=screen_rep, pair=pair)
    report['threads'] = check.thread_summary(threads, dense_rep, screen_rep)
    check.require(report, args.validation_out)
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        snapshot_download(meta['model'], revision=meta['revision'], cache_dir='cache/hf',
                          allow_patterns=['tokenizer.json', 'tokenizer_config.json',
                                          'special_tokens_map.json', 'config.json',
                                          'generation_config.json', 'model.safetensors']),
        local_files_only=True)
    lines = [
        '# CertHead demo transcript — stock vs screened llama.cpp',
        '',
        f"Official `LFM3-1.7B-Q4_K_M.gguf` (revision `cd0c74c575b5c416f3011b5b4c298077f26ca8c2`),",
        f"pinned llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841` with the CertHead patch",
        f"(`CERTHEAD_SCREEN=1`). {args.prompts} prompts x {args.steps} greedy steps; the screened",
        'run reads the same file, screens the tied Q6_K head and rescores the survivors with',
        "llama.cpp's own Q6_K x Q8_K kernel.",
        '',
    ]
    for i, (d, s) in enumerate(zip(dense, screen)):
        lines += [
            f"## Prompt {i + 1}",
            '',
            '```',
            prompts[i],
            '```',
            '',
            f"- dense: {tok.decode(d['tokens'])!r}",
            f"- screened: {tok.decode(s['tokens'])!r}",
            f"- identical token IDs: {d['tokens'] == s['tokens']} ({len(d['tokens'])} tokens)",
            '',
        ]
    lines += [
        'All screened runs returned the stock greedy token sequence.',
        '',
    ]
    Path(args.out).write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

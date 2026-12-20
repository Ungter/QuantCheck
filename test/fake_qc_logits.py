"""Fake build/bin/qc_logits for quantcheck tests (no model, no llama.cpp).

Same CLI and JSONL format as tools/qc_logits.cpp:
  python test/fake_qc_logits.py --mode gen|force --model <m> --prompts <file>
         --out <out.jsonl> [--k 32] [--steps 64] [--chat]

Synthetic logits are deterministic in (prompt ids, position). A model whose
path contains 'BF16' (or FAKE_QC_REF) is the reference; any other model gets
per-token Gaussian noise (FAKE_QC_NOISE, default 0.6), so quant results mostly
agree with the reference and flip occasionally.

Behaviour knobs (environment):
  FAKE_QC_VOCAB       vocabulary size (default 64)
  FAKE_QC_NOISE       logit noise added for non-reference models (default 0.6)
  FAKE_QC_NOISE_MAP   per-model noise NAME=N,... (first NAME contained in the model path
                      wins over FAKE_QC_NOISE; TUI fixture: Q8_0=0.15,Q3_K_M=1.5)
  FAKE_QC_ENV_NOISE   logit jitter seeded by (threads, n_gpu_layers), all models
                      (default 0): simulates thread/backend rounding
  FAKE_QC_GEN_NOISE   logit jitter applied only in gen mode (default 0): simulates
                      incremental (gen) vs batched (force) rounding
  FAKE_QC_STREAM_DELAY  seconds to sleep after each flushed output line (default 0:
                      write the file in one go); simulates qc_logits streaming
  FAKE_QC_FAULT       comma list of injected faults, see FAULTS
"""
import hashlib
import json
import math
import os
import random
import re
import sys
import time

DEFAULT_VOCAB = 64
DEFAULT_NOISE = 0.6
FAULTS = {
    'exit1',              # write everything, then exit 1
    'truncate',           # drop the end line
    'short_pos',          # drop the last pos line of prompt 0
    'threads_header',     # header threads = requested + 1
    'ngl_ignored',        # header reports n_gpu_layers=0 whatever QC_NGL says
    'no_stderr_header',   # omit the stderr header line
    'bad_tool',           # wrong tool version
    'nan_lse',            # lse = nan on the first position
    'unsorted_lp',        # swap the first two log-probs (order violation)
    'positive_lp',        # top-1 log-prob > 0
    'dup_topk',           # duplicate id in top-k
    'ref_fields_in_gen',  # gen pos line carries ref_logprob
    'missing_ref_fields', # force pos line without ref_logprob/ref_rank
    'wrong_ref_token',    # force output token differs from the reference token
    'short_ref_pos',      # drop the last force pos line of prompt 0
    'wrong_prompt_ids',   # prompt ids shifted by one
    'wrong_pos_order',    # pos lines out of order
    'stale_header',       # omit no_bos/stop_eog from the JSON header
    'missing_gen_text',   # omit the gen_text lines
    'crash_mid',          # write half of the lines and part of the next one, then exit 3
}


def tokenize(text, vocab=DEFAULT_VOCAB):
    """Deterministic prompt ids (tests build prompt_ids with this)."""
    return [(ord(c) * 7 + i) % vocab for i, c in enumerate(text)] or [0]


def fake_detokenize(tokens):
    """Deterministic text for a generated token sequence."""
    return ''.join(chr(97 + (t % 26)) for t in tokens)


def format_chat(text):
    return f'<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n'


def _seed(*parts):
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return int(hashlib.sha256(blob).hexdigest()[:16], 16)


def logits_for(prompt_ids, pos, vocab, noise=None, jitter=None):
    rng = random.Random(_seed(list(prompt_ids), pos))
    base = [rng.gauss(0.0, 3.0) for _ in range(vocab)]
    if noise:
        rng2 = random.Random(_seed('noise', list(prompt_ids), pos))
        base = [b + rng2.gauss(0.0, noise) for b in base]
    if jitter:
        amount, key = jitter
        rng3 = random.Random(_seed('jitter', key, list(prompt_ids), pos))
        base = [b + rng3.gauss(0.0, amount) for b in base]
    return base


def row_stats(logits, k, ref=None):
    n = len(logits)
    mx = max(logits)
    lse = mx + math.log(sum(math.exp(x - mx) for x in logits))
    order = sorted(range(n), key=lambda i: (-logits[i], i))
    ids = order[:k]
    lps = [logits[i] - lse for i in ids]
    stats = {'lse': lse, 'margin': logits[order[0]] - logits[order[1]], 'ids': ids, 'lps': lps,
             'top1': order[0]}
    if ref is not None:
        stats['ref_logprob'] = logits[ref] - lse
        stats['ref_rank'] = 1 + sum(1 for x in logits if x > logits[ref])
    return stats


def _dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def render(argv, env):
    """-> (returncode, stderr) writing the JSONL file named by --out."""
    faults = {f for f in env.get('FAKE_QC_FAULT', '').split(',') if f}
    unknown = faults - FAULTS
    if unknown:
        return 3, f'fake: unknown faults {sorted(unknown)}\n'
    opts = {'--mode': None, '--model': None, '--prompts': None, '--out': None,
            '--k': str(32), '--steps': str(64)}
    chat = False
    no_bos = False
    stop_eog = False
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--chat':
            chat = True
            i += 1
            continue
        if a == '--no-bos':
            no_bos = True
            i += 1
            continue
        if a == '--stop-eog':
            stop_eog = True
            i += 1
            continue
        if a not in opts:
            return 1, f"unknown argument '{a}'\n"
        if i + 1 >= len(argv):
            return 1, f'{a} needs a value\n'
        opts[a] = argv[i + 1]
        i += 2
    mode, model, prompts_path, out_path = opts['--mode'], opts['--model'], opts['--prompts'], opts['--out']
    if mode not in ('gen', 'force') or not model or not prompts_path or not out_path:
        return 1, 'usage: qc_logits --mode gen|force --model <m> --prompts <f> --out <o>\n'
    if stop_eog and mode != 'gen':
        return 1, '--stop-eog is only valid in gen mode\n'
    if not re.fullmatch(r'[0-9]+', opts['--k']) or int(opts['--k']) < 1:
        return 1, f"invalid --k '{opts['--k']}'\n"
    k = int(opts['--k'])
    if not re.fullmatch(r'[0-9]+', opts['--steps']) or not 1 <= int(opts['--steps']) <= 1024:
        return 1, f"invalid --steps '{opts['--steps']}'\n"
    default_steps = int(opts['--steps'])

    threads_env = env.get('QC_THREADS')
    source = 'QC_THREADS'
    if threads_env is None:
        threads_env = env.get('CERTHEAD_THREADS')
        source = 'CERTHEAD_THREADS'
    if threads_env is not None and (not re.fullmatch(r'[0-9]+', threads_env) or not 1 <= int(threads_env) <= 512):
        return 1, f"invalid {source}='{threads_env}': expected an integer in 1..512\n"
    ngl_env = env.get('QC_NGL')
    if ngl_env is not None and (not re.fullmatch(r'[0-9]+', ngl_env) or not 0 <= int(ngl_env) <= 999):
        return 1, f"invalid QC_NGL='{ngl_env}': expected an integer in 0..999\n"
    ngl = int(ngl_env) if ngl_env is not None else 0
    if 'ngl_ignored' in faults:
        ngl = 0
    threads = int(threads_env) if threads_env is not None else 24
    shown_threads = threads + 1 if 'threads_header' in faults else threads

    vocab = int(env.get('FAKE_QC_VOCAB', DEFAULT_VOCAB))
    if k > vocab:
        return 1, f'--k {k} exceeds n_vocab {vocab}\n'
    noise = 0.0 if ('BF16' in model or env.get('FAKE_QC_REF')) else float(env.get('FAKE_QC_NOISE', DEFAULT_NOISE))
    if noise:
        for item in env.get('FAKE_QC_NOISE_MAP', '').split(','):
            name, sep, value = item.partition('=')
            if not sep:
                continue
            try:
                amount = float(value)
            except ValueError:
                return 1, f"invalid FAKE_QC_NOISE_MAP entry '{item}': expected NAME=NUMBER\n"
            if name.strip() and name.strip() in model:
                noise = amount
                break
    knobs = {}
    for name in ('FAKE_QC_ENV_NOISE', 'FAKE_QC_GEN_NOISE'):
        raw = env.get(name, '0')
        try:
            val = float(raw)
        except ValueError:
            return 1, f"invalid {name}='{raw}': expected a number\n"
        if not (math.isfinite(val) and val >= 0.0):
            return 1, f"invalid {name}='{raw}': expected a number >= 0\n"
        knobs[name] = val

    def jitter_for(mode_name):
        amount = knobs['FAKE_QC_ENV_NOISE'] + (knobs['FAKE_QC_GEN_NOISE'] if mode_name == 'gen' else 0.0)
        if amount <= 0.0:
            return None
        return (amount, f'{threads}-{ngl}' + ('-gen' if mode_name == 'gen' else ''))
    raw_delay = env.get('FAKE_QC_STREAM_DELAY', '0')
    try:
        delay = float(raw_delay)
    except ValueError:
        return 1, f"invalid FAKE_QC_STREAM_DELAY='{raw_delay}': expected a number\n"
    if not (math.isfinite(delay) and delay >= 0.0):
        return 1, f"invalid FAKE_QC_STREAM_DELAY='{raw_delay}': expected a number >= 0\n"
    eog_step = env.get('FAKE_QC_EOG_STEP')
    eog_id = env.get('FAKE_QC_EOG_ID', '0')
    if eog_step is not None and not re.fullmatch(r'[0-9]+', eog_step):
        return 1, f"invalid FAKE_QC_EOG_STEP='{eog_step}'\n"
    if not re.fullmatch(r'-?[0-9]+', eog_id):
        return 1, f"invalid FAKE_QC_EOG_ID='{eog_id}'\n"
    eog_step = int(eog_step) if eog_step is not None else None
    eog_id = int(eog_id)

    try:
        with open(prompts_path, 'r', encoding='utf-8') as f:
            spec = json.load(f)
        entries = spec['prompts']
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return 1, f'cannot read prompts file: {exc}\n'
    if not isinstance(entries, list) or not entries:
        return 1, 'prompts must be a non-empty list\n'

    lines = []
    header = {
        'type': 'header',
        'tool': 'qc_logits/0' if 'bad_tool' in faults else 'qc_logits/1',
        'mode': mode, 'model': model, 'k': k, 'chat': chat, 'chat_template': True,
        'threads': shown_threads, 'threads_batch': shown_threads, 'threads_source': source,
        'n_ctx': 1024, 'n_vocab': vocab,
        'backend': 'CUDA' if ngl > 0 else 'CPU', 'n_gpu_layers': ngl,
        'device': 'Fake CUDA Device' if ngl > 0 else '-',
    }
    if 'stale_header' not in faults:
        header['no_bos'] = no_bos
        header['stop_eog'] = stop_eog
    lines.append(_dumps(header))
    backend = 'CUDA' if ngl > 0 else 'CPU'
    err = []
    if 'no_stderr_header' not in faults:
        err.append(f'qc_logits: threads={shown_threads} threads_batch={shown_threads} source={source} '
                   f'n_ctx=1024 n_vocab={vocab} backend={backend} n_gpu_layers={ngl} '
                   f'device={"Fake CUDA Device" if ngl > 0 else "-"} mode={mode} k={k} chat={1 if chat else 0}')

    total = 0
    first = True
    for pi, entry in enumerate(entries):
        if not isinstance(entry, dict):
            return 1, f'prompts[{pi}] must be an object\n'
        if 'prompt_ids' in entry:
            prompt_ids = [int(t) for t in entry['prompt_ids']]
            text = entry.get('prompt')
        elif 'prompt' in entry:
            text = entry['prompt']
            rendered = format_chat(text) if chat else text
            prompt_ids = tokenize(rendered, vocab)
        else:
            return 1, f'prompts[{pi}]: needs prompt or prompt_ids\n'
        if not prompt_ids:
            return 1, f'prompts[{pi}]: empty prompt\n'
        if pi == 0 and 'wrong_prompt_ids' in faults:
            prompt_ids = [(t + 1) % vocab for t in prompt_ids]
        if mode == 'gen':
            steps = int(entry.get('steps', default_steps))
            if not 1 <= steps <= 1024:
                return 1, f'prompts[{pi}].steps out of range\n'
            gen_tokens = []
            for s in range(steps):
                st = row_stats(logits_for(prompt_ids, s, vocab, noise, jitter_for('gen')), k)
                tok = st['top1']
                if stop_eog and eog_step is not None and s == eog_step:
                    tok = eog_id
                gen_tokens.append(tok)
                if stop_eog and tok == eog_id:
                    break
            prompt_line = {'type': 'prompt', 'index': pi, 'id': str(entry.get('id', f'p{pi}')),
                           'n_prompt': len(prompt_ids), 'n_positions': len(gen_tokens),
                           'steps': steps, 'chat': chat, 'prompt_ids': prompt_ids}
            if chat and text is not None:
                prompt_line['text'] = format_chat(text)
            lines.append(_dumps(prompt_line))
            for s, tok in enumerate(gen_tokens):
                st = row_stats(logits_for(prompt_ids, s, vocab, noise, jitter_for('gen')), k)
                pos_line = {'type': 'pos', 'prompt': pi,
                            'pos': (len(gen_tokens) - 1 - s) if (pi == 0 and 'wrong_pos_order' in faults and s == 0) else s,
                            'token': tok,
                            'lse': st['lse'], 'margin': st['margin'],
                            'topk_ids': list(st['ids']), 'topk_logprobs': list(st['lps'])}
                if first and 'nan_lse' in faults:
                    pos_line['lse'] = float('nan')
                if first and 'unsorted_lp' in faults:
                    pos_line['topk_logprobs'][0], pos_line['topk_logprobs'][1] = (
                        pos_line['topk_logprobs'][1], pos_line['topk_logprobs'][0])
                if first and 'positive_lp' in faults:
                    pos_line['topk_logprobs'][0] = 0.5
                if first and 'dup_topk' in faults:
                    pos_line['topk_ids'][1] = pos_line['topk_ids'][0]
                if first and 'ref_fields_in_gen' in faults:
                    pos_line['ref_logprob'] = -1.0
                    pos_line['ref_rank'] = 1
                first = False
                if pi == 0 and s == len(gen_tokens) - 1 and 'short_pos' in faults:
                    continue
                lines.append(_dumps(pos_line))
                total += 1
            if 'missing_gen_text' not in faults:
                lines.append(_dumps({'type': 'gen_text', 'prompt': pi, 'tokens': len(gen_tokens),
                                     'text': fake_detokenize(gen_tokens)}))
            continue
        ref = entry.get('reference')
        if not isinstance(ref, list) or not ref:
            return 1, f'prompts[{pi}]: force mode needs a non-empty reference\n'
        ref = [int(t) for t in ref]
        steps = len(ref)
        prompt_line = {'type': 'prompt', 'index': pi, 'id': str(entry.get('id', f'p{pi}')),
                       'n_prompt': len(prompt_ids), 'n_positions': steps,
                       'chat': chat, 'prompt_ids': prompt_ids}
        lines.append(_dumps(prompt_line))
        for s in range(steps):
            tok = ref[s]
            st = row_stats(logits_for(prompt_ids, s, vocab, noise, jitter_for('force')), k, ref=tok)
            pos_line = {'type': 'pos', 'prompt': pi,
                        'pos': (steps - 1 - s) if (pi == 0 and 'wrong_pos_order' in faults and s == 0) else s,
                        'token': (tok + 1) % vocab if (pi == 0 and 'wrong_ref_token' in faults) else tok,
                        'lse': st['lse'], 'margin': st['margin'],
                        'topk_ids': list(st['ids']), 'topk_logprobs': list(st['lps'])}
            if first and 'nan_lse' in faults:
                pos_line['lse'] = float('nan')
            if first and 'unsorted_lp' in faults:
                pos_line['topk_logprobs'][0], pos_line['topk_logprobs'][1] = (
                    pos_line['topk_logprobs'][1], pos_line['topk_logprobs'][0])
            if first and 'positive_lp' in faults:
                pos_line['topk_logprobs'][0] = 0.5
            if first and 'dup_topk' in faults:
                pos_line['topk_ids'][1] = pos_line['topk_ids'][0]
            if 'missing_ref_fields' not in faults:
                pos_line['ref_logprob'] = st['ref_logprob']
                pos_line['ref_rank'] = st['ref_rank']
            first = False
            if pi == 0 and s == steps - 1 and ('short_pos' in faults or 'short_ref_pos' in faults):
                continue
            lines.append(_dumps(pos_line))
            total += 1
    if 'truncate' not in faults:
        lines.append(_dumps({'type': 'end', 'prompts': len(entries), 'positions': total}))
    err_text = '\n'.join(err) + '\n' if err else ''
    crash = 'crash_mid' in faults
    if delay == 0.0 and not crash:
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        return (1 if 'exit1' in faults else 0), err_text
    keep = lines[:max(1, len(lines) // 2)] if crash else lines
    with open(out_path, 'w', encoding='utf-8') as f:
        for line in keep:
            f.write(line + '\n')
            f.flush()
            if delay:
                time.sleep(delay)
        if crash:
            f.write(lines[len(keep)][:12])   # torn line, no newline
            f.flush()
    if crash:
        return 3, err_text + 'fake: crashed mid-stream\n'
    return (1 if 'exit1' in faults else 0), err_text


def main(argv):
    rc, err = render(argv[1:], os.environ)
    sys.stderr.write(err)
    return rc


if __name__ == '__main__':
    sys.exit(main(sys.argv))

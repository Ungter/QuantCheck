"""Fake build/bin/llama_greedy for wrapper regression tests (no model, no llama.cpp).

Same argv and output format as tools/llama_greedy.cpp:
  python test/fake_llama_greedy.py <model.gguf> <steps> <prompt> [<prompt> ...]
Honours CERTHEAD_SCREEN=1 / CERTHEAD_AUDIT / QC_THREADS (CERTHEAD_THREADS
alias) / QC_NGL like the current binary, including the backend/n_gpu_layers/
device fields of the stderr header. Behaviour knobs (environment):
  FAKE_LLAMA_KIND   patched (default) | stock (ignores CERTHEAD_SCREEN: dense row,
                    no audit lines) | legacy (no stderr threads header)
  FAKE_LLAMA_VOCAB  vocabulary size (default 64)
  FAKE_LLAMA_FAULT  comma list of injected faults, see FAULTS
"""
import os
import re
import sys

DEFAULT_VOCAB = 64
FAULTS = {
    'exit1',                 # print everything, then exit 1
    'nan_score',             # step0 score=nan
    'inf_score',             # step0 score=inf
    'missing_step0',         # no step0 line for prompt 0
    'short_tokens',          # one token fewer than requested for prompt 0
    'wrong_ids',             # prompt 0 IDs shifted by one
    'wrong_label',           # prompt 0 labelled 1
    'best_mismatch',         # step0 best != first token
    'partial_row',           # step0 finite count of a dense row is vocab - 1
    'screen_differs',        # screened tokens differ from dense at the last step
    'screen_score',          # screened step0 score differs from dense
    'violation',             # one audit row with violations=1 (pick still correct)
    'pick_mismatch',         # one audit row with pickok=0 (no violations)
    'audit_nan',             # one audit row with maxratio=nan
    'audit_missing',         # one audit row missing
    'audit_token',           # audited pick differs from the stdout token
    'threads_header',        # header reports a different thread count
    'threads_ignored',       # binary ignores QC_THREADS (fixed 24, source=default)
    'ngl_ignored',           # header reports n_gpu_layers=0 regardless of QC_NGL
}


def tokenize(prompt, vocab=DEFAULT_VOCAB):
    """Deterministic prompt IDs (tests build meta promptIds with this)."""
    return [(ord(c) * 7 + i) % vocab for i, c in enumerate(prompt)] or [0]


def greedy_tokens(ids, steps, vocab=DEFAULT_VOCAB):
    base = sum(ids)
    return [(base + 5 * s + 1) % vocab for s in range(steps)]


def render(prompts, steps, env):
    """-> (stdout, stderr, returncode) for one fake run."""
    kind = env.get('FAKE_LLAMA_KIND', 'patched')
    vocab = int(env.get('FAKE_LLAMA_VOCAB', DEFAULT_VOCAB))
    faults = {f for f in env.get('FAKE_LLAMA_FAULT', '').split(',') if f}
    unknown = faults - FAULTS
    if unknown:
        return '', f'fake: unknown faults {sorted(unknown)}\n', 3
    if not re.fullmatch(r'[0-9]+', steps) or not 1 <= int(steps) <= 1024:
        return '', f"invalid steps '{steps}': expected an integer in 1..1024\n", 1
    steps = int(steps)
    threads_env = env.get('QC_THREADS')
    threads_source = 'QC_THREADS'
    if threads_env is None:
        threads_env = env.get('CERTHEAD_THREADS')
        threads_source = 'CERTHEAD_THREADS'
    if threads_env is not None and (not re.fullmatch(r'[0-9]+', threads_env) or not 1 <= int(threads_env) <= 512):
        return '', f"invalid {threads_source}='{threads_env}': expected an integer in 1..512\n", 1
    ngl_env = env.get('QC_NGL')
    if ngl_env is not None and (not re.fullmatch(r'[0-9]+', ngl_env) or not 0 <= int(ngl_env) <= 999):
        return '', f"invalid QC_NGL='{ngl_env}': expected an integer in 0..999\n", 1
    ngl = int(ngl_env) if ngl_env is not None else 0
    if 'threads_ignored' in faults:
        threads_env = None
    if 'ngl_ignored' in faults:
        ngl = 0
    threads = int(threads_env) if threads_env is not None else 24
    screen = kind != 'stock' and env.get('CERTHEAD_SCREEN') == '1'
    audit = screen and 'CERTHEAD_AUDIT' in env
    out, err = [], []
    if kind != 'legacy':
        shown = threads + 1 if 'threads_header' in faults else threads
        source = threads_source if threads_env is not None else 'default'
        err.append(f'llama_greedy: threads={shown} threads_batch={shown} source={source} '
                   f'n_ctx=1024 n_vocab={vocab} '
                   f'backend={"CUDA" if ngl > 0 else "CPU"} n_gpu_layers={ngl} '
                   f'device={"Fake CUDA Device" if ngl > 0 else "-"}')
    for pi, prompt in enumerate(prompts):
        first = pi == 0
        ids = tokenize(prompt, vocab)
        if first and 'wrong_ids' in faults:
            ids = [(t + 1) % vocab for t in ids]
        toks = greedy_tokens(tokenize(prompt, vocab), steps, vocab)
        if screen and 'screen_differs' in faults and steps > 1:
            toks[-1] = (toks[-1] + 1) % vocab
        if first and 'short_tokens' in faults:
            toks = toks[:-1]
        label = 1 if first and 'wrong_label' in faults else pi
        out.append(f'prompt {label} ids:' + ''.join(f' {t}' for t in ids))
        out.append('tokens:' + ''.join(f' {t}' for t in toks))
        score = '1.2345678'
        if screen and 'screen_score' in faults:
            score = '1.2345700'
        if 'nan_score' in faults:
            score = 'nan'
        if 'inf_score' in faults:
            score = 'inf'
        finite = 1 if screen else (vocab - 1 if 'partial_row' in faults else vocab)
        best = toks[0] if toks else 0
        if first and 'best_mismatch' in faults:
            best = (best + 1) % vocab
        if not (first and 'missing_step0' in faults):
            out.append(f'step0: best={best} score={score} finite={finite}')
        if audit:
            for s, t in enumerate(toks):
                last = pi == len(prompts) - 1 and s == len(toks) - 1
                if last and 'audit_missing' in faults:
                    continue
                pick = (t + 1) % vocab if last and 'audit_token' in faults else t
                pickok = 0 if last and 'pick_mismatch' in faults else 1
                viol = 1 if last and 'violation' in faults else 0
                ratio = 'nan' if last and 'audit_nan' in faults else '0.100000'
                err.append(f'certhead: seed={pick} pick={pick} dense={pick} pickok={pickok} survivors=3 '
                           f'fallback=0 violations={viol} maxratio={ratio}')
    rc = 1 if 'exit1' in faults else 0
    return '\n'.join(out) + '\n', '\n'.join(err) + '\n', rc


def main(argv):
    if len(argv) < 4:
        sys.stderr.write(f'usage: {argv[0]} model.gguf steps prompt...\n')
        return 1
    out, err, rc = render(argv[3:], argv[2], os.environ)
    sys.stdout.write(out)
    sys.stderr.write(err)
    return rc


if __name__ == '__main__':
    sys.exit(main(sys.argv))

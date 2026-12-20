"""Local Transformers / EXL3 engine speaking the qc_logits JSONL protocol.

Run as ``python -m quantcheck.hf_logits`` with the same flags, environment
(QC_THREADS / CERTHEAD_THREADS, QC_NGL) and JSONL output as tools/qc_logits.cpp.
Model paths are directories: quantcheck.checkpoints.runtime_for(path) selects
'transformers' (AutoModelForCausalLM, local safetensors, no remote code or
pickle) or 'exllamav3' (quantcheck.exl3.Exl3Model, CUDA only);
quantcheck.checkpoints.tokenizer_for(path) supplies the local Transformers-style
tokenizer used for both runtimes.

The header carries two extra fields over qc_logits: 'runtime'
('transformers' | 'exllamav3'), 'runtime_version' and 'torch_version'.
"""
import json
import math
import os
import re
import sys

try:
    import torch
except ImportError:  # optional dependency; reported when a run needs it
    torch = None

TOOL_VERSION = 'qc_logits/1'
PROG = 'quantcheck.hf_logits'
MODES = ('gen', 'force')
RUNTIMES = ('transformers', 'exllamav3')
DEFAULT_THREADS = 24
MAX_THREADS = 512
MAX_NGL = 999
DEFAULT_K = 32
DEFAULT_STEPS = 64
MAX_K = 1000000
N_CTX = 1024
THREADS_ENV = 'QC_THREADS'
THREADS_ENV_ALIAS = 'CERTHEAD_THREADS'
NGL_ENV = 'QC_NGL'
USAGE = ('usage: %s --mode gen|force --model <model dir> --prompts <file.json> '
         '--out <out.jsonl> [--k 32] [--steps 64] [--chat] [--no-bos] [--stop-eog]')


class HfError(RuntimeError):
    """Invalid request, model or runtime state; the CLI prints it and exits 1."""


# ---------------------------------------------------------------- request parsing

def _positive(text, hi, flag, expected):
    if not isinstance(text, str) or not re.fullmatch(r'[0-9]+', text) or not 1 <= int(text) <= hi:
        raise HfError(f"invalid {flag} '{text}': expected {expected}")
    return int(text)


def parse_args(argv):
    """CLI flags of tools/qc_logits.cpp -> request dict. Fail closed."""
    opts = {'mode': None, 'model': None, 'prompts': None, 'out': None, 'k': DEFAULT_K,
            'steps': None, 'chat': False, 'no_bos': False, 'stop_eog': False}
    i, n = 0, len(argv)
    while i < n:
        a = argv[i]
        if a in ('--mode', '--model', '--prompts', '--out', '--k', '--steps'):
            if i + 1 >= n:
                raise HfError(f'{PROG}: {a} needs a value')
            i += 1
            v = argv[i]
            if a == '--k':
                opts['k'] = _positive(v, MAX_K, '--k', 'a positive integer')
            elif a == '--steps':
                opts['steps'] = _positive(v, N_CTX, '--steps', f'an integer in 1..{N_CTX}')
            else:
                opts[a[2:]] = v
        elif a == '--chat':
            opts['chat'] = True
        elif a == '--no-bos':
            opts['no_bos'] = True
        elif a == '--stop-eog':
            opts['stop_eog'] = True
        else:
            raise HfError(f"unknown argument '{a}'")
        i += 1
    if opts['mode'] not in MODES:
        raise HfError(USAGE % PROG)
    if opts['mode'] == 'force' and opts['stop_eog']:
        raise HfError('--stop-eog is only valid in gen mode')
    if not opts['model'] or not opts['prompts'] or not opts['out']:
        raise HfError(USAGE % PROG)
    return opts


def parse_env(env):
    """QC_THREADS / CERTHEAD_THREADS and QC_NGL -> (threads, ngl, threads_source)."""
    value = env.get(THREADS_ENV)
    source = THREADS_ENV
    if value is None:
        value = env.get(THREADS_ENV_ALIAS)
        source = THREADS_ENV_ALIAS
    if value is None:
        threads, source = DEFAULT_THREADS, 'default'
    else:
        if not re.fullmatch(r'[0-9]+', value) or not 1 <= int(value) <= MAX_THREADS:
            raise HfError(f"invalid {source}='{value}': expected an integer in 1..{MAX_THREADS} "
                          f'(unset for the default {DEFAULT_THREADS})')
        threads = int(value)
    ngl_text = env.get(NGL_ENV)
    if ngl_text is None:
        ngl = 0
    else:
        if not re.fullmatch(r'[0-9]+', ngl_text) or not 0 <= int(ngl_text) <= MAX_NGL:
            raise HfError(f"invalid {NGL_ENV}='{ngl_text}': expected an integer in 0..{MAX_NGL} "
                          f'(0 = CPU only, 99 = full GPU offload)')
        ngl = int(ngl_text)
    return threads, ngl, source


def _int_array(v, what):
    if not isinstance(v, list):
        raise HfError(f'{what} must be an array of integers')
    out = []
    for e in v:
        bad = isinstance(e, bool) or not isinstance(e, (int, float))
        if not bad and isinstance(e, float) and (not math.isfinite(e) or e != int(e)):
            bad = True
        if bad or not 0 <= int(e) <= 2147483647:
            raise HfError(f'{what} must contain only non-negative integers')
        out.append(int(e))
    return out


def _pairs_no_dupes(items):
    obj = {}
    for key, val in items:
        if key in obj:
            raise HfError(f"prompts file: duplicate key '{key}'")
        obj[key] = val
    return obj


def load_prompts(path, force):
    """Strict prompts file parse (same rules as qc_logits parse_prompts)."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
    except OSError as exc:
        raise HfError(f'cannot open prompts file {path}: {exc}') from None
    try:
        root = json.loads(text, object_pairs_hook=_pairs_no_dupes)
    except json.JSONDecodeError as exc:
        raise HfError(f'prompts file: {exc}') from None
    if not isinstance(root, dict):
        raise HfError('prompts file: root must be an object')
    for key in root:
        if key != 'prompts':
            raise HfError(f"prompts file: unknown top-level key '{key}'")
    arr = root.get('prompts')
    if not isinstance(arr, list) or not arr:
        raise HfError('prompts file: "prompts" must be a non-empty array')
    out = []
    for pi, e in enumerate(arr):
        where = f'prompts[{pi}]'
        if not isinstance(e, dict):
            raise HfError(f'{where}: must be an object')
        spec = {'id': None, 'prompt': None, 'prompt_ids': None, 'reference': None, 'steps': None}
        for key, v in e.items():
            if key == 'id':
                if not isinstance(v, str):
                    raise HfError(f'{where}.id must be a string')
                spec['id'] = v
            elif key == 'prompt':
                if not isinstance(v, str):
                    raise HfError(f'{where}.prompt must be a string')
                spec['prompt'] = v
            elif key == 'prompt_ids':
                spec['prompt_ids'] = _int_array(v, f'{where}.prompt_ids')
            elif key == 'reference':
                if not force:
                    raise HfError(f'{where}.reference is only valid in force mode')
                spec['reference'] = _int_array(v, f'{where}.reference')
            elif key == 'steps':
                if force:
                    raise HfError(f'{where}.steps is only valid in gen mode')
                ok = not isinstance(v, bool) and isinstance(v, (int, float))
                if ok and isinstance(v, float) and (not math.isfinite(v) or v != int(v)):
                    ok = False
                if not ok or not 1 <= int(v) <= N_CTX:
                    raise HfError(f'{where}.steps must be an integer in 1..{N_CTX}')
                spec['steps'] = int(v)
            else:
                raise HfError(f"{where}: unknown key '{key}'")
        has_text, has_ids = spec['prompt'] is not None, spec['prompt_ids'] is not None
        if has_text and has_ids:
            raise HfError(f'{where}: give either prompt or prompt_ids, not both')
        if not has_text and not has_ids:
            raise HfError(f'{where}: needs prompt or prompt_ids')
        if force and not spec['reference']:
            raise HfError(f'{where}.reference must be a non-empty array of token ids')
        if not spec['id']:
            spec['id'] = f'p{pi}'
        out.append(spec)
    return out


# ---------------------------------------------------------------- model runtimes

def runtime_for(model_path):
    """quantcheck.checkpoints.runtime_for: 'transformers' | 'exllamav3'."""
    from .checkpoints import runtime_for as _runtime_for
    return _runtime_for(str(model_path))


def tokenizer_for(model_path):
    """quantcheck.checkpoints.tokenizer_for: local Transformers-style tokenizer."""
    from .checkpoints import tokenizer_for as _tokenizer_for
    return _tokenizer_for(str(model_path))


class TransformersModel:
    """AutoModelForCausalLM on local safetensors only (no remote code, no pickle).

    Same interface as quantcheck.exl3.Exl3Model: vocab_size, version and
    next_logits(ids) -> torch.Tensor [vocab] for the full prefix ids. The KV
    cache is kept across calls whose prefix extends the previous one.
    """

    def __init__(self, model_path, max_seq_len, device):
        if torch is None:
            raise HfError('torch is not installed')
        import transformers
        from transformers import AutoModelForCausalLM
        self.max_seq_len = int(max_seq_len)
        self.device = device
        self.version = str(transformers.__version__)
        # Load directly on the requested device: pre-quantized models may reject .to()
        # and converting their auxiliary tensors to float32 changes the evaluated model.
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                dtype='auto', device_map={'': device})
        except Exception as exc:
            raise HfError(f'cannot load {model_path} on {device}: {exc}') from None
        self.model.eval()
        self.eos_token_id = getattr(self.model.generation_config, 'eos_token_id', None)
        emb = self.model.get_output_embeddings()
        if emb is not None and getattr(emb, 'weight', None) is not None:
            self.vocab_size = int(emb.weight.shape[0])
        else:
            cfg = getattr(self.model, 'config', None)
            if cfg is None or not isinstance(getattr(cfg, 'vocab_size', None), int):
                raise HfError(f'cannot determine the vocabulary size of {model_path}')
            self.vocab_size = int(cfg.vocab_size)
        self._ids = []
        self._past = None

    def next_logits(self, ids):
        ids = [int(t) for t in ids]
        if not ids:
            raise HfError('empty prefix')
        if len(ids) > self.max_seq_len:
            raise HfError(f'prefix {len(ids)} tokens exceeds max_seq_len {self.max_seq_len}')
        if self._past is not None and len(ids) > len(self._ids) and ids[:len(self._ids)] == self._ids:
            new = ids[len(self._ids):]
        else:
            self._past = None
            new = ids
        inp = torch.tensor([new], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model(input_ids=inp, past_key_values=self._past, use_cache=True)
        self._past = out.past_key_values
        self._ids = ids
        return out.logits[0, -1].detach()


def choose_device(ngl):
    """QC_NGL -> (torch device, header backend, header device label)."""
    if ngl > 0:
        if torch is None:
            raise HfError('torch is not installed')
        if not torch.cuda.is_available():
            raise HfError(f'QC_NGL={ngl} requested but CUDA is not available; use QC_NGL=0 for CPU')
        return 'cuda', 'CUDA', str(torch.cuda.get_device_name(0))
    return 'cpu', 'CPU', 'CPU'


def open_model(model_path, runtime, *, max_seq_len, device):
    """Runtime name -> model object (vocab_size, version, next_logits(ids))."""
    if runtime == 'exllamav3':
        if not str(device).startswith('cuda'):
            raise HfError('runtime exllamav3 requires CUDA (QC_NGL > 0 on a CUDA device)')
        from .exl3 import Exl3Model
        return Exl3Model(str(model_path), int(max_seq_len))
    if runtime == 'transformers':
        return TransformersModel(str(model_path), int(max_seq_len), device)
    raise HfError(f'unknown runtime {runtime!r}')


# ---------------------------------------------------------------- tokenizer helpers

def _encode(tokenizer, text, add_special):
    encode = getattr(tokenizer, 'encode', None)
    if encode is not None:
        ids = encode(text, add_special_tokens=add_special)
    else:
        enc = tokenizer(text, add_special_tokens=add_special)
        ids = enc['input_ids'] if isinstance(enc, dict) else getattr(enc, 'input_ids', enc)
    if hasattr(ids, 'tolist'):
        ids = ids.tolist()
    if not isinstance(ids, (list, tuple)) or any(isinstance(t, bool) for t in ids):
        raise HfError('tokenizer did not return a list of token ids')
    out = []
    for t in ids:
        if hasattr(t, 'item'):
            t = t.item()
        if isinstance(t, bool) or not isinstance(t, int):
            raise HfError(f'tokenizer returned a non-integer token id ({t!r})')
        out.append(t)
    return out


def _decode(tokenizer, tokens):
    if not tokens:
        return ''
    decode = getattr(tokenizer, 'decode', None)
    if decode is None:
        raise HfError('the tokenizer has no decode()')
    try:
        text = decode(list(tokens), skip_special_tokens=True)
    except TypeError:
        text = decode(list(tokens))
    if not isinstance(text, str):
        raise HfError('tokenizer.decode did not return a string')
    return text


def _apply_chat(tokenizer, text):
    if not getattr(tokenizer, 'chat_template', None):
        raise HfError('--chat requested but the model has no chat template')
    apply = getattr(tokenizer, 'apply_chat_template', None)
    if apply is None:
        raise HfError('--chat: the tokenizer has no apply_chat_template')
    try:
        out = apply([{'role': 'user', 'content': text}], add_generation_prompt=True,
                    tokenize=False)
    except Exception as exc:
        raise HfError(f'--chat: {exc}') from None
    if not isinstance(out, str) or not out:
        raise HfError('--chat: apply_chat_template returned no text')
    return out


def _eog_ids(tokenizer, model):
    out = set()
    for owner in (model, tokenizer):
        for attr in ('eog_ids', 'eos_token_id'):
            v = getattr(owner, attr, None)
            if isinstance(v, int) and not isinstance(v, bool):
                out.add(v)
            elif isinstance(v, (list, tuple, set)):
                out.update(int(x) for x in v
                           if isinstance(x, int) and not isinstance(x, bool))
    return out


# ---------------------------------------------------------------- logits analysis

def analyze_row(logits, k, ref=None):
    """Full-logit row -> RowStats dict (lse, margin, top1, ids, lps[, ref_lp, ref_rank]).

    Top-k ordered by logit descending, ties by token id ascending; log-probs are
    logits - logsumexp computed in float64 over the full vocabulary.
    """
    if torch is None:
        raise HfError('torch is not installed')
    if not isinstance(logits, torch.Tensor):
        try:
            logits = torch.as_tensor(logits)
        except Exception as exc:
            raise HfError(f'logits are not a tensor ({exc})') from None
    x = logits.detach().to(device='cpu', dtype=torch.float64).reshape(-1)
    n = int(x.numel())
    if n < 2:
        raise HfError('n_vocab < 2: cannot compute a top-1 margin')
    if k > n:
        raise HfError(f'--k {k} exceeds n_vocab {n}')
    finite = torch.isfinite(x)
    if not bool(finite.all()):
        bad = int(torch.nonzero(~finite)[0])
        raise HfError(f'non-finite logit at token {bad}')
    lse = torch.logsumexp(x, dim=0)
    if not bool(torch.isfinite(lse)):
        raise HfError('non-finite log-sum-exp')
    lse_f = float(lse)
    order = torch.argsort(x, descending=True, stable=True)
    ids = [int(i) for i in order[:k].tolist()]
    top1, top2 = int(order[0]), int(order[1])
    st = {'lse': lse_f, 'margin': float(x[top1] - x[top2]), 'top1': ids[0],
          'ids': ids, 'lps': [float(x[i]) - lse_f for i in ids]}
    if ref is not None:
        ref = int(ref)
        if not 0 <= ref < n:
            raise HfError(f'reference token id {ref} out of range 0..{n - 1}')
        st['ref_lp'] = float(x[ref]) - lse_f
        st['ref_rank'] = 1 + int((x > x[ref]).sum())
    return st


def _pos_line(pi, pos, token, st, have_ref=False):
    line = {'type': 'pos', 'prompt': pi, 'pos': pos, 'token': int(token), 'lse': st['lse'],
            'margin': st['margin'], 'topk_ids': st['ids'], 'topk_logprobs': st['lps']}
    if have_ref:
        line['ref_logprob'] = st['ref_lp']
        line['ref_rank'] = st['ref_rank']
    return line


# ---------------------------------------------------------------- run

class _Writer:
    """JSONL writer that flushes every line (engine.py tails the file live)."""

    def __init__(self, path):
        try:
            self.f = open(path, 'w', encoding='utf-8', newline='\n')
        except OSError as exc:
            raise HfError(f'cannot open output {path}: {exc}') from None

    def line(self, obj):
        try:
            self.f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n')
            self.f.flush()
        except (OSError, ValueError) as exc:
            raise HfError(f'failed to write output: {exc}') from None

    def close(self):
        try:
            self.f.close()
        except OSError as exc:
            raise HfError(f'failed to close output: {exc}') from None


def _row_logits(model, prefix, n_vocab, where):
    try:
        logits = model.next_logits(list(prefix))
    except Exception as exc:
        raise HfError(f'{where}: {exc}') from None
    if torch is None:
        raise HfError('torch is not installed')
    if not isinstance(logits, torch.Tensor):
        try:
            logits = torch.as_tensor(logits)
        except Exception as exc:
            raise HfError(f'{where}: logits are not a tensor ({exc})') from None
    if int(logits.numel()) != n_vocab:
        raise HfError(f'{where}: logits have {int(logits.numel())} entries, '
                      f'expected n_vocab {n_vocab}')
    return logits


def _analyze(logits, k, ref, where):
    try:
        return analyze_row(logits, k, ref)
    except HfError as exc:
        raise HfError(f'{where}: {exc}') from None


def _prompt_tokens(spec, tokenizer, chat, no_bos, n_vocab, pi):
    """Prompt spec -> (token ids, chat-formatted text or None)."""
    if spec['prompt_ids'] is not None:
        ids = list(spec['prompt_ids'])
        for t in ids:
            if not 0 <= t < n_vocab:
                raise HfError(f'prompt_ids: token id {t} out of range 0..{n_vocab - 1}')
        return ids, None
    text = spec['prompt']
    formatted = None
    if chat:
        formatted = _apply_chat(tokenizer, text)
        text = formatted
    ids = _encode(tokenizer, text, add_special=(not chat and not no_bos))
    for t in ids:
        if not 0 <= t < n_vocab:
            raise HfError(f'tokenized prompt: token id {t} out of range 0..{n_vocab - 1}')
    return ids, formatted


def _run(argv, env):
    cfg = parse_args(argv)
    threads, ngl, threads_source = parse_env(env)
    force = cfg['mode'] == 'force'
    specs = load_prompts(cfg['prompts'], force)
    if torch is None:
        raise HfError('torch is not installed (install torch and transformers for this engine)')
    runtime = runtime_for(cfg['model'])
    if runtime not in RUNTIMES:
        raise HfError(f'unknown runtime {runtime!r} for {cfg["model"]}')
    device, backend, device_label = choose_device(ngl)
    torch.set_num_threads(threads)
    model = open_model(cfg['model'], runtime, max_seq_len=N_CTX, device=device)
    tokenizer = tokenizer_for(cfg['model'])
    try:
        n_vocab = int(model.vocab_size)
    except Exception:
        raise HfError('model.vocab_size is missing or not an integer') from None
    if n_vocab < 2:
        raise HfError('n_vocab < 2: cannot compute a top-1 margin')
    k = cfg['k']
    if k > n_vocab:
        raise HfError(f'--k {k} exceeds n_vocab {n_vocab}')
    chat, no_bos, stop_eog = cfg['chat'], cfg['no_bos'], cfg['stop_eog']
    chat_template = bool(getattr(tokenizer, 'chat_template', None))
    if chat and not chat_template:
        raise HfError('--chat requested but the model has no chat template')
    runtime_version = getattr(model, 'version', None)
    if not isinstance(runtime_version, str) or not runtime_version:
        runtime_version = 'unknown'
    torch_version = str(getattr(torch, '__version__', None) or 'unknown')
    print(f'qc_logits: threads={threads} threads_batch={threads} source={threads_source} '
          f'n_ctx={N_CTX} n_vocab={n_vocab} backend={backend} n_gpu_layers={ngl} '
          f'device={device_label} mode={cfg["mode"]} k={k} chat={1 if chat else 0}',
          file=sys.stderr, flush=True)
    writer = _Writer(cfg['out'])
    try:
        writer.line({'type': 'header', 'tool': TOOL_VERSION, 'mode': cfg['mode'],
                     'model': str(cfg['model']), 'k': k, 'chat': bool(chat),
                     'chat_template': chat_template, 'threads': threads,
                     'threads_batch': threads, 'threads_source': threads_source,
                     'n_ctx': N_CTX, 'n_vocab': n_vocab, 'backend': backend,
                     'n_gpu_layers': ngl, 'device': device_label, 'no_bos': bool(no_bos),
                     'stop_eog': bool(stop_eog), 'runtime': runtime,
                     'runtime_version': runtime_version, 'torch_version': torch_version})
        eog = _eog_ids(tokenizer, model) if stop_eog else set()
        default_steps = cfg['steps'] if cfg['steps'] is not None else DEFAULT_STEPS
        total = 0
        for pi, spec in enumerate(specs):
            prompt_ids, formatted = _prompt_tokens(spec, tokenizer, chat, no_bos, n_vocab, pi)
            n_prompt = len(prompt_ids)
            if n_prompt <= 0:
                raise HfError(f'prompt {pi}: empty prompt')
            base_prompt = {'type': 'prompt', 'index': pi, 'id': spec['id'],
                           'n_prompt': n_prompt, 'chat': bool(chat),
                           'prompt_ids': prompt_ids}
            if chat:
                base_prompt['text'] = formatted
            if not force:
                steps = spec['steps'] if spec['steps'] else default_steps
                if n_prompt + steps - 1 > N_CTX:
                    raise HfError(f'prompt {pi}: {n_prompt} prompt tokens + {steps} steps '
                                  f'exceed n_ctx={N_CTX}')
                pos_lines, generated = [], []
                prefix = list(prompt_ids)
                for s in range(steps):
                    where = f'prompt {pi} step {s}'
                    logits = _row_logits(model, prefix, n_vocab, where)
                    st = _analyze(logits, k, None, where)
                    tok = st['top1']
                    pos_lines.append(_pos_line(pi, s, tok, st))
                    generated.append(tok)
                    total += 1
                    if stop_eog and tok in eog:
                        break
                    if s + 1 < steps:
                        prefix.append(tok)
                prompt_rec = dict(base_prompt, n_positions=len(generated), steps=steps)
                writer.line(prompt_rec)
                for line in pos_lines:
                    writer.line(line)
                writer.line({'type': 'gen_text', 'prompt': pi, 'tokens': len(generated),
                             'text': _decode(tokenizer, generated)})
            else:
                ref = spec['reference']
                n_ref = len(ref)
                for t in ref:
                    if not 0 <= t < n_vocab:
                        raise HfError(f'reference: token id {t} out of range 0..{n_vocab - 1}')
                if n_prompt + n_ref - 1 > N_CTX:
                    raise HfError(f'prompt {pi}: {n_prompt} prompt tokens + {n_ref} reference '
                                  f'tokens exceed n_ctx={N_CTX}')
                writer.line(dict(base_prompt, n_positions=n_ref))
                prefix = list(prompt_ids)
                for i in range(n_ref):
                    where = f'prompt {pi} pos {i}'
                    logits = _row_logits(model, prefix, n_vocab, where)
                    st = _analyze(logits, k, ref[i], where)
                    writer.line(_pos_line(pi, i, ref[i], st, have_ref=True))
                    total += 1
                    if i + 1 < n_ref:
                        prefix.append(ref[i])
        writer.line({'type': 'end', 'prompts': len(specs), 'positions': total})
    finally:
        writer.close()
        if hasattr(model, 'close'):
            model.close()
    return 0


def main(argv=None, env=None):
    """CLI entry point: prints errors on stderr, returns the exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        return _run(argv, os.environ if env is None else env)
    except Exception as exc:
        print(str(exc) or type(exc).__name__, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

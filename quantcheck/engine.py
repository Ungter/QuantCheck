"""Wrapper around build/bin/qc_logits: run the binary, parse and validate its JSONL.

qc_logits (tools/qc_logits.cpp) emits one JSONL file:
  {"type":"header", ...}
  {"type":"prompt", ...} then one {"type":"pos", ...} per position, per prompt
  gen mode only: one {"type":"gen_text","prompt":P,"tokens":N,"text":"..."} per prompt
  {"type":"end","prompts":P,"positions":N}
Everything here is fail-closed: a missing line, a bad field, a header that
disagrees with the request or a non-finite number raises EngineError.

run(..., on_record=fn) streams: qc_logits flushes every line, the output file
is tailed while the process runs and each line is validated and handed to
`fn` as it arrives; the finished file is then parsed exactly as without
streaming. run(..., cancel=event) terminates the process once the event is set.
"""
import json
import locale
import math
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from . import paths

TOOL_VERSION = 'qc_logits/1'
DEFAULT_THREADS = 24          # tools/qc_logits.cpp kDefaultThreads
MAX_THREADS = 512             # GGML_MAX_N_THREADS in the pinned llama.cpp
MAX_NGL = 999                 # tools/qc_logits.cpp kMaxNgl
DEFAULT_K = 32
MAX_STEPS = 1024              # tools/qc_logits.cpp kCtx
MODES = ('gen', 'force')
DEFAULT_BIN = paths.engine_binary()
THREADS_ENV = 'QC_THREADS'
THREADS_ENV_ALIAS = 'CERTHEAD_THREADS'   # honoured only when QC_THREADS is unset
NGL_ENV = 'QC_NGL'

STDERR_HEADER = re.compile(
    r'qc_logits: threads=(\d+) threads_batch=(\d+) source=(\S+) n_ctx=(\d+) n_vocab=(\d+) '
    r'backend=(\S+) n_gpu_layers=(\d+) device=(.*?) mode=(gen|force) k=(\d+) chat=(\d)')

REQUIRED_HEADER = ('tool', 'mode', 'model', 'k', 'chat', 'threads', 'threads_batch', 'n_ctx',
                   'n_vocab', 'backend', 'n_gpu_layers', 'device')


class EngineError(RuntimeError):
    """The binary failed or its output is not valid qc_logits JSONL."""


class EngineCancelled(EngineError):
    """A streaming run was cancelled; the qc_logits process was terminated."""


def parse_threads(value):
    """QC_THREADS value -> thread count (None = unset -> default 24). Strict."""
    if value is None:
        return DEFAULT_THREADS
    if isinstance(value, int):
        value = str(value)
    if not re.fullmatch(r'[0-9]+', value) or not 1 <= int(value) <= MAX_THREADS:
        raise ValueError(f'invalid QC_THREADS={value!r}: expected an integer in 1..{MAX_THREADS} '
                         f'(unset for the default {DEFAULT_THREADS})')
    return int(value)


def parse_ngl(value):
    """QC_NGL value -> GPU layer count (None = unset -> 0 = CPU only). Strict."""
    if value is None:
        return 0
    if isinstance(value, int):
        value = str(value)
    if not re.fullmatch(r'[0-9]+', value) or not 0 <= int(value) <= MAX_NGL:
        raise ValueError(f'invalid QC_NGL={value!r}: expected an integer in 0..{MAX_NGL} '
                         f'(0 = CPU only, 99 = full GPU offload)')
    return int(value)


def build_env(threads=None, ngl=None, base=None):
    """Environment for one run: base env plus QC_THREADS / QC_NGL when given."""
    env = dict(os.environ if base is None else base)
    env.pop(THREADS_ENV_ALIAS, None)   # never leak the alias into a run
    if threads is not None:
        env[THREADS_ENV] = str(parse_threads(threads))
    if ngl is not None:
        env[NGL_ENV] = str(parse_ngl(ngl))
    return env


def _finite(x, what):
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x):
        raise EngineError(f'{what}: not a finite number ({x!r})')
    return float(x)


def _int(x, what):
    if not isinstance(x, int) or isinstance(x, bool):
        raise EngineError(f'{what}: not an integer ({x!r})')
    return x


def parse_jsonl(text, expect_mode=None, k=None):
    """Parse and validate qc_logits JSONL -> {'header', 'prompts', 'positions', 'end'}."""
    raw_lines = text.split('\n')
    while raw_lines and raw_lines[-1] == '':
        raw_lines.pop()
    if not raw_lines:
        raise EngineError('empty output')
    objs = [_load_line(line, i + 1) for i, line in enumerate(raw_lines)]
    header = objs[0]
    _check_header(header, expect_mode, k)
    end = objs[-1]
    n_prompts, n_positions = _check_end(end)
    body = _Body(header)
    for i, obj in enumerate(objs[1:-1], start=2):
        body.feed(i, obj)
    return body.finish(end, n_prompts, n_positions)


def _load_line(line, i):
    """One JSONL line -> typed JSON object (i = 1-based line number)."""
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise EngineError(f'line {i}: invalid JSON ({exc})') from None
    if not isinstance(obj, dict) or 'type' not in obj:
        raise EngineError(f'line {i}: not a typed JSON object')
    return obj


def _check_header(header, expect_mode=None, k=None):
    """Validate the JSON header (first line). Fail closed."""
    if header.get('type') != 'header':
        raise EngineError('first line is not a header')
    for key in REQUIRED_HEADER:
        if key not in header:
            raise EngineError(f'header: missing field {key!r}')
    if header['tool'] != TOOL_VERSION:
        raise EngineError(f"header: tool {header['tool']!r} != {TOOL_VERSION!r}")
    if 'runtime' in header:
        if header['runtime'] not in ('transformers', 'exllamav3') or not all(
                isinstance(header.get(key), str) and header[key] for key in ('runtime_version', 'torch_version')):
            raise EngineError('invalid checkpoint runtime metadata')
    if header['mode'] not in MODES:
        raise EngineError(f"header: unknown mode {header['mode']!r}")
    if expect_mode is not None and header['mode'] != expect_mode:
        raise EngineError(f"header: mode {header['mode']!r} != requested {expect_mode!r}")
    _int(header['k'], 'header.k')
    if k is not None and header['k'] != k:
        raise EngineError(f"header: k {header['k']} != requested {k}")
    _int(header['n_vocab'], 'header.n_vocab')
    _int(header['n_gpu_layers'], 'header.n_gpu_layers')
    _int(header['threads'], 'header.threads')
    _int(header['threads_batch'], 'header.threads_batch')
    if not isinstance(header['backend'], str) or not header['backend']:
        raise EngineError('header.backend: not a string')
    if (header['n_gpu_layers'] > 0) != (header['backend'] != 'CPU'):
        raise EngineError(f"header: backend {header['backend']!r} disagrees with n_gpu_layers "
                          f"{header['n_gpu_layers']}")


def _check_end(end):
    """Validate the end marker (last line) -> (prompts, positions)."""
    if end.get('type') != 'end':
        raise EngineError('last line is not an end marker (truncated output?)')
    return _int(end.get('prompts'), 'end.prompts'), _int(end.get('positions'), 'end.positions')


class _Body:
    """Validation of the prompt / pos / gen_text lines between header and end.

    parse_jsonl() feeds every body line after checking header and end; the
    streaming path of run() feeds lines as qc_logits writes them. Both use the
    same checks and messages."""

    def __init__(self, header):
        self.header = header
        self.force = header['mode'] == 'force'
        self.prompts, self.positions, self.texts = [], [], {}
        self.cur = None     # current prompt dict
        self.count = {}     # prompt index -> pos lines seen

    def feed(self, i, obj):
        """Validate body line `i` (1-based line number) -> its normalized record."""
        header, prompts, positions, texts, cur, force = (
            self.header, self.prompts, self.positions, self.texts, self.cur, self.force)
        kind = obj['type']
        if kind == 'prompt':
            for key in ('index', 'id', 'n_prompt', 'n_positions', 'prompt_ids', 'chat'):
                if key not in obj:
                    raise EngineError(f'line {i}: prompt line missing {key!r}')
            idx = _int(obj['index'], f'line {i} prompt.index')
            if idx != len(prompts):
                raise EngineError(f'line {i}: prompt index {idx} out of order (expected {len(prompts)})')
            ids = obj['prompt_ids']
            if not isinstance(ids, list) or len(ids) != obj['n_prompt'] or not ids:
                raise EngineError(f'line {i}: prompt_ids does not match n_prompt')
            for t in ids:
                _int(t, f'line {i} prompt_ids')
            npos = _int(obj['n_positions'], f'line {i} prompt.n_positions')
            if npos < 1:
                raise EngineError(f'line {i}: prompt n_positions < 1')
            cur = {'index': idx, 'id': obj['id'], 'promptIds': ids, 'nPrompt': obj['n_prompt'],
                   'nPositions': npos, 'chat': bool(obj['chat']), 'steps': obj.get('steps'),
                   'text': obj.get('text')}
            prompts.append(cur)
            self.cur = cur
            self.count[idx] = 0
            return cur
        if kind == 'gen_text':
            if force:
                raise EngineError(f'line {i}: gen_text line in force mode')
            if cur is None:
                raise EngineError(f'line {i}: gen_text line before any prompt line')
            for key in ('prompt', 'tokens', 'text'):
                if key not in obj:
                    raise EngineError(f'line {i}: gen_text line missing {key!r}')
            if _int(obj['prompt'], f'line {i} gen_text.prompt') != cur['index']:
                raise EngineError(f'line {i}: gen_text.prompt != current prompt index')
            if cur['index'] in texts:
                raise EngineError(f'line {i}: duplicate gen_text line for prompt {cur["index"]}')
            ntok = _int(obj['tokens'], f'line {i} gen_text.tokens')
            got = self.count[cur['index']]
            if ntok != got:
                raise EngineError(f'line {i}: gen_text tokens {ntok} != {got} pos lines')
            if not isinstance(obj['text'], str):
                raise EngineError(f'line {i}: gen_text.text is not a string')
            texts[cur['index']] = obj['text']
            cur['genTextTokens'] = ntok
            return {'prompt': cur['index'], 'tokens': ntok, 'text': obj['text']}
        if kind != 'pos':
            raise EngineError(f'line {i}: unknown line type {kind!r}')
        if cur is None:
            raise EngineError(f'line {i}: pos line before any prompt line')
        if cur.get('genTextTokens') is not None:
            raise EngineError(f'line {i}: pos line after the prompt gen_text line')
        for key in ('prompt', 'pos', 'token', 'lse', 'margin', 'topk_ids', 'topk_logprobs'):
            if key not in obj:
                raise EngineError(f'line {i}: pos line missing {key!r}')
        if _int(obj['prompt'], f'line {i} pos.prompt') != cur['index']:
            raise EngineError(f'line {i}: pos.prompt != current prompt index')
        expect_pos = self.count[cur['index']]
        if _int(obj['pos'], f'line {i} pos.pos') != expect_pos:
            raise EngineError(f'line {i}: pos index {obj["pos"]} out of order (expected {expect_pos})')
        ids, lps = obj['topk_ids'], obj['topk_logprobs']
        if not isinstance(ids, list) or not isinstance(lps, list) or len(ids) != len(lps):
            raise EngineError(f'line {i}: topk_ids/topk_logprobs malformed')
        if not ids:
            raise EngineError(f'line {i}: empty top-k')
        if len(set(ids)) != len(ids):
            raise EngineError(f'line {i}: duplicate token ids in top-k')
        for t in ids:
            _int(t, f'line {i} topk_ids')
            if not 0 <= t < header['n_vocab']:
                raise EngineError(f'line {i}: top-k token {t} out of vocab range')
        lp_vals = [_finite(v, f'line {i} topk_logprobs') for v in lps]
        for j, v in enumerate(lp_vals):
            if v > 1e-6:
                raise EngineError(f'line {i}: positive log-probability {v}')
            if j and v > lp_vals[j - 1] + 1e-6:
                raise EngineError(f'line {i}: top-k log-probabilities not sorted')
        tail = 1.0 - sum(math.exp(v) for v in lp_vals)
        if tail < -1e-4:
            raise EngineError(f'line {i}: top-k probabilities sum above 1 (tail {tail:.6g})')
        pos = {'prompt': cur['index'], 'pos': obj['pos'], 'token': _int(obj['token'], f'line {i} token'),
               'lse': _finite(obj['lse'], f'line {i} lse'), 'margin': _finite(obj['margin'], f'line {i} margin'),
               'topkIds': ids, 'topkLogprobs': lp_vals}
        if not 0 <= pos['token'] < header['n_vocab']:
            raise EngineError(f'line {i}: token out of vocab range')
        if pos['margin'] < -1e-6:
            raise EngineError(f'line {i}: negative top-1 margin {pos["margin"]}')
        if force:
            if 'ref_logprob' not in obj or 'ref_rank' not in obj:
                raise EngineError(f'line {i}: force mode pos line missing ref_logprob/ref_rank')
            pos['refLogprob'] = _finite(obj['ref_logprob'], f'line {i} ref_logprob')
            pos['refRank'] = _int(obj['ref_rank'], f'line {i} ref_rank')
            if pos['refRank'] < 1 or pos['refRank'] > header['n_vocab']:
                raise EngineError(f'line {i}: ref_rank out of range')
            if pos['refLogprob'] > 1e-6:
                raise EngineError(f'line {i}: positive ref_logprob')
        elif 'ref_logprob' in obj or 'ref_rank' in obj:
            raise EngineError(f'line {i}: gen mode pos line carries ref fields')
        positions.append(pos)
        self.count[cur['index']] += 1
        return pos

    def finish(self, end, n_prompts, n_positions):
        """Cross-check the end marker counts against the body -> the parse result."""
        prompts, positions = self.prompts, self.positions
        if len(prompts) != n_prompts:
            raise EngineError(f'end says {n_prompts} prompts, found {len(prompts)}')
        if len(positions) != n_positions:
            raise EngineError(f'end says {n_positions} positions, found {len(positions)}')
        for p in prompts:
            got = self.count[p['index']]
            if got != p['nPositions']:
                raise EngineError(f"prompt {p['index']}: {got} positions, expected {p['nPositions']}")
            if p.get('genTextTokens') is not None and p['genTextTokens'] != got:
                raise EngineError(f"prompt {p['index']}: gen_text tokens {p['genTextTokens']} != {got} positions")
            if p.get('steps') is not None and got > p['steps']:
                raise EngineError(f"prompt {p['index']}: {got} positions > steps {p['steps']}")
        return {'header': self.header, 'prompts': prompts, 'positions': positions, 'end': end,
                'texts': self.texts}


def check_stderr_header(stderr, header):
    """Cross-check the human stderr header against the JSON header. Fail closed."""
    m = STDERR_HEADER.search(stderr or '')
    if not m:
        raise EngineError('stderr: qc_logits header line missing (stale binary?)')
    threads, threads_batch, source, n_ctx, n_vocab, backend, ngl, device, mode, k, chat = m.groups()
    got = {'threads': int(threads), 'threads_batch': int(threads_batch), 'n_ctx': int(n_ctx),
           'n_vocab': int(n_vocab), 'backend': backend, 'n_gpu_layers': int(ngl), 'mode': mode,
           'k': int(k), 'chat': bool(int(chat))}
    for key, val in got.items():
        if header[key] != val:
            raise EngineError(f'stderr header {key}={val!r} != JSON header {header[key]!r}')
    return {'source': source, 'device': device}


def run(binary, mode, model, prompts_path, out_path, *, k=DEFAULT_K, steps=None, chat=False,
        threads=None, ngl=None, timeout=None, cwd=None, check_header=True,
         no_bos=False, stop_eog=False, on_record=None, cancel=None):
    """Run qc_logits and return its parsed output. Raises EngineError on any failure.

    With `on_record` or `cancel` the run streams (see _run_streaming): every
    line is validated as qc_logits writes it and passed to `on_record(record)`,
    a flat dict with 'type' ('header'|'prompt'|'pos'|'gen_text'|'end'), 'line'
    (1-based) and the normalized fields of the parse result (header and end
    as written). `cancel` is a threading.Event-like object; once set the
    process is terminated and EngineCancelled raised. The finished file is
    then parsed and checked exactly as without streaming."""
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}')
    if k < 1:
        raise ValueError('k must be >= 1')
    if steps is not None and not 1 <= steps <= MAX_STEPS:
        raise ValueError(f'steps must be in 1..{MAX_STEPS}')
    if stop_eog and mode != 'gen':
        raise ValueError('stop_eog is only valid in gen mode')
    prefix = [str(x) for x in binary] if isinstance(binary, (list, tuple)) else [str(binary)]
    cmd = prefix + ['--mode', mode, '--model', str(model), '--prompts', str(prompts_path),
                    '--out', str(out_path), '--k', str(k)]
    if steps is not None:
        cmd += ['--steps', str(steps)]
    if chat:
        cmd += ['--chat']
    if no_bos:
        cmd += ['--no-bos']
    if stop_eog:
        cmd += ['--stop-eog']
    request = {'chat': chat, 'no_bos': no_bos, 'stop_eog': stop_eog, 'threads': threads, 'ngl': ngl}
    timing = None
    if on_record is None and cancel is None:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, env=build_env(threads, ngl),
                                 timeout=timeout, cwd=cwd)
        except OSError as exc:
            raise EngineError(f'cannot run {binary}: {exc}') from None
        if res.returncode != 0:
            detail = (res.stderr or '').strip() or (res.stdout or '').strip()
            raise EngineError(f'qc_logits exited {res.returncode}: {detail}')
        stderr = res.stderr
    else:
        stream = _Stream(mode, k, request, on_record)
        t0 = time.monotonic()
        stderr = _run_streaming(cmd, binary, build_env(threads, ngl), cwd, out_path, timeout,
                                stream, cancel)
        timing = decode_timing(stream, time.monotonic() - t0)
    parsed = parse_jsonl(Path(out_path).read_text(encoding='utf-8'), expect_mode=mode, k=k)
    hdr = parsed['header']
    _check_request(hdr, **request)
    if check_header:
        parsed['stderr'] = check_stderr_header(stderr, hdr)
    if timing is not None:
        parsed['timing'] = timing
    return parsed


def _check_request(hdr, *, chat, no_bos, stop_eog, threads, ngl):
    """Fail closed unless the JSON header echoes the requested configuration."""
    if bool(hdr['chat']) != bool(chat):
        raise EngineError(f"header chat={hdr['chat']} != requested {bool(chat)}")
    if bool(hdr.get('no_bos', False)) != bool(no_bos):
        raise EngineError(f"header no_bos={hdr.get('no_bos')!r} != requested {bool(no_bos)} (stale binary?)")
    if bool(hdr.get('stop_eog', False)) != bool(stop_eog):
        raise EngineError(f"header stop_eog={hdr.get('stop_eog')!r} != requested {bool(stop_eog)} (stale binary?)")
    if threads is not None and hdr['threads'] != parse_threads(threads):
        raise EngineError(f"header threads={hdr['threads']} != requested {parse_threads(threads)}")
    if ngl is not None:
        want_ngl = parse_ngl(ngl)
        if hdr['n_gpu_layers'] != want_ngl:
            raise EngineError(f"header n_gpu_layers={hdr['n_gpu_layers']} != requested {want_ngl}")
        want_backend = 'CPU' if want_ngl == 0 else hdr['backend']
        if hdr['backend'] != want_backend:
            raise EngineError(f"header backend={hdr['backend']} != requested {want_backend}")


# ----------------------------------------------------------------- streaming

STREAM_POLL = 0.02   # seconds between reads of the growing output file


class _Stream:
    """Validates output lines one by one as they arrive and forwards them."""

    def __init__(self, mode, k, request, on_record):
        self.mode, self.k, self.request, self.on_record = mode, k, request, on_record
        self.n = 0
        self.body = None
        self.ended = False
        self.blank = None   # first pending blank line (parse_jsonl ignores trailing blanks)
        self.pos_count = 0
        self.first_pos = None   # monotonic time of the first 'pos' line
        self.last_pos = None    # monotonic time of the last 'pos' line
        self.header_at = None   # header is written once the model has loaded
        self.end_at = None

    def _emit(self, record):
        if self.on_record is not None:
            self.on_record(record)

    def line(self, raw):
        self.n += 1
        i = self.n
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise EngineError(f'line {i}: not UTF-8 ({exc})') from None
        if text == '':
            if self.blank is None:
                self.blank = i
            return
        if self.blank is not None:
            _load_line('', self.blank)          # raises: blank line inside the output
        obj = _load_line(text, i)
        if self.body is None:
            _check_header(obj, self.mode, self.k)
            _check_request(obj, **self.request)
            self.body = _Body(obj)
            self.header_at = time.monotonic()
            self._emit(dict(obj, line=i))
            return
        if self.ended:
            raise EngineError(f'line {i}: line after the end marker')
        if obj['type'] == 'end':
            n_prompts, n_positions = _check_end(obj)
            self.body.finish(obj, n_prompts, n_positions)
            self.ended = True
            self.end_at = time.monotonic()
            self._emit(dict(obj, line=i))
            return
        rec = self.body.feed(i, obj)
        if obj['type'] == 'pos':
            now = time.monotonic()
            if self.first_pos is None:
                self.first_pos = now
            self.last_pos = now
            self.pos_count += 1
        self._emit(dict(rec, type=obj['type'], line=i))


class _Tail:
    """Complete lines appended to a file that another process is writing."""

    def __init__(self, path):
        self.path = Path(path)
        self.f = None
        self.buf = b''

    def lines(self, final=False):
        if self.f is None:
            try:
                self.f = open(self.path, 'rb')
            except FileNotFoundError:
                return []
            except OSError as exc:
                raise EngineError(f'cannot read {self.path}: {exc}') from None
        self.buf += self.f.read()
        parts = self.buf.split(b'\n')
        self.buf = parts.pop()
        if final and self.buf:
            parts.append(self.buf)
            self.buf = b''
        return parts

    def close(self):
        if self.f is not None:
            self.f.close()


def _drain(pipe, sink):
    try:
        for chunk in iter(lambda: pipe.read(65536), b''):
            sink.append(chunk)
    except (OSError, ValueError):
        pass


def _terminate(proc):
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
            proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _decode(chunks):
    text = b''.join(chunks).decode(locale.getpreferredencoding(False), errors='replace')
    return text.replace('\r\n', '\n')


def _cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise EngineCancelled('qc_logits cancelled')


def decode_timing(stream, wall):
    """Timing of a streamed run: header line (model loaded) to end line.

    Engines write a prompt's pos lines in one burst after generating it, so
    first/last pos timestamps would skip the first prompt; header to end covers
    every prompt (with its short prefill) and excludes model loading. Falls back
    to the pos span when the end marker was not seen. decodeSeconds and
    tokensPerSecond are None when fewer than two positions were decoded (or the
    span is zero); decodeTokens is always the count."""
    n = stream.pos_count
    seconds = None
    tps = None
    start, end = getattr(stream, 'header_at', None), getattr(stream, 'end_at', None)
    if start is None or end is None:
        start, end = stream.first_pos, stream.last_pos
    if n >= 2 and start is not None and end is not None:
        seconds = max(0.0, end - start)
        if seconds > 0:
            tps = n / seconds
    return {'decodeTokens': n, 'decodeSeconds': seconds, 'tokensPerSecond': tps,
            'wallSeconds': max(0.0, wall)}


def _run_streaming(cmd, binary, env, cwd, out_path, timeout, stream, cancel):
    """Popen qc_logits, tail --out while it runs, feed each complete line to `stream`.

    Any error (bad line, callback exception, cancel, timeout) terminates the
    process. A non-zero exit raises EngineError before the rest of the file
    is read. -> the process stderr."""
    _cancelled(cancel)
    out_path = Path(out_path)
    try:
        out_path.unlink()          # never tail a stale file from an earlier run
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise EngineError(f'cannot remove stale output {out_path}: {exc}') from None
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=env, cwd=cwd)
    except OSError as exc:
        raise EngineError(f'cannot run {binary}: {exc}') from None
    out_chunks, err_chunks = [], []
    drains = [threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True),
              threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)]
    for t in drains:
        t.start()
    tail = _Tail(out_path)
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        while proc.poll() is None:
            _cancelled(cancel)
            for raw in tail.lines():
                stream.line(raw)
                _cancelled(cancel)
            if deadline is not None and time.monotonic() > deadline:
                raise EngineError(f'qc_logits timed out after {timeout} s')
            time.sleep(STREAM_POLL)
        _cancelled(cancel)
        for t in drains:
            t.join(timeout=10)
        stderr = _decode(err_chunks)
        if proc.returncode != 0:
            detail = stderr.strip() or _decode(out_chunks).strip()
            raise EngineError(f'qc_logits exited {proc.returncode}: {detail}')
        for raw in tail.lines(final=True):
            stream.line(raw)
    except BaseException:
        _terminate(proc)
        raise
    finally:
        tail.close()
        for t in drains:
            t.join(timeout=10)
        for pipe in (proc.stdout, proc.stderr):
            try:
                pipe.close()
            except OSError:
                pass
    return stderr


def positions_to_arrays(parsed):
    """Parsed JSONL -> numpy arrays (one row per position, in output order)."""
    import numpy as np
    pos = parsed['positions']
    n = len(pos)
    k = len(pos[0]['topkIds']) if n else 0
    out = {
        'prompt_index': np.asarray([p['prompt'] for p in pos], dtype=np.int32),
        'pos': np.asarray([p['pos'] for p in pos], dtype=np.int32),
        'token': np.asarray([p['token'] for p in pos], dtype=np.int32),
        'lse': np.asarray([p['lse'] for p in pos], dtype=np.float64),
        'margin': np.asarray([p['margin'] for p in pos], dtype=np.float64),
        'topk_ids': np.asarray([p['topkIds'] for p in pos], dtype=np.int32).reshape(n, k),
        'topk_logprobs': np.asarray([p['topkLogprobs'] for p in pos], dtype=np.float64).reshape(n, k),
    }
    if 'refLogprob' in pos[0]:
        out['ref_logprob'] = np.asarray([p['refLogprob'] for p in pos], dtype=np.float64)
        out['ref_rank'] = np.asarray([p['refRank'] for p in pos], dtype=np.int32)
    return out


# ---------------------------------------------------------------- provenance

BUILD_FLAG_KEYS = ('CMAKE_BUILD_TYPE', 'CMAKE_GENERATOR', 'CMAKE_CUDA_ARCHITECTURES', 'GGML_CUDA',
                   'CMAKE_CXX_COMPILER', 'CMAKE_CUDA_COMPILER', 'CMAKE_CUDA_COMPILER_VERSION')


def read_build_flags(build_dir):
    """Selected CMakeCache.txt entries of the build that produced the binary."""
    cache = Path(build_dir) / 'CMakeCache.txt'
    if not cache.exists() and not Path(build_dir).is_absolute():
        cache = paths.engine_dir() / build_dir / 'CMakeCache.txt'
    if not cache.exists():
        raise EngineError(f'CMakeCache.txt not found under {build_dir}')
    flags = {}
    for line in cache.read_text(encoding='utf-8', errors='replace').splitlines():
        if '=' not in line or line.startswith(('#', '//')):
            continue
        key, val = line.split('=', 1)
        name = key.split(':', 1)[0]
        if name in BUILD_FLAG_KEYS:
            flags[name] = val
    return dict(sorted(flags.items()))


def llama_commit(repo=None):
    """git HEAD of the llama.cpp checkout."""
    repo = paths.llama_repo() if repo is None else repo
    try:
        res = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True,
                             text=True, timeout=30)
    except OSError as exc:
        raise EngineError(f'cannot run git: {exc}') from None
    if res.returncode != 0:
        raise EngineError(f'git rev-parse failed for {repo}: {res.stderr.strip()}')
    commit = res.stdout.strip()
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise EngineError(f'unexpected git commit {commit!r}')
    return commit


def gpu_info():
    """{'name', 'driver'} from nvidia-smi, or None when unavailable."""
    try:
        res = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    line = next((ln for ln in res.stdout.splitlines() if ln.strip()), '')
    parts = [p.strip() for p in line.split(',')]
    if len(parts) < 2 or not parts[0]:
        return None
    return {'name': parts[0], 'driver': parts[1]}


def provenance(header, threads, ngl, *, llama_repo=None, build_dir=None,
               gpu=None):
    """Provenance block for a result: engine build, backend, threads, GPU and driver.

    `gpu` defaults to gpu_info(); a CUDA run (n_gpu_layers > 0) without a GPU
    name or driver fails closed."""
    llama_repo = paths.llama_repo() if llama_repo is None else llama_repo
    build_dir = paths.build_dir() if build_dir is None else build_dir
    backend = header['backend']
    info = gpu_info() if gpu is None else gpu
    if info is None:
        info = {'name': header.get('device') or None, 'driver': None}
    if ngl > 0 and not (info.get('name') and info.get('driver')):
        raise EngineError('CUDA run without GPU name/driver provenance')
    runtime = header.get('runtime')
    if runtime is not None and runtime not in ('transformers', 'exllamav3'):
        raise EngineError(f'unknown inference runtime {runtime!r}')
    flags = ({'runtime': runtime, 'version': header['runtime_version'], 'torch': header['torch_version']}
             if runtime else read_build_flags(build_dir))
    return {
        'llamaCommit': None if runtime else llama_commit(llama_repo),
        'buildFlags': flags,
        'tool': {'name': header['tool'], 'mode': header['mode']},
        'backend': backend,
        'n_gpu_layers': ngl,
        'threads': header['threads'],
        'threadsBatch': header['threads_batch'],
        'device': header.get('device'),
        'gpu': info.get('name'),
        'driver': info.get('driver'),
    }

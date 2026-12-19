"""Shared run validation for the build/llama_greedy wrappers.

Used by tools/gguf_screen_llama.py, tools/gguf_audit_llama.py and tools/gguf_demo.py,
and importable by any other runner (e.g. tools/gguf_paired_llama.py). Every check
returns a machine-readable report: {'ok': bool, 'problems': [str, ...], ...}.

What a valid run is:
- the binary exited 0 and printed one `prompt i ids:` / `tokens:` / `step0:` group
  per requested prompt, in order, with non-empty prompt IDs (equal to the expected
  IDs when the meta file has them) and exactly `steps` tokens;
- the step-0 line has a finite score, `best` equals the first greedy token, and
  its finite-logit count is the mode marker: `dense` = a full logits row
  (finite == vocab when known, else > 1), `screened` = exactly one finite logit.
  A screen-mode run with a dense marker fails: stock llama.cpp (or a head the
  patch rejected) never passes as screened;
- audit runs (CERTHEAD_AUDIT=1) need prompts x steps `certhead:` lines, zero
  interval violations AND zero pick mismatches, and the audited picks must equal
  the stdout tokens;
- threads: when QC_THREADS (or its CERTHEAD_THREADS alias) is set the binary must
  print its `llama_greedy: threads=N threads_batch=N source=QC_THREADS …` stderr
  line with N equal to the request (a stale fixed-24 build fails closed); when
  unset a build without the line is accepted as the default 24 and `effective`
  is None. The header's backend/n_gpu_layers/device fields are checked when
  --backend/--ngl are given (a header without them is a stale build).

Reuse from another runner (keep stderr, not DEVNULL, for the threads line):
  import llama_greedy_check as check
  req = check.thread_request()
  runs, rep = check.check_greedy_output(stdout, rc, mode='screen', steps=steps, prompts=prompts,
      prompt_ids=ids, vocab=meta.get('v'), stderr_text=stderr,
      threads=req['requested'], threads_explicit=req['explicit'])
  pair = check.compare_pair(dense_runs, screen_runs, require_identical=True)
  check.require(check.combine(dense=..., screen=rep, pair=pair))   # SystemExit on failure

CLI (validate captured output, exit 0 = ok, 1 = invalid, 2 = usage):
  python tools/llama_greedy_check.py --mode screen --steps 24 --prompts 4 \
      [--meta cache/lfm3/meta.json] [--returncode 0] [--stderr err.txt | --audit-stderr err.txt] \
      [--threads N] [--ngl N] [--backend CPU|CUDA] stdout.txt
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

DEFAULT_THREADS = 24        # tools/llama_greedy.cpp kDefaultThreads
MAX_THREADS = 512           # GGML_MAX_N_THREADS in the pinned llama.cpp
MAX_STEPS = 1024            # tools/llama_greedy.cpp kCtx
SCORE_TOLERANCE = 1e-6      # step-0 score agreement between dense and screened runs
THREADS_ENV = 'QC_THREADS'
THREADS_ENV_ALIAS = 'CERTHEAD_THREADS'   # honoured only when QC_THREADS is unset
THREADS_ENVS = (THREADS_ENV, THREADS_ENV_ALIAS)
NGL_ENV = 'QC_NGL'
MAX_NGL = 999                            # tools/llama_greedy.cpp kMaxNgl
DEFAULT_BIN = 'build/bin/llama_greedy' + ('.exe' if os.name == 'nt' else '')
MODES = ('dense', 'screen')

PROMPT_LINE = re.compile(r'prompt (\d+) ids:(.*)')
AUDIT_LINE = re.compile(
    r'certhead: seed=(\d+) pick=(\d+) dense=(\d+) pickok=(\d+) survivors=(\d+) fallback=(\d+) '
    r'violations=(\d+) maxratio=([0-9.]+)')
HEADER_LINE = re.compile(
    r'llama_greedy: threads=(\d+) threads_batch=(\d+) source=(\S+) n_ctx=(\d+) n_vocab=(\d+)'
    r'(?: backend=(\S+) n_gpu_layers=(\d+) device=(.*))?')


# ---------------------------------------------------------------- inputs

def parse_threads(value):
    """QC_THREADS (or CERTHEAD_THREADS alias) value -> thread count, mirroring
    tools/llama_greedy.cpp.

    None (unset) -> DEFAULT_THREADS. Otherwise decimal digits only, 1..MAX_THREADS;
    anything else raises ValueError (never a silent fallback)."""
    if value is None:
        return DEFAULT_THREADS
    if not re.fullmatch(r'[0-9]+', value) or not 1 <= int(value) <= MAX_THREADS:
        raise ValueError(f'invalid QC_THREADS={value!r}: expected an integer in 1..{MAX_THREADS} '
                         f'(CERTHEAD_THREADS alias accepted; unset for the default '
                         f'{DEFAULT_THREADS})')
    return int(value)


def parse_ngl(value):
    """QC_NGL value -> GPU layer count, mirroring tools/llama_greedy.cpp.

    None (unset) -> 0 (CPU only). Otherwise decimal digits only, 0..MAX_NGL;
    anything else raises ValueError."""
    if value is None:
        return 0
    if not re.fullmatch(r'[0-9]+', value) or not 0 <= int(value) <= MAX_NGL:
        raise ValueError(f'invalid QC_NGL={value!r}: expected an integer in 0..{MAX_NGL} '
                         f'(0 = CPU only, 99 = full GPU offload; unset for the default 0)')
    return int(value)


def threads_env_value(env=None):
    """(value, env name) for the threads request: QC_THREADS, else its
    CERTHEAD_THREADS alias, else (None, None)."""
    env = os.environ if env is None else env
    for name in THREADS_ENVS:
        value = env.get(name)
        if value is not None:
            return value, name
    return None, None


def threads_from_env(env=None):
    return parse_threads(threads_env_value(env)[0])


def thread_request(env=None):
    """-> {'requested': n, 'explicit': bool}; explicit = QC_THREADS/CERTHEAD_THREADS
    is set. An explicit request makes the binary's `llama_greedy: threads=…` line
    mandatory."""
    env = os.environ if env is None else env
    return {'requested': threads_from_env(env), 'explicit': threads_env_value(env)[0] is not None}


def thread_summary(request, *greedy_reports):
    """Requested vs effective threads for a result file. effective = the count every
    run's binary reported (None if any run lacks the line or they disagree)."""
    seen = {(r['binary'] or {}).get('threads') for r in greedy_reports}
    effective = seen.pop() if len(seen) == 1 else None
    return dict(request, effective=effective)


def positive_int(text):
    """argparse type: a strictly positive integer."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f'expected a positive integer, got {text!r}')
    if value < 1:
        raise argparse.ArgumentTypeError(f'expected a positive integer, got {value}')
    return value


def steps_arg(text):
    """argparse type: greedy steps, 1..MAX_STEPS (the binary's context bound)."""
    value = positive_int(text)
    if value > MAX_STEPS:
        raise argparse.ArgumentTypeError(f'at most {MAX_STEPS} steps (llama_greedy n_ctx), got {value}')
    return value


def ngl_arg(text):
    """argparse type: QC_NGL, 0..MAX_NGL."""
    try:
        return parse_ngl(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def select_prompts(meta, count):
    """First `count` prompts of a meta file and their expected IDs (None if absent).

    Raises ValueError instead of silently returning fewer prompts."""
    prompts = meta.get('prompts')
    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p for p in prompts):
        raise ValueError('meta has no non-empty prompt list')
    if count < 1:
        raise ValueError(f'requested {count} prompts, need at least 1')
    if count > len(prompts):
        raise ValueError(f'requested {count} prompts, meta has {len(prompts)}')
    ids = meta.get('promptIds')
    if ids is not None:
        if not isinstance(ids, list) or len(ids) != len(prompts):
            raise ValueError('meta promptIds does not match its prompts')
        ids = [list(x) for x in ids[:count]]
    return prompts[:count], ids


def check_files(bin_path, gguf):
    """Accurate errors for missing inputs (raises ValueError)."""
    if not Path(bin_path).is_file():
        raise ValueError(f'--bin {bin_path}: not found (run scripts/build_windows.cmd, '
                         'which builds tools/llama_greedy.cpp into build/bin)')
    if not Path(gguf).is_file():
        raise ValueError(f'--gguf {gguf}: file not found')


def load_meta(path):
    try:
        meta = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'--meta {path}: {exc}')
    if not isinstance(meta, dict):
        raise ValueError(f'--meta {path}: not a JSON object')
    return meta


def prepare(args, env=None):
    """Up-front checks shared by the wrappers (args has meta, prompts, bin, gguf).

    Returns (thread_request, meta, prompts, prompt_ids); raises ValueError with a
    message naming the offending option, before anything is run."""
    threads = thread_request(env)
    meta = load_meta(args.meta)
    try:
        prompts, prompt_ids = select_prompts(meta, args.prompts)
    except ValueError as exc:
        raise ValueError(f'--prompts {args.prompts} with --meta {args.meta}: {exc}')
    check_files(args.bin, args.gguf)
    return threads, meta, prompts, prompt_ids


def greedy_env(screen, audit=False, base=None):
    """Environment for one run: CERTHEAD_SCREEN/CERTHEAD_AUDIT set or removed,
    everything else (CERTHEAD_THREADS included) inherited."""
    env = dict(os.environ if base is None else base)
    for key, on in (('CERTHEAD_SCREEN', screen), ('CERTHEAD_AUDIT', audit)):
        if on:
            env[key] = '1'
        else:
            env.pop(key, None)
    return env


def greedy_command(bin_path, gguf, steps, prompts):
    """argv for one run. A `.py` binary runs under this interpreter (fake binaries in tests)."""
    prefix = [sys.executable] if str(bin_path).endswith('.py') else []
    return prefix + [str(bin_path), str(gguf), str(steps)] + list(prompts)


# ---------------------------------------------------------------- parsing

def _ints(text):
    return [int(x) for x in text.split()]


def parse_greedy(text):
    """llama_greedy stdout -> (runs, problems).

    runs: [{'promptIds', 'tokens', 'step0'?}] (the shape stored in result files),
    one per `prompt` line; a run without a tokens line has tokens None."""
    runs, problems = [], []
    cur = None
    for n, line in enumerate(text.splitlines(), 1):
        if line.startswith('prompt '):
            m = PROMPT_LINE.fullmatch(line)
            try:
                if m is None:
                    raise ValueError
                ids = _ints(m.group(2))
            except ValueError:
                problems.append(f'stdout line {n}: malformed prompt line {line[:80]!r}')
                cur = None
                continue
            if int(m.group(1)) != len(runs):
                problems.append(f'stdout line {n}: prompt label {m.group(1)}, expected {len(runs)}')
            cur = {'promptIds': ids, 'tokens': None}
            runs.append(cur)
        elif line.startswith('tokens:'):
            if cur is None or cur['tokens'] is not None:
                problems.append(f'stdout line {n}: tokens line without a prompt line')
                continue
            try:
                cur['tokens'] = _ints(line.split(':', 1)[1])
            except ValueError:
                problems.append(f'stdout line {n}: malformed tokens line')
                cur['tokens'] = []
        elif line.startswith('step0:'):
            if cur is None or cur['tokens'] is None or 'step0' in cur:
                problems.append(f'stdout line {n}: step0 line without a tokens line')
                continue
            try:
                parts = dict(kv.split('=', 1) for kv in line.split()[1:])
                cur['step0'] = {'best': int(parts['best']), 'score': float(parts['score']),
                                'finite': int(parts['finite'])}
            except (KeyError, ValueError):
                problems.append(f'stdout line {n}: malformed step0 line {line[:80]!r}')
    return runs, problems


def parse_header(stderr_text):
    """The `llama_greedy: threads=…` stderr line, or None (older binaries).

    backend/n_gpu_layers/device are None on headers older than the QC_NGL port."""
    m = HEADER_LINE.search(stderr_text or '')
    if m is None:
        return None
    return {'threads': int(m.group(1)), 'threadsBatch': int(m.group(2)), 'source': m.group(3),
            'nCtx': int(m.group(4)), 'nVocab': int(m.group(5)),
            'backend': m.group(6), 'nGpuLayers': int(m.group(7)) if m.group(7) is not None else None,
            'device': m.group(8).strip() if m.group(8) is not None else None}


def parse_audit(stderr_text):
    """`certhead:` audit lines -> (rows, problems). Lines that look like audit rows
    but do not parse (e.g. maxratio=nan) are problems, not silently dropped."""
    rows, problems = [], []
    for n, line in enumerate((stderr_text or '').splitlines(), 1):
        if 'certhead: seed=' not in line:
            continue
        m = AUDIT_LINE.search(line)
        if m is None:
            problems.append(f'stderr line {n}: malformed audit line {line.strip()[:120]!r}')
            continue
        g = m.groups()
        rows.append({'seed': int(g[0]), 'pick': int(g[1]), 'dense': int(g[2]), 'pickok': int(g[3]),
                     'survivors': int(g[4]), 'fallback': int(g[5]), 'violations': int(g[6]),
                     'maxratio': float(g[7])})
    return rows, problems


# ---------------------------------------------------------------- checks

def step0_marker(finite, vocab=None):
    """'screened' (one finite logit), 'dense' (full row) or 'invalid'."""
    if finite == 1:
        return 'screened'
    if finite > 1 and (vocab is None or finite == vocab):
        return 'dense'
    return 'invalid'


def check_greedy(runs, *, mode, steps, prompts, prompt_ids=None, vocab=None, returncode=0,
                 parse_problems=(), header=None, threads=None, threads_explicit=False,
                   ngl=None, backend=None):
    """Validate parsed runs of one mode. Returns a report (no exceptions).

    threads: expected count, checked against the binary's header line when present.
    threads_explicit: QC_THREADS (or its alias) was set, so the header line is mandatory.
    ngl/backend: expected QC_NGL / backend, checked against the header when given."""
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
    problems = [f'{mode}: {p}' for p in parse_problems]
    if returncode != 0:
        problems.append(f'{mode}: exit code {returncode}')
    if len(runs) != len(prompts):
        problems.append(f'{mode}: {len(runs)} prompt runs, expected {len(prompts)}')
    want = 'dense' if mode == 'dense' else 'screened'
    step0 = []
    for i, r in enumerate(runs):
        where = f'{mode}: prompt {i}'
        if not r['promptIds']:
            problems.append(f'{where} has no prompt IDs')
        elif prompt_ids is not None and i < len(prompt_ids) and r['promptIds'] != prompt_ids[i]:
            problems.append(f'{where} IDs {r["promptIds"][:8]} differ from the expected {prompt_ids[i][:8]}')
        toks = r['tokens']
        if toks is None:
            problems.append(f'{where} has no tokens line')
            toks = []
        elif len(toks) != steps:
            problems.append(f'{where} has {len(toks)} tokens, expected {steps}')
        if vocab is not None and any(not 0 <= t < vocab for t in toks):
            problems.append(f'{where} has token IDs outside [0, {vocab})')
        s0 = r.get('step0')
        if s0 is None:
            problems.append(f'{where} has no step0 line')
            step0.append(None)
            continue
        marker = step0_marker(s0['finite'], vocab)
        step0.append(dict(s0, marker=marker))
        if not math.isfinite(s0['score']):
            problems.append(f'{where} step0 score {s0["score"]} is not finite')
        if toks and s0['best'] != toks[0]:
            problems.append(f'{where} step0 best {s0["best"]} != first token {toks[0]}')
        if marker != want:
            detail = {'dense': 'a full logits row: the binary did not screen (stock llama.cpp or a rejected head)',
                      'screened': 'one finite logit: screening ran in a dense run',
                      'invalid': f'{s0["finite"]} finite logits' + (f' (vocab {vocab})' if vocab else '')}[marker]
            problems.append(f'{where} step0 marker is {marker!r}, expected {want!r}: {detail}')
    if header is None:
        # fail closed: a stale binary (fixed 24 threads, no header) must not label a thread sweep
        if threads_explicit:
            problems.append(f'{mode}: {THREADS_ENV}={threads} was requested but the binary printed no '
                            f'`llama_greedy: threads=` line (stale build without {THREADS_ENV} support? '
                            f'rebuild tools/llama_greedy.cpp)')
    else:
        if threads is not None and (header['threads'] != threads or header['threadsBatch'] != threads):
            problems.append(f'{mode}: binary used threads={header["threads"]}/{header["threadsBatch"]}, '
                            f'requested {threads}')
        if threads_explicit and header['source'] not in THREADS_ENVS:
            problems.append(f'{mode}: binary ignored {THREADS_ENV} (source={header["source"]})')
        if vocab is not None and header['nVocab'] != vocab:
            problems.append(f'{mode}: binary vocab {header["nVocab"]} != expected {vocab}')
        if backend is not None and header.get('backend') != backend:
            if header.get('backend') is None:
                problems.append(f'{mode}: --backend {backend} given but the binary header has no '
                                f'backend field (stale build without QC_NGL support? rebuild)')
            else:
                problems.append(f'{mode}: binary backend={header["backend"]}, expected {backend}')
        if ngl is not None:
            if header.get('nGpuLayers') is None:
                problems.append(f'{mode}: --ngl {ngl} given but the binary header has no '
                                f'n_gpu_layers field (stale build without QC_NGL support? rebuild)')
            elif header['nGpuLayers'] != ngl:
                problems.append(f'{mode}: binary used n_gpu_layers={header["nGpuLayers"]}, '
                                f'requested {ngl}')
    return {'kind': 'greedy', 'mode': mode, 'ok': not problems, 'problems': problems,
            'returncode': returncode, 'prompts': len(prompts), 'steps': steps,
            'runsParsed': len(runs), 'step0': step0, 'binary': header}


def check_greedy_output(stdout_text, returncode, *, mode, steps, prompts, prompt_ids=None, vocab=None,
                        stderr_text=None, threads=None, threads_explicit=False, ngl=None, backend=None):
    """parse_greedy + check_greedy. Returns (runs, report)."""
    runs, parse_problems = parse_greedy(stdout_text)
    report = check_greedy(runs, mode=mode, steps=steps, prompts=prompts, prompt_ids=prompt_ids, vocab=vocab,
                          returncode=returncode, parse_problems=parse_problems,
                          header=parse_header(stderr_text), threads=threads, threads_explicit=threads_explicit,
                          ngl=ngl, backend=backend)
    return runs, report


def compare_pair(dense_runs, screen_runs, require_identical=False, tolerance=SCORE_TOLERANCE):
    """Dense vs screened runs of the same prompts: prompt IDs, step-0 pick and
    score must agree; token differences are reported (fatal if require_identical)."""
    problems = []
    if len(dense_runs) != len(screen_runs):
        problems.append(f'pair: {len(dense_runs)} dense runs vs {len(screen_runs)} screened runs')
    differing = 0
    scores_match = len(dense_runs) == len(screen_runs)
    for i, (d, s) in enumerate(zip(dense_runs, screen_runs)):
        if d['promptIds'] != s['promptIds']:
            problems.append(f'pair: prompt {i} IDs differ between dense and screened runs')
        ds, ss = d.get('step0'), s.get('step0')
        if ds is None or ss is None:
            problems.append(f'pair: prompt {i} lacks a step0 line')
            scores_match = False
        else:
            if ds['best'] != ss['best']:
                problems.append(f'pair: prompt {i} step0 pick {ss["best"]} != dense {ds["best"]}')
            if not abs(ss['score'] - ds['score']) < tolerance:
                problems.append(f'pair: prompt {i} step0 score {ss["score"]} != dense {ds["score"]}')
                scores_match = False
        dt, st = d['tokens'] or [], s['tokens'] or []
        differing += sum(a != b for a, b in zip(dt, st)) + abs(len(dt) - len(st))
    if require_identical and differing:
        problems.append(f'pair: screened tokens differ from dense at {differing} positions')
    return {'kind': 'pair', 'ok': not problems, 'problems': problems,
            'tokensIdentical': differing == 0 and len(dense_runs) == len(screen_runs),
            'differingPositions': differing, 'step0ScoreMatchesDense': scores_match}


def check_audit(rows, *, prompts, steps, tokens=None, parse_problems=()):
    """Audit rows of one screened run. Zero violations AND zero pick mismatches are
    required; `tokens` (stdout tokens, flattened in prompt order) must equal the
    audited picks when given."""
    problems = [f'audit: {p}' for p in parse_problems]
    n = len(rows)
    expected = prompts * steps
    if n != expected:
        problems.append(f'audit: {n} audit lines, expected {expected} ({prompts} prompts x {steps} steps)')
    summary = {
        'positions': n, 'prompts': prompts, 'steps': steps,
        'violations': sum(r['violations'] for r in rows),
        'pickMismatches': sum(1 for r in rows if r['pickok'] == 0 or r['pick'] != r['dense']),
        'maxBoundUse': max((r['maxratio'] for r in rows), default=0.0),
        'meanSurvivors': (sum(r['survivors'] for r in rows) / n) if n else None,
        'fallbacks': sum(1 for r in rows if r['fallback']),
        'seedChanged': sum(1 for r in rows if r['seed'] != r['pick']),
    }
    if summary['violations'] != 0:
        problems.append(f"audit: {summary['violations']} interval violations")
    if summary['pickMismatches'] != 0:
        problems.append(f"audit: {summary['pickMismatches']} picks differ from the dense argmax")
    if tokens is not None and n == expected:
        picks, tokens = [r['pick'] for r in rows], list(tokens)
        if len(tokens) != n:
            problems.append(f'audit: {n} audited picks vs {len(tokens)} stdout tokens')
        elif picks != tokens:
            bad = next(i for i, (p, t) in enumerate(zip(picks, tokens)) if p != t)
            problems.append(f'audit: audited pick {picks[bad]} != stdout token {tokens[bad]} at position {bad}')
    return {'kind': 'audit', 'ok': not problems, 'problems': problems, 'summary': summary}


def combine(**parts):
    """Merge reports (None entries skipped) into one {'ok', 'problems', 'checks'}."""
    checks = {k: v for k, v in parts.items() if v is not None}
    problems = [p for v in checks.values() if isinstance(v, dict) for p in v.get('problems', [])]
    return {'ok': not problems, 'problems': problems, 'checks': checks}


def write_report(path, report):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(report, indent=1), encoding='utf-8')


def require(report, validation_out=None):
    """Write the report (if a path is given) and exit 1 with every problem when invalid."""
    write_report(validation_out, report)
    if not report['ok']:
        raise SystemExit('validation failed: ' + '; '.join(report['problems']))


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description='Validate captured llama_greedy output.')
    ap.add_argument('stdout', help='captured llama_greedy stdout')
    ap.add_argument('--mode', choices=MODES, required=True)
    ap.add_argument('--steps', type=steps_arg, required=True)
    ap.add_argument('--prompts', type=positive_int, required=True)
    ap.add_argument('--meta', default='cache/lfm3/meta.json',
                    help="expected prompts/promptIds/v ('' to skip ID and vocab checks)")
    ap.add_argument('--returncode', type=int, default=0)
    ap.add_argument('--stderr', help='captured stderr (threads/vocab header line)')
    ap.add_argument('--audit-stderr', help='captured stderr of a CERTHEAD_AUDIT=1 run (screen mode)')
    ap.add_argument('--threads', type=positive_int,
                    help='QC_THREADS value the captured run was started with (default: this '
                         "environment's QC_THREADS/CERTHEAD_THREADS); makes the binary's "
                         'threads line mandatory')
    ap.add_argument('--ngl', type=ngl_arg,
                    help='QC_NGL value the captured run must report (checked against the '
                         'binary header; a header without n_gpu_layers fails)')
    ap.add_argument('--backend', help='backend the captured run must report (CPU or CUDA)')
    ap.add_argument('--out', help='write the JSON report here (stdout always gets it)')
    args = ap.parse_args(argv)
    prompts, ids, vocab = [''] * args.prompts, None, None
    if args.meta:
        try:
            meta = json.loads(Path(args.meta).read_text(encoding='utf-8'))
            prompts, ids = select_prompts(meta, args.prompts)
        except (OSError, ValueError) as exc:
            ap.error(f'--meta {args.meta}: {exc}')
        vocab = meta.get('v')
    try:
        request = ({'requested': args.threads, 'explicit': True} if args.threads is not None
                   else thread_request())
    except ValueError as exc:
        ap.error(str(exc))
    read = lambda p: Path(p).read_text(encoding='utf-8', errors='replace') if p else None  # noqa: E731
    runs, greedy = check_greedy_output(read(args.stdout), args.returncode, mode=args.mode, steps=args.steps,
                                       prompts=prompts, prompt_ids=ids, vocab=vocab,
                                       stderr_text=read(args.stderr or args.audit_stderr),
                                       threads=request['requested'], threads_explicit=request['explicit'],
                                       ngl=args.ngl, backend=args.backend)
    audit = None
    if args.audit_stderr:
        if args.mode != 'screen':
            ap.error('--audit-stderr needs --mode screen')
        rows, problems = parse_audit(read(args.audit_stderr))
        audit = check_audit(rows, prompts=len(prompts), steps=args.steps, parse_problems=problems,
                            tokens=[t for r in runs for t in (r['tokens'] or [])])
    report = combine(**{args.mode: greedy, 'audit': audit})
    report['threads'] = thread_summary(request, greedy)
    print(json.dumps(report, indent=1))
    write_report(args.out, report)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())

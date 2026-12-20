"""`python -m quantcheck tui`: the interactive Textual front end of quant check.

With no arguments the setup screen prepares a benchmark or replay. Live mode
runs the check in a worker thread; the grid fills in from its events.
`--replay DIR|events.jsonl` plays a recorded run without a GPU. Textual is
optional: only this subcommand imports it, never the rest of the CLI.
"""
import math
import sys
from pathlib import Path

TUI_FLAGS = {'--replay': True, '--speed': True, '--exit-on-done': False, '--export-dir': True,
             '--headless': False}
REPLAY_FLAGS = set(TUI_FLAGS) | {'--noise-floor'}
REPLAY_SPEED = 1.0       # --replay default: recorded timing
RERUN_SPEED = 10.0       # r after a live run
EXIT_HOLD = 1.5          # seconds the final screen stays up with --exit-on-done
HEADLESS_SIZE = (160, 48)


def textual_available():
    try:
        import textual  # noqa: F401
    except ImportError:
        return False
    return True


def _has_tty():
    return all(bool(getattr(s, 'isatty', None)) and s.isatty() for s in (sys.stdin, sys.stdout))


def _run_app(app, headless=False):
    if headless:
        app.run(headless=True, size=HEADLESS_SIZE)
    else:
        app.run()


def verdict_line(app):
    """One ASCII line for stdout after a headless session: verdict and exit code."""
    state, code = app.state, app.final_exit_code()
    what = 'live run' if app.source.kind == 'live' else 'replay'
    v = state.verdict
    if v is None:
        msg = (state.error or {}).get('message') or app.stream_failure or 'no verdict'
        return f'tui {what}: ended without a verdict ({msg}), exit {code}'
    if not v['gated']:
        word = 'NO GATE'
    elif v['passed']:
        word = f"PASS, smallest passing quant {v['smallestQuant']}"
    else:
        word = 'FAIL, no quant meets every threshold'
    per = ''
    if v.get('backends'):
        per = ' (' + ', '.join(f"{b} {'PASS' if x['passed'] else ('FAIL' if x['passed'] is False else '-')}"
                               for b, x in v['backends'].items()) + ')'
    return f'tui {what}: {word}{per}, exit {code}'


def run_argv(argv):
    """tui argv -> the equivalent `run` argv (without the tui-only flags)."""
    out, i = ['run'], 1 if argv and argv[0] == 'tui' else 0
    while i < len(argv):
        a = argv[i]
        name = a.split('=', 1)[0]
        if name in TUI_FLAGS:
            i += 1 + (1 if TUI_FLAGS[name] and '=' not in a else 0)
            continue
        out.append(a)
        i += 1
    return out


def _speed(value, default):
    if value is None:
        return default
    if not math.isfinite(value) or value < 0:
        from ..cli import CliError
        raise CliError(f'--speed must be a number >= 0 (0 = no pauses), got {value}')
    return None if value == 0 else float(value)


def _replay_options(args, argv):
    from .. import cli, noise
    from ..events import EVENTS_FILE, EventError
    from ..replay import load_events
    extra = [a for a in argv[1:] if a.startswith('--') and a.split('=', 1)[0] not in REPLAY_FLAGS]
    if extra:
        raise cli.CliError(f'--replay plays a recorded run; it takes only --speed, --exit-on-done, '
                           f'--headless, --export-dir and --noise-floor (got {extra[0]})')
    path = Path(args.replay)
    events_path = path / EVENTS_FILE if path.is_dir() else path
    if not events_path.is_file():
        raise cli.CliError(f'no recorded run at {args.replay} (expected a run directory with '
                           f'{EVENTS_FILE} or an {EVENTS_FILE} file)')
    try:
        evs = load_events(events_path)
    except EventError as exc:
        raise cli.CliError(f'cannot replay: {exc}') from None
    run_dir = events_path.parent
    floor_path = args.noise_floor or (evs[0].get('provenance') or {}).get('noiseFloor')
    if not args.noise_floor and floor_path and not Path(floor_path).is_file() \
            and (run_dir / Path(floor_path).name).is_file():
        floor_path = (run_dir / Path(floor_path).name).as_posix()   # a copy shipped with the replay
    floor_doc, floor_note = None, None
    if args.noise_floor:
        floor_doc = cli._load_noise_floor(args.noise_floor)
    elif floor_path and Path(floor_path).is_file():
        try:
            floor_doc = cli._load_json(floor_path, 'noise floor')
            noise.check_noise_floor(floor_doc)
        except (cli.CliError, noise.NoiseError) as exc:
            floor_doc, floor_note = None, f'recorded noise floor unusable: {exc}'
    elif floor_path:
        floor_note = f'recorded noise floor {floor_path} not found'
    start = evs[0]
    default = None if args.headless else REPLAY_SPEED       # nobody watches a headless replay
    return evs, {
        'mode': 'replay', 'origin': events_path, 'runDir': run_dir,
        'speed': _speed(args.speed, default), 'rerunSpeed': _speed(args.speed, default),
        'thresholds': start.get('thresholds'), 'binary': (start.get('provenance') or {}).get('binary'),
        'noiseFloor': floor_doc, 'noiseFloorPath': floor_path if floor_doc is not None else None,
        'noiseNote': floor_note,
    }


def build_session(args, argv, *, exit_hold=None):
    """Shared preflight for flagged commands and the in-app setup screen."""
    exit_hold = EXIT_HOLD if exit_hold is None else exit_hold
    from .. import cli
    from .sources import LiveSource, ReplaySource
    if args.replay:
        evs, opts = _replay_options(args, argv)
        source = ReplaySource(evs, speed=opts['speed'], origin=opts['origin'])
    else:
        speed = _speed(args.speed, RERUN_SPEED)
        ctx = cli.prepare_run(args, run_argv(argv))
        source = LiveSource(ctx, cli.execute_run)
        opts = {'mode': 'live', 'origin': None, 'runDir': ctx['outDir'], 'speed': None,
                'rerunSpeed': speed, 'thresholds': ctx['thresholds'], 'binary': ctx['binary'],
                'noiseFloor': ctx['noiseFloor'], 'noiseFloorPath': ctx['noiseFloorPath'],
                'noiseNote': None}
    opts['exportDir'] = Path(args.export_dir) if args.export_dir else Path(opts['runDir']) / 'export'
    opts['exitOnDone'] = bool(args.exit_on_done)
    opts['exitHold'] = exit_hold
    return source, opts


def build_app(args, argv, *, exit_hold=None):
    from .app import QuantCheckApp
    if argv == ['tui']:
        return None, QuantCheckApp()
    source, opts = build_session(args, argv, exit_hold=exit_hold)
    return source, QuantCheckApp(source, opts)


def cmd_tui(args, argv):
    """Entry of the tui subcommand -> exit code (0/1/2, the same as run)."""
    from ..cli import CliError
    if not textual_available():
        raise CliError('the TUI needs Textual: pip install textual (or pip install -r requirements.txt); '
                       'every other quantcheck command works without it')
    if args.headless and not args.exit_on_done:
        raise CliError('--headless needs --exit-on-done (nothing can quit a headless session)')
    if not args.headless and not _has_tty():
        raise CliError('the TUI needs an interactive terminal (stdin/stdout is not a TTY); for scripts '
                       'and CI use: python -m quantcheck run ... (same arguments, same exit code)')
    _, app = build_app(args, argv, exit_hold=0 if args.headless else None)
    try:
        _run_app(app, headless=args.headless)
    finally:
        if app.source is not None:
            app.source.stop(wait=True)
        if app.live_source is not None and app.live_source is not app.source:
            app.live_source.stop(wait=True)
    if args.headless:
        print(verdict_line(app))
    return app.final_exit_code()

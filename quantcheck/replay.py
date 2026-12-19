"""Replay a recorded run: read <run>/events.jsonl and yield its events.

load_events() validates the whole file before anything is shown (fail closed
on bad JSON, a truncated last line, an unknown or malformed event, a seq gap,
time going backwards, a missing run_start or an event after the verdict);
replay() then yields the events with the original timing, faster, or without
delays. The TUI consumes live (events.Emitter) and replayed events the same way.
"""
import json
import time
from pathlib import Path

from .events import TERMINAL, EventError, _is_num, _nonneg_num, validate_event


def _reject_constant(name):
    raise EventError(f'non-finite number {name}')


def check_sequence(events, source='events'):
    """Fail closed unless `events` is one ordered run: run_start first, seq 0..n-1,
    t non-decreasing, nothing after a verdict or error. -> events."""
    if not isinstance(events, list) or not events:
        raise EventError(f'{source}: no events')
    prev_t = 0.0
    for i, ev in enumerate(events):
        where = f'{source} event {i + 1}'
        try:
            validate_event(ev)
        except EventError as exc:
            raise EventError(f'{where}: {exc}') from None
        if ev['seq'] != i:
            raise EventError(f"{where}: seq {ev['seq']} != {i}")
        if ev['t'] < prev_t:
            raise EventError(f"{where}: t {ev['t']} goes backwards")
        prev_t = ev['t']
        if i == 0 and ev['type'] != 'run_start':
            raise EventError(f'{where}: first event is {ev["type"]!r}, not run_start')
        if i > 0 and ev['type'] == 'run_start':
            raise EventError(f'{where}: second run_start')
        if i > 0 and events[i - 1]['type'] in TERMINAL:
            raise EventError(f"{where}: event after {events[i - 1]['type']}")
    return events


def parse_events(text, source='events'):
    """events.jsonl text -> validated list of events. Fail closed."""
    if not isinstance(text, str) or text == '':
        raise EventError(f'{source}: empty events file')
    if not text.endswith('\n'):
        raise EventError(f'{source}: last line is truncated (no newline)')
    events = []
    for i, line in enumerate(text[:-1].split('\n'), start=1):
        try:
            events.append(json.loads(line, parse_constant=_reject_constant))
        except json.JSONDecodeError as exc:
            raise EventError(f'{source} line {i}: invalid JSON ({exc})') from None
        except EventError as exc:
            raise EventError(f'{source} line {i}: {exc}') from None
    return check_sequence(events, source)


def load_events(path):
    """Read and validate an events.jsonl -> list of events."""
    try:
        text = Path(path).read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as exc:
        raise EventError(f'cannot read {path}: {exc}') from None
    return parse_events(text, str(path))


def dump_events(events):
    """Events -> events.jsonl text (the same encoding as events.EventsWriter)."""
    return ''.join(json.dumps(ev, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n'
                   for ev in events)


def trim_tops(events, ref_keep=1, quant_keep=2):
    """Smaller copy of a recorded run for a committed demo replay: positions where
    forced token, reference top-1 and quant top-1 agree keep only the first
    `ref_keep` / `quant_keep` entries of refTop / quantTop (quant top-2 is what the
    device view's quant margin needs); flips and every other field stay as recorded,
    so the grid, summaries, flips and verdict of the replay are unchanged."""
    if not (1 <= ref_keep and 2 <= quant_keep):
        raise EventError('trim_tops keeps at least the reference top-1 and the quant top-2')
    out = []
    for ev in check_sequence(list(events)):
        if ev['type'] == 'position' and ev['flip'] is None \
                and ev['token'] == ev['refToken'] == ev['quantToken']:
            ev = dict(ev, refTop={k: v[:ref_keep] for k, v in ev['refTop'].items()},
                      quantTop={k: v[:quant_keep] for k, v in ev['quantTop'].items()})
        out.append(ev)
    return check_sequence(out)


def replay(source, *, speed=1.0, max_delay=None, sleep=time.sleep):
    """Yield the events of a recorded run with their timing.

    `source` is an events.jsonl path or an already loaded list; the whole run is
    validated before the first event is yielded. speed 1.0 replays the original
    timing, 10 ten times faster, None without any delay; max_delay caps a
    single pause (seconds)."""
    if speed is not None and not (_is_num(speed) and speed > 0):
        raise EventError(f'speed must be a positive number or None, got {speed!r}')
    if max_delay is not None and not _nonneg_num(max_delay):
        raise EventError(f'max_delay must be a non-negative number or None, got {max_delay!r}')
    events = check_sequence(source) if isinstance(source, list) else load_events(source)
    prev = None
    for ev in events:
        if speed is not None and prev is not None:
            delay = (ev['t'] - prev) / speed
            if max_delay is not None:
                delay = min(delay, max_delay)
            if delay > 0:
                sleep(delay)
        prev = ev['t']
        yield ev

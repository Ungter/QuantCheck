"""Live progress events of a quant check run: TUI feed, events.jsonl, replay.

An Emitter numbers every event (`seq`), stamps it with seconds since the run
started (`t`), validates it against EVENT_FIELDS and hands it, in order, to
listeners (called in the emitting thread) and to subscriber queues (thread-safe,
for a UI thread; a closed emitter puts None as the end marker). EventsWriter is
a listener that appends one JSON line per event to <run>/events.jsonl;
replay.py reads such a file back. Emitter.cancel is a threading.Event: library
calls that got the emitter pass it to engine.run, so setting it terminates the
running qc_logits.

Every event has `type`, `seq`, `t` plus the fields of its type:
  run_start      format, models, reference, quants, backends, thresholds, provenance, out
  stage          stage (refpack|score|outcomes), status (start|progress|done), backend,
                 quant, preset, done, total, elapsed
  position       one teacher-forced position: prompt, label, index, token (forced),
                 refToken/refText (reference top-1), quantToken/quantText (quant top-1),
                 refMargin, flip (null|near_tie|confident), kld, refTop/quantTop
                 (top-5 {ids, logprobs, text})
  prompt_done    positions, agree, meanKld, nearTie, confident of one prompt
  quant_summary  positions, agree, agreement, meanKld, nearTie, confident, confidentRate
  case           preset, id, refPass, quantPass, class, firstDivergence, divergenceKind,
                 refMargin, refText, quantText (clipped)
  verdict        gated, passed, quants {name: {passed, failures}}, smallestQuant,
                 exitCode, backends (per-backend verdicts of a multi-backend run)
  error          message, cancelled
Backends are the CLI names 'cpu' / 'cuda'. Writing events never changes any
result file of the run.
"""
import json
import math
import queue
import threading
import time
from pathlib import Path

EVENTS_FORMAT = 'quantcheck-events/1'
EVENTS_FILE = 'events.jsonl'
STAGES = ('refpack', 'score', 'outcomes')
STAGE_STATUS = ('start', 'progress', 'done')
BACKENDS = ('cpu', 'cuda')
FLIP_CLASSES = ('near_tie', 'confident')                  # metrics.NEAR_TIE / CONFIDENT
OUTCOME_CLASSES = ('unchanged_pass', 'unchanged_fail', 'regression', 'improvement')
DIVERGENCE_KINDS = ('identical', 'token', 'length')
TOP_N = 5
TEXT_CLIP = 200
TERMINAL = ('verdict', 'error')
COMMON_FIELDS = ('type', 'seq', 't')


class EventError(ValueError):
    """An event, an event stream or an events file is malformed."""


# ------------------------------------------------------------------ checks

def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _nonneg_int(v):
    return _is_int(v) and v >= 0


def _nonneg_num(v):
    return _is_num(v) and v >= 0


def _str(v):
    return isinstance(v, str)


def _bool(v):
    return isinstance(v, bool)


def _dict(v):
    return isinstance(v, dict)


def _opt(check):
    def ok(v):
        return v is None or check(v)
    ok.optional = True
    return ok


def _enum(*values):
    def ok(v):
        return isinstance(v, str) and v in values
    return ok


def _list_of(check, nonempty=False):
    def ok(v):
        return isinstance(v, list) and (bool(v) or not nonempty) and all(check(x) for x in v)
    return ok


def _rate(v):
    return _is_num(v) and 0.0 <= v <= 1.0


def _top(v):
    if not isinstance(v, dict) or set(v) != {'ids', 'logprobs', 'text'}:
        return False
    ids, lps, text = v['ids'], v['logprobs'], v['text']
    if not all(isinstance(x, list) for x in (ids, lps, text)):
        return False
    return (1 <= len(ids) <= TOP_N and len(lps) == len(ids) and len(text) == len(ids)
            and all(_nonneg_int(x) for x in ids) and all(_is_num(x) and x <= 1e-6 for x in lps)
            and all(x is None or isinstance(x, str) for x in text))


def _verdict_quants(v):
    return isinstance(v, dict) and all(
        isinstance(name, str) and isinstance(q, dict) and set(q) == {'passed', 'failures'}
        and isinstance(q['passed'], bool) and _list_of(_dict)(q['failures'])
        for name, q in v.items())


def _flip(v):
    return v is None or (isinstance(v, str) and v in FLIP_CLASSES)


_flip.optional = True
_BACKEND = _enum(*BACKENDS)

EVENT_FIELDS = {
    'run_start': {
        'format': lambda v: v == EVENTS_FORMAT, 'models': _dict, 'reference': _str,
        'quants': _list_of(_str, nonempty=True), 'backends': _list_of(_BACKEND, nonempty=True),
        'thresholds': _dict, 'provenance': _dict, 'out': _opt(_str)},
    'stage': {
        'stage': _enum(*STAGES), 'status': _enum(*STAGE_STATUS), 'backend': _BACKEND,
        'quant': _opt(_str), 'preset': _opt(_str), 'done': _opt(_nonneg_int),
        'total': _opt(_nonneg_int), 'elapsed': _opt(_nonneg_num)},
    'position': {
        'backend': _BACKEND, 'quant': _str, 'prompt': _nonneg_int, 'label': _str,
        'index': _nonneg_int, 'token': _nonneg_int, 'refToken': _nonneg_int, 'refText': _opt(_str),
        'quantToken': _nonneg_int, 'quantText': _opt(_str), 'refMargin': _is_num, 'flip': _flip,
        'kld': _opt(_is_num), 'refTop': _top, 'quantTop': _top},
    'prompt_done': {
        'backend': _BACKEND, 'quant': _str, 'prompt': _nonneg_int, 'label': _str,
        'positions': _nonneg_int, 'agree': _nonneg_int, 'meanKld': _opt(_is_num),
        'nearTie': _nonneg_int, 'confident': _nonneg_int},
    'quant_summary': {
        'backend': _BACKEND, 'quant': _str, 'positions': _nonneg_int, 'agree': _nonneg_int,
        'agreement': _rate, 'meanKld': _opt(_is_num), 'nearTie': _nonneg_int,
        'confident': _nonneg_int, 'confidentRate': _rate},
    'case': {
        'backend': _BACKEND, 'quant': _str, 'preset': _str, 'id': _str, 'refPass': _bool,
        'quantPass': _bool, 'class': _enum(*OUTCOME_CLASSES), 'firstDivergence': _opt(_nonneg_int),
        'divergenceKind': _enum(*DIVERGENCE_KINDS), 'refMargin': _opt(_is_num),
        'refText': _str, 'quantText': _str},
    'verdict': {
        'gated': _bool, 'passed': _opt(_bool), 'quants': _verdict_quants,
        'smallestQuant': _opt(_str), 'exitCode': _nonneg_int, 'backends': _opt(_dict)},
    'error': {'message': _str, 'cancelled': _bool},
}


def validate_event(event):
    """Fail closed unless `event` is a well-formed event of a known type. -> event."""
    if not isinstance(event, dict):
        raise EventError('event is not a JSON object')
    kind = event.get('type')
    spec = EVENT_FIELDS.get(kind) if isinstance(kind, str) else None
    if spec is None:
        raise EventError(f'unknown event type {kind!r}')
    if not _nonneg_int(event.get('seq')):
        raise EventError(f'{kind}: seq must be a non-negative integer')
    if not _nonneg_num(event.get('t')):
        raise EventError(f'{kind}: t must be a non-negative finite number')
    expected = set(spec) | set(COMMON_FIELDS)
    missing = sorted(expected - set(event))
    if missing:
        raise EventError(f'{kind}: missing field(s) {missing}')
    extra = sorted(set(event) - expected)
    if extra:
        raise EventError(f'{kind}: unknown field(s) {extra}')
    for name, check in spec.items():
        if not check(event[name]):
            raise EventError(f'{kind}.{name}: invalid value {str(event[name])[:80]!r}')
    if kind in ('prompt_done', 'quant_summary') and event['agree'] > event['positions']:
        raise EventError(f'{kind}: agree > positions')
    return event


def backend_name(ngl):
    """QC_NGL -> CLI backend name ('cuda' when any layer is offloaded)."""
    return 'cuda' if int(ngl) > 0 else 'cpu'


def clip(text, limit=TEXT_CLIP):
    text = '' if text is None else str(text)
    return text if len(text) <= limit else text[:limit] + '...'


def finite_or_none(x):
    x = float(x)
    return x if math.isfinite(x) else None


def json_safe(obj):
    """Copy of a JSON-like value with non-finite floats replaced by None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


class PromptProgress:
    """engine.run on_record callback: one stage 'progress' event per finished prompt
    (its last pos line). `done` keeps counting across several runs."""

    def __init__(self, emitter, *, stage, backend, quant=None, preset=None, total=None, done=0):
        self.emitter, self.total, self.done = emitter, total, done
        self.where = {'stage': stage, 'backend': backend, 'quant': quant, 'preset': preset}
        self._n = 0

    def __call__(self, rec):
        if rec['type'] == 'prompt':
            self._n = rec['nPositions']
        elif rec['type'] == 'pos' and rec['pos'] + 1 == self._n:
            self.done += 1
            self.emitter.emit('stage', status='progress', done=self.done, total=self.total,
                              **self.where)


# ----------------------------------------------------------------- emitter

class EventsWriter:
    """Listener that appends each event as one JSON line (flushed) to `path`."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, 'w', encoding='utf-8', newline='\n')

    def __call__(self, event):
        self._f.write(json.dumps(event, ensure_ascii=False, separators=(',', ':'),
                                 allow_nan=False) + '\n')
        self._f.flush()

    def close(self):
        if not self._f.closed:
            self._f.close()


class Emitter:
    """Thread-safe event source for one run.

    emit(type, **fields) fills optional fields that were left out with None,
    validates, assigns seq/t under a lock and delivers the event to every
    listener and subscriber queue in seq order. Treat delivered events as
    read-only. `path` adds an EventsWriter that close() also closes."""

    def __init__(self, path=None, *, clock=time.monotonic):
        self._lock = threading.RLock()
        self._clock = clock
        self._t0 = clock()
        self._seq = 0
        self._listeners = []
        self._queues = []
        self._closed = False
        self._writer = None
        self.cancel = threading.Event()
        if path is not None:
            self._writer = EventsWriter(path)
            self._listeners.append(self._writer)

    @property
    def path(self):
        return self._writer.path if self._writer is not None else None

    @property
    def closed(self):
        return self._closed

    def add_listener(self, fn):
        with self._lock:
            self._listeners.append(fn)
        return fn

    def remove_listener(self, fn):
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    def subscribe(self, maxsize=0):
        """-> queue.Queue receiving every later event, then None once closed."""
        q = queue.Queue(maxsize)
        with self._lock:
            if self._closed:
                q.put(None)
            else:
                self._queues.append(q)
        return q

    def emit(self, kind, **fields):
        spec = EVENT_FIELDS.get(kind)
        if spec is None:
            raise EventError(f'unknown event type {kind!r}')
        extra = sorted(set(fields) - set(spec))
        if extra:
            raise EventError(f'{kind}: unknown field(s) {extra}')
        with self._lock:
            if self._closed:
                raise EventError('emitter is closed')
            event = {'type': kind, 'seq': self._seq,
                     't': round(max(0.0, self._clock() - self._t0), 6)}
            for name, check in spec.items():
                if name in fields:
                    event[name] = fields[name]
                elif getattr(check, 'optional', False):
                    event[name] = None
            validate_event(event)
            self._seq += 1
            for fn in list(self._listeners):
                fn(event)
            for q in self._queues:
                q.put(event)
        return event

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for q in self._queues:
                q.put(None)
            if self._writer is not None:
                self._writer.close()

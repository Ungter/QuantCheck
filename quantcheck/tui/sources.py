"""Event feeds of the TUI. Both run in a background thread and put events, then
None, on `queue`; the app drains it on a timer.

LiveSource runs cli.execute_run with an events.Emitter (stop() sets its cancel
event, which terminates the running qc_logits). ReplaySource plays a validated
list of recorded events with their timing (replay.replay) and can start again.
"""
import queue
import threading

from .. import events as qevents
from .. import replay as qreplay

EXIT_USAGE = 2
MAX_PAUSE = 1.0          # longest single replay pause, seconds (after the speed factor)


class ReplaySource:
    kind = 'replay'

    def __init__(self, events, *, speed=1.0, max_delay=MAX_PAUSE, origin=None):
        self.events = qreplay.check_sequence(list(events), str(origin or 'events'))
        self.speed, self.max_delay, self.origin = speed, max_delay, origin
        self.queue = None
        self._thread = None
        self._stop = threading.Event()

    @property
    def exit_code(self):
        """Exit code of the recorded run: its verdict's, 2 after an error or without one."""
        last = self.events[-1]
        return last['exitCode'] if last['type'] == 'verdict' else EXIT_USAGE

    @property
    def done(self):
        return self._thread is not None and not self._thread.is_alive()

    def start(self):
        """(Re)start from the first event -> a fresh queue."""
        self.stop()
        self._stop = threading.Event()
        self.queue = queue.Queue()
        self._thread = threading.Thread(target=self._play, args=(self.queue, self._stop),
                                        name='qc-tui-replay', daemon=True)
        self._thread.start()
        return self.queue

    def _play(self, q, stop):
        try:
            for ev in qreplay.replay(self.events, speed=self.speed, max_delay=self.max_delay,
                                     sleep=stop.wait):
                if stop.is_set():
                    break
                q.put(ev)
        finally:
            q.put(None)

    def stop(self, wait=False, timeout=5.0):
        self._stop.set()
        if wait and self._thread is not None:
            self._thread.join(timeout)


class LiveSource:
    kind = 'live'

    def __init__(self, ctx, execute):
        self.ctx, self._execute = ctx, execute
        self.emitter = None
        self.queue = None
        self.result = None       # execute's exit code
        self.failure = None      # message of the exception that ended the run
        self._thread = None

    @property
    def exit_code(self):
        return self.result if self.result is not None else EXIT_USAGE

    @property
    def done(self):
        return self._thread is not None and not self._thread.is_alive()

    def start(self):
        if self._thread is not None:
            raise RuntimeError('a live run starts only once')
        self.emitter = qevents.Emitter()
        self.queue = self.emitter.subscribe()
        self._thread = threading.Thread(target=self._run, name='qc-tui-run', daemon=True)
        self._thread.start()
        return self.queue

    def _run(self):
        try:
            self.result = self._execute(self.ctx, self.emitter)
        except Exception as exc:   # the run's error event carries the message too
            self.failure = str(exc) or type(exc).__name__
            self.result = EXIT_USAGE
        finally:
            self.emitter.close()

    def stop(self, wait=False, timeout=30.0):
        if self.emitter is not None and not self.done:
            self.emitter.cancel.set()
        if wait and self._thread is not None:
            self._thread.join(timeout)

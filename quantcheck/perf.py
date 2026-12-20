"""Decode speed and peak memory of a model run.

`MemorySampler` is a context manager around one engine run:

- kind 'cuda' (a GPU backend): polls `nvidia-smi --query-gpu=memory.used` every
  0.25 s and reports the peak minus the baseline taken in start(), before the
  model is launched. Per-process VRAM is not available on Windows (WDDM), so
  this is the whole-device delta.
- kind 'cpu': peak RSS (bytes) of this process's child processes via psutil
  (optional; without psutil the sampler is a no-op and reports None).
- kind None: no measurement.

`stop()` (and leaving the `with` block) -> the peak in bytes, or None.
"""
import subprocess
import threading

MEMORY_KINDS = ('vram', 'rss')
SAMPLE_INTERVAL = 0.25
MIB = 1024 * 1024
NVIDIA_SMI_CMD = ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits']


def _has_psutil():
    try:
        import psutil  # noqa: F401
    except Exception:
        return False
    return True


def read_vram_mib(runner=None):
    """Memory used on every GPU, summed in MiB, or None when nvidia-smi fails."""
    try:
        if runner is not None:
            out = runner(NVIDIA_SMI_CMD)
        else:
            res = subprocess.run(NVIDIA_SMI_CMD, capture_output=True, text=True, timeout=10)
            if res.returncode != 0:
                return None
            out = res.stdout
    except (OSError, subprocess.SubprocessError):
        return None
    vals = []
    for line in (out or '').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            vals.append(float(line))
        except ValueError:
            return None
    return sum(vals) if vals else None


def read_rss_bytes(pid=None):
    """Total RSS (bytes) of `pid` and its children, or of this process's children."""
    try:
        import psutil
    except Exception:
        return None
    try:
        if pid is None:
            procs = psutil.Process().children(recursive=True)
        else:
            root = psutil.Process(pid)
            procs = [root] + root.children(recursive=True)
        total = 0
        for p in procs:
            try:
                total += int(p.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        return total
    except Exception:
        return None


def performance_block(*, tokens, wall_seconds, timing=None, peak_bytes=None, memory_kind=None,
                      size_bytes=None):
    """The `performance` dict stored in fidelity.json (exact keys, other tools read them).

    `timing` is engine.run's streamed timing ({'decodeTokens', 'decodeSeconds',
    'tokensPerSecond', 'wallSeconds'}); without it the wall time over `tokens`
    positions stands in. tokensPerSecond and decodeSeconds are None when fewer
    than two tokens were decoded or the span is zero."""
    if timing is not None:
        n = int(timing['decodeTokens'])
        seconds = timing.get('decodeSeconds')
        tps = timing.get('tokensPerSecond')
    else:
        n = int(tokens)
        seconds = float(wall_seconds) if wall_seconds is not None else None
        tps = n / seconds if seconds else None
    return {'tokensPerSecond': tps, 'decodeTokens': n, 'decodeSeconds': seconds,
            'peakMemoryBytes': int(peak_bytes) if peak_bytes is not None else None,
            'memoryKind': memory_kind if peak_bytes is not None else None,
            'sizeBytes': int(size_bytes) if size_bytes is not None else None}


class MemorySampler:
    """Context manager: peak memory (bytes) of one run. See the module docstring."""

    def __init__(self, kind, *, interval=SAMPLE_INTERVAL, pid=None, runner=None):
        # Callers pass the backend name; accept both vocabularies.
        kind = {'cuda': 'vram', 'cpu': 'rss'}.get(kind, kind)
        self.kind = kind if kind in MEMORY_KINDS else None
        if self.kind == 'rss' and not _has_psutil():
            self.kind = None
        self.interval = interval
        self.pid = pid
        self.runner = runner
        self.baseline = None
        self.peak = None
        self._peak_sample = None
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        if self.kind == 'vram':
            return read_vram_mib(self.runner)
        if self.kind == 'rss':
            return read_rss_bytes(self.pid)
        return None

    def _take(self):
        v = self._sample()
        if v is not None and (self._peak_sample is None or v > self._peak_sample):
            self._peak_sample = v

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._take()

    def start(self, pid=None):
        """Take the baseline (before the model launches) and start polling."""
        if pid is not None:
            self.pid = pid
        self.peak = None
        self._peak_sample = None
        if self.kind is None:
            return self
        if self.kind == 'vram':
            self.baseline = self._sample()
            self._peak_sample = self.baseline
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """Stop polling -> the peak in bytes (None when nothing was measured)."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None
        if self.kind is None:
            self.peak = None
            return None
        self._take()
        if self._peak_sample is None:
            self.peak = None
        elif self.kind == 'vram':
            if self.baseline is None:
                self.peak = None
            else:
                self.peak = int(max(0.0, self._peak_sample - self.baseline) * MIB)
        else:
            self.peak = int(self._peak_sample)
        return self.peak

    @property
    def measured_kind(self):
        """The memory kind that was actually measured, or None."""
        return self.kind if self.peak is not None else None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

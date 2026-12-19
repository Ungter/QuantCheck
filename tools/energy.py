"""Linux RAPL CPU-package energy measurement for paired llama.cpp trials.

Opt-in only: nothing is read unless a meter is explicitly requested. The RAPL
driver exposes per-package counters under /sys/class/powercap/intel-rapl*/.
Each package has ``energy_uj`` (microjoules, wrapping at
``max_energy_range_uj``) and ``max_energy_range_uj``. Counters are summed
across all CPU packages; scope is reported as ``cpu-package`` (not
whole-device, and not the psys/DRAM domains).

Errors (missing meter, unreadable/permission-denied counter, missing wrap
range) are raised as ``MeterError`` with a message naming the path.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

DEFAULT_RAPL_ROOT = Path('/sys/class/powercap')
METER_NONE = 'none'
METER_RAPL = 'rapl'
METER_KINDS = (METER_NONE, METER_RAPL)
SCOPE_CPU_PACKAGE = 'cpu-package'


class MeterError(RuntimeError):
    """Raised when an energy meter is requested but unavailable or unreadable."""


def read_counter(path: Path) -> int:
    """Read a sysfs counter as an int, mapping OS errors to MeterError."""
    path = Path(path)
    try:
        text = path.read_text(encoding='ascii').strip()
    except PermissionError as exc:
        raise MeterError(
            f'permission denied reading {path} ({exc.strerror or exc}); run as root '
            f'or grant read access, e.g. chmod a+r {path}') from exc
    except FileNotFoundError as exc:
        raise MeterError(f'meter file missing: {path}') from exc
    except OSError as exc:
        raise MeterError(f'cannot read {path}: {exc}') from exc
    try:
        return int(text)
    except ValueError as exc:
        raise MeterError(f'invalid counter value in {path}: {text!r}') from exc


def find_rapl_packages(root=DEFAULT_RAPL_ROOT) -> list[Path]:
    """Return each physical CPU package once, across flat/nested/MSR/MMIO aliases.

    Sysfs can expose the same package through symlinked flat and nested paths,
    or through separate MSR and MMIO interfaces. Resolve paths and dedup by the
    package name as well, so energy is never counted twice. Discovery errors are
    fatal: silently dropping a package would produce a partial energy number.
    """
    root = Path(root)
    if not root.exists():
        return []
    candidates: list[Path] = []
    try:
        entries = sorted(root.iterdir())
    except OSError as exc:
        raise MeterError(f'cannot enumerate RAPL root {root}: {exc}') from exc
    for child in entries:
        try:
            is_dir = child.is_dir()
        except OSError as exc:
            raise MeterError(f'cannot inspect RAPL domain {child}: {exc}') from exc
        if not is_dir or not child.name.startswith('intel-rapl'):
            continue
        candidates.append(child)
        try:
            subdirs = sorted(child.iterdir())
        except OSError as exc:
            raise MeterError(f'cannot enumerate RAPL domain {child}: {exc}') from exc
        for sub in subdirs:
            try:
                if sub.is_dir():
                    candidates.append(sub)
            except OSError as exc:
                raise MeterError(f'cannot inspect RAPL domain {sub}: {exc}') from exc
    packages: list[Path] = []
    seen_paths: set[Path] = set()
    seen_ids: set[str] = set()
    for cand in candidates:
        energy_path = cand / 'energy_uj'
        try:
            energy_path.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise MeterError(f'cannot inspect {energy_path}: {exc}') from exc
        try:
            name = (cand / 'name').read_text(encoding='ascii').strip()
            resolved = cand.resolve(strict=True)
        except OSError as exc:
            raise MeterError(f'cannot read RAPL package identity for {cand}: {exc}') from exc
        if not name.startswith('package'):
            continue
        if resolved in seen_paths or name in seen_ids:
            continue
        seen_paths.add(resolved)
        seen_ids.add(name)
        packages.append(resolved)
    return packages


class RaplMeter:
    """Samples RAPL CPU-package energy counters, handling counter wrap."""

    kind = METER_RAPL
    scope = SCOPE_CPU_PACKAGE

    def __init__(self, packages, reader=read_counter):
        packages = [Path(p) for p in packages]
        if not packages:
            raise MeterError('no RAPL CPU-package meter to open')
        self._reader = reader
        self.paths = [str(p) for p in packages]
        self._pkgs = []
        for pkg in packages:
            max_path = pkg / 'max_energy_range_uj'
            if not max_path.is_file():
                raise MeterError(f'missing {max_path}: cannot handle counter wrap')
            max_range = reader(max_path)
            if max_range <= 0:
                raise MeterError(f'invalid max_energy_range_uj={max_range} in {max_path}')
            cur = reader(pkg / 'energy_uj')
            if cur < 0 or cur >= max_range:
                raise MeterError(f'invalid energy_uj={cur} in {pkg / "energy_uj"} (range {max_range})')
            self._pkgs.append({'dir': pkg, 'max': max_range, 'last': cur, 'total': 0})

    def _sample_uj(self) -> int:
        total = 0
        for pkg in self._pkgs:
            path = pkg['dir'] / 'energy_uj'
            cur = self._reader(path)
            if cur < 0 or cur >= pkg['max']:
                raise MeterError(f'invalid energy_uj={cur} in {path} (range {pkg["max"]})')
            delta = cur - pkg['last']
            if delta < 0:
                delta += pkg['max']
            pkg['total'] += delta
            pkg['last'] = cur
            total += pkg['total']
        return total

    def sample(self) -> int:
        """Accumulate one periodic sample; call during long runs to catch wraps."""
        return self._sample_uj()

    def start(self) -> int:
        """Snapshot cumulative counter state (microjoules) before a run."""
        return self._sample_uj()

    def stop(self, start_uj: int) -> float:
        """Return joules consumed since ``start()``."""
        return (self._sample_uj() - start_uj) / 1e6


def open_meter(kind=METER_NONE, rapl_root=None):
    """Return a meter for ``kind`` or None for ``none``; raise MeterError if unavailable."""
    if kind in (None, '', METER_NONE):
        return None
    if kind != METER_RAPL:
        raise MeterError(f'unknown energy meter {kind!r}; choices: {", ".join(METER_KINDS)}')
    root = DEFAULT_RAPL_ROOT if rapl_root is None else Path(rapl_root)
    packages = find_rapl_packages(root)
    if not packages:
        hint = (' — RAPL sysfs does not exist on Windows; the rapl meter requires Linux'
                if sys.platform.startswith('win') else '')
        raise MeterError(
            f'no RAPL CPU-package meter found under {root} '
            f'(expected intel-rapl*/package-* domains with energy_uj){hint}')
    return RaplMeter(packages)


def describe_meter(meter) -> dict:
    """Meter scope and sysfs paths for JSON output."""
    if meter is None:
        return {'kind': METER_NONE, 'scope': None, 'paths': [], 'packages': 0}
    return {
        'kind': meter.kind,
        'scope': meter.scope,
        'paths': [str(Path(p) / 'energy_uj') for p in meter.paths],
        'packages': len(meter.paths),
    }


def joules_per_token(joules, tokens):
    """J/token for a run; None when energy was not measured or no tokens."""
    if joules is None or not tokens:
        return None
    return joules / tokens


def paired_median_energy(dense_runs, screen_runs):
    """Paired median energy metrics across rounds, or None without energy data."""
    dense_j = [r.get('energyJoules') for r in dense_runs]
    screen_j = [r.get('energyJoules') for r in screen_runs]
    if not dense_j or not screen_j or any(v is None for v in dense_j + screen_j):
        return None
    dm = statistics.median(dense_j)
    sm = statistics.median(screen_j)
    out = {'joules': {'dense': dm, 'screen': sm, 'ratio': (sm / dm) if dm > 0 else None}}
    dense_jt = [r.get('joulesPerToken') for r in dense_runs]
    screen_jt = [r.get('joulesPerToken') for r in screen_runs]
    if any(v is None for v in dense_jt + screen_jt):
        out['joulesPerToken'] = None
    else:
        djm = statistics.median(dense_jt)
        sjm = statistics.median(screen_jt)
        out['joulesPerToken'] = {
            'dense': djm, 'screen': sjm, 'ratio': (sjm / djm) if djm > 0 else None}
    return out

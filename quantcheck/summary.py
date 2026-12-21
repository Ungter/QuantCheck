"""One machine-readable summary of a run directory (for `summary` and `run --json`).

Reads only result files, so it works on any finished run, including old ones:
fidelity.json, outcomes.json and report.json per backend (the first backend in
<run>, others in <run>/backends/<name>), plus devices.json and run.json.
"""
import json
import math
from pathlib import Path

from .report import quant_confidence

FILES = {'events': 'events.jsonl', 'fidelity': 'fidelity.json', 'outcomes': 'outcomes.json',
         'outputs': 'outputs.json', 'report': 'report.json', 'receipt': 'receipt.json',
         'results': 'results.html', 'devices': 'devices.json', 'run': 'run.json'}


class SummaryError(ValueError):
    """The directory is not a finished quantcheck run."""


def _load(path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise SummaryError(f'cannot read {path}: {exc}') from None


def _backend_dirs(run_dir, run_doc):
    names = (run_doc or {}).get('backends') or [(run_doc or {}).get('backend') or 'cpu']
    return [(name, run_dir if i == 0 else run_dir / 'backends' / name) for i, name in enumerate(names)]


def _run_backends(run_dir, run_doc):
    """Backend names of the run: run.json, else devices.json (report-only runs)."""
    names = (run_doc or {}).get('backends')
    if names:
        return [str(n) for n in names]
    devices = _load(run_dir / FILES['devices'])
    names = (devices or {}).get('backends')
    if isinstance(names, list) and names:
        return [str(n) for n in names]
    backend = (( _load(run_dir / FILES['report']) or {}).get('run') or {}).get('backend')
    if isinstance(backend, str) and backend:
        return [backend.lower()]
    return [str((run_doc or {}).get('backend') or 'cpu')]


def _merge_judgement(parts):
    parts = [p for p in parts if isinstance(p, dict) and p.get('tokens')]
    tokens = sum(p['tokens'] for p in parts)
    if not tokens:
        return None, None
    implausible = sum(p.get('implausible', 0) for p in parts)
    acceptance = sum(p.get('acceptance', 0) * p['tokens'] for p in parts) / tokens
    return implausible / tokens, acceptance


def _quant_rows(backend, fidelity, outcomes, report):
    """Rows of one backend, from fidelity.json (preferred) or report.json alone
    (older shared runs keep only the report)."""
    fidelity = fidelity or {}
    variant = (fidelity.get('variants') or [{}])[0]
    failures = {}
    verdict = (report or {}).get('verdict') or {}
    for f in verdict.get('failures') or []:
        if f.get('backend') in (None, backend):
            failures.setdefault(f.get('quant'), []).append(f)
    passing = set(verdict.get('passingQuants') or [])
    reported = {q.get('quant'): q for q in ((report or {}).get('fidelity') or {}).get('perQuant') or []
                if isinstance(q, dict)}
    rows = []
    for name, q in (variant.get('quants') or {}).items():
        m = q.get('metrics') or {}
        regressions, judgements = {}, [q.get('judgement')]
        for preset in (outcomes or {}).get('presets') or []:
            oq = (preset.get('quants') or {}).get(name) or {}
            regressions[Path(preset.get('file', '')).stem] = len(oq.get('regressions') or [])
            judgements.append(oq.get('judgement'))
        implausible, acceptance = _merge_judgement(judgements)
        perf = q.get('performance') or {}
        flips = m.get('flips') or {}
        entry = reported.get(name) or {}
        presets = ((report or {}).get('outcomes') or {}).get('presets') or []
        rows.append({
            'name': name, 'backend': backend,
            'sizeBytes': (q.get('quant') or {}).get('bytes'),
            'meanKld': (m.get('kld') or {}).get('mean'),
            'top1Agreement': (m.get('top1Agreement') or {}).get('rate'),
            'flips': {'nearTie': flips.get('nearTie'), 'confident': flips.get('confident')},
            'regressions': regressions,
            'implausibleRate': implausible, 'acceptance': acceptance,
            'tokensPerSecond': perf.get('tokensPerSecond'),
            'peakMemoryBytes': perf.get('peakMemoryBytes'),
            'gate': None if report is None else ('pass' if name in passing else 'fail'),
            'failures': failures.get(name, []),
            'uncertainty': entry.get('uncertainty'),
            'checks': entry.get('checks'),
            'confidence': quant_confidence(entry, presets),
        })
    return rows


def _report_quant_rows(backend, report):
    """Rows from a report.json only: no speed or memory, but every gated number."""
    if not isinstance(report, dict):
        return []
    verdict = report.get('verdict') or {}
    failures = {}
    for f in verdict.get('failures') or []:
        if f.get('backend') in (None, backend):
            failures.setdefault(f.get('quant'), []).append(f)
    passing = set(verdict.get('passingQuants') or [])
    presets = (report.get('outcomes') or {}).get('presets') or []
    regressions = {p.get('preset'): None for p in presets}
    rows = []
    for q in (report.get('fidelity') or {}).get('perQuant') or []:
        name = q.get('quant')
        if not isinstance(name, str):
            continue
        row = {
            'name': name, 'backend': backend,
            'sizeBytes': q.get('bytes'),
            'meanKld': q.get('kldMean'),
            'top1Agreement': (q.get('top1Agreement') or {}).get('rate'),
            'flips': {'nearTie': q.get('nearTieFlips'), 'confident': q.get('confidentFlips')},
            'regressions': dict(regressions), 'implausibleRate': q.get('implausibleRate'),
            'acceptance': (q.get('judgement') or {}).get('acceptance'),
            'tokensPerSecond': None, 'peakMemoryBytes': None,
            'gate': None if report is None else ('pass' if name in passing else 'fail'),
            'failures': failures.get(name, []),
        }
        for preset in presets:
            match = next((r for r in preset.get('perQuant') or [] if r.get('quant') == name), None)
            if match is not None:
                row['regressions'][preset.get('preset')] = match.get('regression')
        row['uncertainty'] = q.get('uncertainty')
        row['checks'] = q.get('checks')
        row['confidence'] = quant_confidence(q, presets)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- recommendation
def _norm_row(q):
    """Summary row (gate: pass/fail/None) or TUI row (passed: bool/None) -> one shape."""
    name = q.get('name') if q.get('name') is not None else q.get('quant')
    if not isinstance(name, str) or not name or not isinstance(q.get('backend'), str):
        return None
    summary_row = 'gate' in q
    if summary_row:
        gate = q.get('gate')
        gate = gate if gate in ('pass', 'fail') else None
    else:
        passed = q.get('passed')
        gate = 'pass' if passed is True else ('fail' if passed is False else None)
    return {'name': name, 'backend': q['backend'], 'gate': gate, 'pending': not summary_row and gate is None,
            'sizeBytes': q.get('sizeBytes'), 'peakMemoryBytes': q.get('peakMemoryBytes'),
            'meanKld': q.get('meanKld'), 'tokensPerSecond': q.get('tokensPerSecond')}


def _first_known(rows, key):
    for r in rows:
        if r.get(key) is not None:
            return r[key]
    return None


def _fmt_reason_bytes(n):
    return f'{n / 1e9:.2f} GB'


def _positive_bytes(value):
    """A positive finite byte count, else None (zero samples are unavailable)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _group_footprint(group, size):
    """Worst footprint across backends: peak memory when sampled (> 0), else that
    backend's file size; returns (bytes, kind)."""
    worst = None
    for r in group:
        peak = _positive_bytes(r['peakMemoryBytes'])
        if peak is not None:
            sample = (peak, 'peak memory')
        else:
            sample = (_positive_bytes(r['sizeBytes']) or size, 'file size')
        if worst is None or sample[0] > worst[0]:
            worst = sample
    return worst


def recommend_detail(quants, budget_bytes=None):
    """One recommendation for a whole run (every backend), as
    (recommendation-or-None, excluded quants, note).

    Eligible quants pass on every backend of the run and have a known size and
    KLD. A budget filters by peak memory (else file size); within the eligible
    set the best-quality pick is the lowest KLD (ties: faster), and without a
    budget the smallest eligible quant is recommended as well.
    """
    rows = [r for r in (_norm_row(q) for q in quants or ()) if r is not None]
    if any(r['pending'] for r in rows):
        return None, [], 'no quant passes on every backend yet'
    backends = list(dict.fromkeys(r['backend'] for r in rows))
    gated = any(r['gate'] is not None for r in rows)
    excluded, eligible = [], []
    for i, (name, group) in enumerate((n, [r for r in rows if r['name'] == n])
                                       for n in dict.fromkeys(r['name'] for r in rows)):
        if gated:
            bad = [b for b in backends
                   if len([r for r in group if r['backend'] == b]) != 1
                   or next(r for r in group if r['backend'] == b)['gate'] != 'pass']
            if bad:
                excluded.append({'quant': name, 'backend': group[0]['backend'],
                                 'reason': 'does not pass on every backend (' + ', '.join(bad) + ')'})
                continue
        size = _positive_bytes(_first_known(group, 'sizeBytes'))
        kld = _first_known(group, 'meanKld')
        if size is None:
            excluded.append({'quant': name, 'backend': group[0]['backend'], 'reason': 'unknown size'})
            continue
        if kld is None:
            excluded.append({'quant': name, 'backend': group[0]['backend'], 'reason': 'unknown KLD'})
            continue
        used, kind = _group_footprint(group, size)
        eligible.append({'name': name, 'backend': group[0]['backend'], 'order': i,
                         'sizeBytes': size, 'meanKld': kld,
                         'tokensPerSecond': _first_known(group, 'tokensPerSecond'),
                         'footprintBytes': used, 'footprintKind': kind})
    passing = 'passing ' if gated else ''
    if not eligible:
        failed_backend = any('every backend' in e['reason'] for e in excluded)
        note = ('no quant passes on every backend' if gated and failed_backend
                else f'no {passing}quant with a known size and KLD')
        return None, excluded, note

    def footprint(e):
        return (e['footprintBytes'], e['footprintKind'])

    fits = eligible
    budget_note = ''
    if budget_bytes is not None:
        fits = [e for e in eligible if footprint(e)[0] <= budget_bytes]
        if not fits:
            smallest = min(eligible, key=footprint)
            return None, excluded, (f'no {passing}quant fits {_fmt_reason_bytes(budget_bytes)} '
                                    f'(smallest: {smallest["name"]} at '
                                    f'{_fmt_reason_bytes(footprint(smallest)[0])})')
        budget_note = f' within the {_fmt_reason_bytes(budget_bytes)} budget'

    def quality(e):
        return (e['meanKld'], -(e['tokensPerSecond'] or 0.0), e['sizeBytes'], e['order'])

    def size(e):
        return (e['sizeBytes'], e['meanKld'], e['order'])

    best, smallest = min(fits, key=quality), min(fits, key=size)
    excl_note = ''
    if excluded:
        names = ', '.join(f"{e['quant']} ({e['reason']})" for e in excluded)
        excl_note = f'; excluded {names}'
    speed = (f", {best['tokensPerSecond']:.1f} tok/s" if best['tokensPerSecond'] is not None else '')
    best_used, best_kind = footprint(best)
    small_used, small_kind = footprint(smallest)
    no_gate = '' if gated else ' (no thresholds set)'
    gate_note = '; passes on every backend' if gated else no_gate
    picks = {
        'bestQuality': {
            'quant': best['name'], 'backend': best['backend'],
            'reason': (f"lowest KLD ({best['meanKld']:.4g}) among {passing}quants{budget_note} "
                       f"({best_kind} {_fmt_reason_bytes(best_used)}){speed}"
                       + gate_note + excl_note),
        },
        'smallest': {
            'quant': smallest['name'], 'backend': smallest['backend'],
            'reason': (f"smallest {passing}quant{no_gate} "
                       f"({_fmt_reason_bytes(smallest['sizeBytes'])})"
                       + (f" within the {_fmt_reason_bytes(budget_bytes)} budget"
                          if budget_bytes is not None else '')
                       + ('; passes on every backend' if gated else '') + excl_note),
        },
    }
    primary = picks['bestQuality'] if budget_bytes is not None else picks['smallest']
    used, kind = (best_used, best_kind) if budget_bytes is not None else (small_used, small_kind)
    rec = {'quant': primary['quant'], 'backend': primary['backend'], 'reason': primary['reason'],
           'budgetBytes': budget_bytes, 'footprintBytes': used, 'footprintKind': kind,
           'excluded': excluded, **picks}
    return rec, excluded, rec['reason']


def recommend(quants, budget_bytes=None):
    """The recommendation dict (see recommend_detail) or None when there is none."""
    rec, _, _ = recommend_detail(quants, budget_bytes)
    return rec


def summarize(run_dir, budget_gb=None):
    run_dir = Path(run_dir)
    run_doc = _load(run_dir / FILES['run'])
    if (run_doc is None and _load(run_dir / FILES['fidelity']) is None
            and _load(run_dir / FILES['report']) is None):
        raise SummaryError(f'{run_dir} is not a finished quantcheck run '
                           '(no run.json, fidelity.json or report.json)')
    quants, reference, gated = [], None, False
    reports = []
    for backend, bdir in _backend_dirs(run_dir, {'backends': _run_backends(run_dir, run_doc)}):
        fidelity = _load(bdir / FILES['fidelity'])
        report = _load(bdir / FILES['report'])
        if fidelity is None and report is None:
            raise SummaryError(f'missing {bdir / FILES["fidelity"]}')
        reports.append(report)
        gated = gated or report is not None
        if fidelity is not None:
            quants += _quant_rows(backend, fidelity, _load(bdir / FILES['outcomes']), report)
        else:
            quants += _report_quant_rows(backend, report)
        if reference is None and fidelity is not None:
            pack = (fidelity.get('variants') or [{}])[0].get('referencePack') or {}
            reference = {'path': (pack.get('model') or {}).get('path'),
                         'sizeBytes': (pack.get('model') or {}).get('bytes'),
                         'tokensPerSecond': (pack.get('performance') or {}).get('tokensPerSecond'),
                         'cached': pack.get('cached')}
    devices = _load(run_dir / FILES['devices'])
    if devices and isinstance(devices.get('verdict'), dict):
        verdict = devices['verdict']
        passed, smallest, exit_code = verdict.get('passed'), verdict.get('smallestQuant'), verdict.get('exitCode')
    elif reports and reports[0] is not None:
        verdict = reports[0].get('verdict') or {}
        passed, smallest = verdict.get('passed'), verdict.get('smallestQuant')
        exit_code = 0 if passed else 1
    else:
        passed = smallest = None
        exit_code = 0
    budget = None if budget_gb is None else float(budget_gb) * 1e9
    files = {k: (v if (run_dir / v).is_file() else None) for k, v in FILES.items() if k != 'run'}
    return {'ok': True, 'run': run_dir.as_posix(), 'exitCode': exit_code, 'gated': gated,
            'passed': passed, 'smallestPassingQuant': smallest, 'reference': reference,
            'backends': _run_backends(run_dir, run_doc), 'quants': quants,
            'recommendation': recommend(quants, budget), 'budgetGb': budget_gb, 'files': files}


def _fmt(value, kind):
    if value is None:
        return '-'
    if kind == 'pct':
        return f'{value * 100:.1f}%'
    if kind == 'gb':
        return f'{value / 1e9:.2f} GB'
    if kind == 'kld':
        return f'{value:.4f}' if value >= 1e-3 else f'{value:.2e}'
    return f'{value:.1f}'


def _fmt_ci(ci, kind):
    """95% interval as '[low-high]' (same units as the column), or '-'."""
    if not isinstance(ci, dict) or ci.get('low') is None or ci.get('high') is None:
        return '-'
    return f"[{_fmt(ci['low'], kind)}-{_fmt(ci['high'], kind)}]"


def text(summary):
    """Compact human table of a summary."""
    lines = [f"{summary['run']}: " + ('no thresholds set' if not summary['gated'] else
             ('PASS' if summary['passed'] else 'FAIL')
             + (f", smallest passing {summary['smallestPassingQuant']}" if summary['smallestPassingQuant'] else ''))]
    head = ('quant', 'device', 'size', 'KLD', 'KLD 95% CI', 'top-1', 'conf flips', 'implausible', 'tok/s',
            'peak mem', 'gate', 'confidence')
    rows = [head] + [(q['name'], q['backend'], _fmt(q['sizeBytes'], 'gb'), _fmt(q['meanKld'], 'kld'),
                      _fmt_ci((q.get('uncertainty') or {}).get('kldCi'), 'kld'),
                      _fmt(q['top1Agreement'], 'pct'), str(q['flips']['confident'] if q['flips']['confident'] is not None else '-'),
                      _fmt(q['implausibleRate'], 'pct'), _fmt(q['tokensPerSecond'], 'num'),
                      _fmt(q['peakMemoryBytes'], 'gb'), (q['gate'] or '-').upper(),
                      q.get('confidence') or '-')
                     for q in summary['quants']]
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    lines += ['  '.join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    rec = summary['recommendation']
    if rec:
        lines.append(f"recommendation: {rec['quant']} on {rec['backend']} ({rec['reason']})")
        best = rec.get('bestQuality')
        if best and best['quant'] != rec['quant']:
            lines.append(f"best quality: {best['quant']} on {best['backend']} ({best['reason']})")
    return '\n'.join(lines)

"""One machine-readable summary of a run directory (for `summary` and `run --json`).

Reads only result files, so it works on any finished run, including old ones:
fidelity.json, outcomes.json and report.json per backend (the first backend in
<run>, others in <run>/backends/<name>), plus devices.json and run.json.
"""
import json
from pathlib import Path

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


def _merge_judgement(parts):
    parts = [p for p in parts if isinstance(p, dict) and p.get('tokens')]
    tokens = sum(p['tokens'] for p in parts)
    if not tokens:
        return None, None
    implausible = sum(p.get('implausible', 0) for p in parts)
    acceptance = sum(p.get('acceptance', 0) * p['tokens'] for p in parts) / tokens
    return implausible / tokens, acceptance


def _quant_rows(backend, fidelity, outcomes, report):
    variant = (fidelity.get('variants') or [{}])[0]
    failures = {}
    verdict = (report or {}).get('verdict') or {}
    for f in verdict.get('failures') or []:
        if f.get('backend') in (None, backend):
            failures.setdefault(f.get('quant'), []).append(f)
    passing = set(verdict.get('passingQuants') or [])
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
        })
    return rows


def recommend(quants, budget_bytes=None):
    """Best-quality (lowest KLD) passing quant whose peak memory (else file size)
    fits the budget; ties go to the faster one. Without a budget: the smallest
    passing quant. Ungated runs consider every quant."""
    gated = any(q['gate'] is not None for q in quants)
    pool = [q for q in quants if q['gate'] == 'pass'] if gated else list(quants)
    if not pool:
        return None
    if budget_bytes is None:
        best = min(pool, key=lambda q: (q['sizeBytes'] or 0, q['meanKld'] or 0))
        return {'quant': best['name'], 'backend': best['backend'],
                'reason': 'smallest passing quant' if gated else 'smallest quant (no thresholds set)'}
    fits = [q for q in pool if (q['peakMemoryBytes'] or q['sizeBytes'] or 0) <= budget_bytes]
    if not fits:
        return None
    best = min(fits, key=lambda q: (q['meanKld'] if q['meanKld'] is not None else float('inf'),
                                    -(q['tokensPerSecond'] or 0)))
    used = 'peak memory' if best['peakMemoryBytes'] else 'file size'
    return {'quant': best['name'], 'backend': best['backend'],
            'reason': f'lowest KLD among {"passing " if gated else ""}quants within the budget ({used})'}


def summarize(run_dir, budget_gb=None):
    run_dir = Path(run_dir)
    run_doc = _load(run_dir / FILES['run'])
    if run_doc is None and _load(run_dir / FILES['fidelity']) is None:
        raise SummaryError(f'{run_dir} is not a finished quantcheck run (no run.json or fidelity.json)')
    quants, reference, gated = [], None, False
    reports = []
    for backend, bdir in _backend_dirs(run_dir, run_doc):
        fidelity = _load(bdir / FILES['fidelity'])
        if fidelity is None:
            raise SummaryError(f'missing {bdir / FILES["fidelity"]}')
        report = _load(bdir / FILES['report'])
        reports.append(report)
        gated = gated or report is not None
        quants += _quant_rows(backend, fidelity, _load(bdir / FILES['outcomes']), report)
        if reference is None:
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
            'backends': [b for b, _ in _backend_dirs(run_dir, run_doc)], 'quants': quants,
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


def text(summary):
    """Compact human table of a summary."""
    lines = [f"{summary['run']}: " + ('no thresholds set' if not summary['gated'] else
             ('PASS' if summary['passed'] else 'FAIL')
             + (f", smallest passing {summary['smallestPassingQuant']}" if summary['smallestPassingQuant'] else ''))]
    head = ('quant', 'device', 'size', 'KLD', 'top-1', 'conf flips', 'implausible', 'tok/s', 'peak mem', 'gate')
    rows = [head] + [(q['name'], q['backend'], _fmt(q['sizeBytes'], 'gb'), _fmt(q['meanKld'], 'kld'),
                      _fmt(q['top1Agreement'], 'pct'), str(q['flips']['confident'] if q['flips']['confident'] is not None else '-'),
                      _fmt(q['implausibleRate'], 'pct'), _fmt(q['tokensPerSecond'], 'num'),
                      _fmt(q['peakMemoryBytes'], 'gb'), (q['gate'] or '-').upper())
                     for q in summary['quants']]
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    lines += ['  '.join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    rec = summary['recommendation']
    if rec:
        lines.append(f"recommendation: {rec['quant']} on {rec['backend']} ({rec['reason']})")
    return '\n'.join(lines)

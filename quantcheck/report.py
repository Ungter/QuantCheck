"""Report (JSON + single self-contained HTML) and the CI verdict (roadmap step 4).

build_report() takes a quantcheck-fidelity/1 result (metrics.py per quant) and a
quantcheck-outcomes/1 result (outcomes.py per preset), applies the thresholds
from config.py and returns the report dict:

  verdict      pass/fail, the smallest quant (by GGUF bytes) meeting every
               threshold, the list of failing (quant, metric, value, threshold)
               and the gate mode ('default' or opt-in 'strict')
  uncertainty  per quant: 95% prompt-bootstrap intervals for the gated mean KLD
               and confident flip rate, and per check a confidence label
               ('clear pass' / 'borderline' / 'clear fail'); per outcome row
               net regressions and the exact one-sided McNemar p-value
  fidelity     per quant: mean KLD, top-1 agreement, confident / near-tie flips
  outcomes     per preset and quant: outcome classes and regressions
  flagged      top confident flips (decoded text + reference margin) and top
               outcome regressions (reference vs quant text, reference margin)
  noiseFloor   'not measured' until a quantcheck-noise/1 floor is given; when
               given, per quant it adds flipsAboveFloor, confidentFlipRateAboveFloor
               and kldMeanAboveFloor, and those above-floor values are gated
    judgement    per quant: the reference judgement of the quant's own answers
               (fidelity.json quants[name].judgement) as judgement and
               implausibleRate; max_implausible_rate (when set) fails a quant
               above it with metric 'implausible_rate'

render_html() writes the whole report as one HTML file with inline CSS and an
inline SVG fidelity curve: no scripts, no external assets.
"""
import html
import math
import time
from pathlib import Path

from . import config as qconfig
from . import judge as qjudge
from . import metrics
from . import noise as qnoise

REPORT_FORMAT = 'quantcheck-report/1'
NOISE_FLOOR = {'status': 'not measured',
               'note': 'reference-vs-reference noise floor across threads and backends is '
                       'measured in phase 5; until then flips above the margin threshold are '
                       'reported without subtracting a floor'}
MAX_FLAGGED_FLIPS = 10
MAX_FLAGGED_REGRESSIONS = 12


class ReportError(RuntimeError):
    """The fidelity/outcome results or the thresholds cannot produce a report."""


def _mean(values):
    return sum(values) / len(values) if values else None


def _fmt_float(v, digits=6):
    if v is None:
        return 'n/a'
    if isinstance(v, float) and not math.isfinite(v):
        return 'inf' if v > 0 else 'nan'
    return f'{v:.{digits}f}'


def _implausible_cell(judgement):
    """'implausible/tokens (rate)' for the fidelity table, or 'n/a' without a judgement."""
    if not isinstance(judgement, dict) or not judgement.get('tokens'):
        return 'n/a'
    return (f"{judgement['implausible']}/{judgement['tokens']} "
            f"({judgement['implausibleRate'] * 100:.2f}%)")


def _fmt_bytes(n):
    if n is None:
        return 'n/a'
    for unit in ('B', 'KiB', 'MiB', 'GiB'):
        if n < 1024 or unit == 'GiB':
            return f'{n:.1f} {unit}' if unit != 'B' else f'{n} B'
        n /= 1024.0
    return f'{n} B'


def _finite_number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _prompt_stats(m, margin_floor):
    """Validate coverage of one variant and count flips at the report's cutoff.

    A missing prompt invalidates both intervals. If only the KLD or flip data
    disagree with the variant totals, keep the other metric's interval.
    """
    prompts = m.get('perPrompt')
    if not isinstance(prompts, list) or not prompts:
        return []
    examples = {}
    if margin_floor is not None:
        for ex in m.get('flipExamples') or []:
            if isinstance(ex, dict) and type(ex.get('prompt')) is int:
                examples.setdefault(ex['prompt'], []).append(ex.get('refMargin'))
    seen = set()
    stats = []
    kld_ok = flips_ok = True
    raw_confident = total_flips = 0
    for pp in prompts:
        if not isinstance(pp, dict):
            return []
        pi, n = pp.get('prompt'), pp.get('positions')
        if (type(pi) is not int or pi < 0 or pi in seen or type(n) is not int or n <= 0):
            return []
        seen.add(pi)
        mean = pp.get('meanKld')
        kld_ok = kld_ok and _finite_number(mean)
        flips = pp.get('flips') if isinstance(pp.get('flips'), dict) else {}
        count, total = flips.get('confident'), flips.get('total')
        if type(count) is not int or type(total) is not int or not 0 <= count <= total <= n:
            flips_ok = False
        else:
            raw_confident += count
            total_flips += total
            if margin_floor is not None:
                # Old runs may only have confident margins or capped examples.
                # They are usable only if they cover every flip needed at this cutoff.
                margins = pp.get('flipMargins', examples.get(pi, []))
                if 'flipMargins' not in pp and 'confidentMargins' in pp:
                    margins = pp['confidentMargins']
                    total = count
                if not isinstance(margins, list) or len(margins) != total or not all(
                        _finite_number(x) for x in margins):
                    flips_ok = False
                else:
                    count = sum(x > margin_floor for x in margins)
        stats.append({'prompt': pi, 'positions': n, 'meanKld': mean, 'confident': count})
    positions = sum(s['positions'] for s in stats)
    if positions != m['positions']:
        return []
    if kld_ok:
        mean = math.fsum(s['positions'] * s['meanKld'] for s in stats) / positions
        kld_ok = math.isclose(mean, m['kld']['mean'], abs_tol=1e-12)
    flips = m['flips']
    flips_ok = (flips_ok and raw_confident == flips['confident']
                and total_flips == flips['confident'] + flips['nearTie']
                and math.isclose(raw_confident / positions, flips['confidentRateOfPositions']))
    if flips_ok and margin_floor is not None:
        margins = flips.get('refMargins') or []
        flips_ok = (len(margins) == total_flips and sum(x > margin_floor for x in margins)
                    == sum(s['confident'] for s in stats))
    for s in stats:
        if not kld_ok:
            s['meanKld'] = None
        if not flips_ok:
            s['confident'] = None
    return stats


def summarize_fidelity(fidelity, *, flip_margin_floor=None):
    """quantcheck-fidelity/1 -> per-quant aggregates across variants."""
    if not isinstance(fidelity, dict) or fidelity.get('format') != 'quantcheck-fidelity/1':
        raise ReportError('fidelity result: expected format quantcheck-fidelity/1')
    variants = fidelity.get('variants')
    if not isinstance(variants, list) or not variants:
        raise ReportError('fidelity result: no variants')
    names = list(fidelity.get('expectedOrder') or [])
    for v in variants:
        if not isinstance(v, dict) or not isinstance(v.get('quants'), dict):
            raise ReportError('fidelity result: variant without quants')
        for name in v['quants']:
            if name not in names:
                names.append(name)
    if not names:
        raise ReportError('fidelity result: no quants')
    per_quant = []
    for name in names:
        klds, flip_rates, agree, total, conf, near, positions, k = [], [], 0, 0, 0, 0, 0, None
        bytes_, sha, engine = None, None, None
        flip_margins = []
        prompt_stats = []
        chat_template = None
        judgements = []
        for v in variants:
            q = v['quants'].get(name)
            if q is None:
                raise ReportError(f'fidelity result: quant {name} missing from variant {v.get("chat")!r}')
            m = q.get('metrics')
            if not isinstance(m, dict) or 'kld' not in m or 'flips' not in m:
                raise ReportError(f'fidelity result: quant {name} has no metrics')
            klds.append(float(m['kld']['mean']))
            flip_rates.append(float(m['flips']['confidentRateOfPositions']))
            agree += int(m['top1Agreement']['agree'])
            total += int(m['top1Agreement']['total'])
            conf += int(m['flips']['confident'])
            near += int(m['flips']['nearTie'])
            positions += int(m['positions'])
            flip_margins.extend(float(x) for x in m['flips'].get('refMargins') or [])
            # Every variant must contribute. Never bootstrap just the surviving subset.
            if prompt_stats is not None:
                stats = _prompt_stats(m, flip_margin_floor)
                if stats:
                    prompt_stats.extend(stats)
                else:
                    prompt_stats = None
            tmpl = q.get('chatTemplate')
            if isinstance(tmpl, dict):
                if chat_template is None:
                    chat_template = dict(tmpl)
                else:
                    chat_template['matches'] = (bool(chat_template.get('matches'))
                                                and bool(tmpl.get('matches')))
            if isinstance(q.get('judgement'), dict):
                judgements.append(q['judgement'])
            k = int(m['k'])
            quant = q.get('quant') or {}
            bytes_ = quant.get('bytes', bytes_)
            sha = quant.get('sha256', sha)
            engine = q.get('engine', engine)
        judgement = qjudge.aggregate(judgements)
        per_quant.append({
            'quant': name,
            'bytes': bytes_,
            'sha256': sha,
            'positions': positions,
            'k': k,
            'kldMean': _mean(klds),
            'kldByVariant': klds,
            'confidentFlipRate': _mean(flip_rates),
            'confidentFlipRateByVariant': flip_rates,
            'top1Agreement': {'agree': agree, 'total': total, 'rate': agree / total if total else None},
            'confidentFlips': conf,
            'nearTieFlips': near,
            'flipsTotal': conf + near,
            'flipMargins': flip_margins,
            'promptStats': prompt_stats,
            'chatTemplate': chat_template,
            'judgement': judgement,
            'implausibleRate': judgement['implausibleRate'] if judgement else None,
            'engine': engine,
        })
    return per_quant


def _noise_block(noise_floor, noise_ref):
    """quantcheck-noise/1 (or None) -> report noiseFloor block. Fail closed."""
    if noise_floor is None:
        return dict(NOISE_FLOOR)
    try:
        qnoise.check_noise_floor(noise_floor)
    except qnoise.NoiseError as exc:
        raise ReportError(str(exc)) from None
    f = noise_floor['floor']
    ref = noise_ref or {}
    return {
        'status': 'measured',
        'note': ('flips and KLD are reported and gated above this floor: flips with a reference '
                 'margin above flipMaxMargin, mean KLD above kldMeanMax'),
        'source': ref.get('file'),
        'sha256': ref.get('sha256'),
        'modelSha256': (noise_floor.get('model') or {}).get('sha256'),
        'promptsSha256': (noise_floor.get('workload') or {}).get('promptsSha256'),
        'base': noise_floor.get('base'),
        'kldMeanMax': f['kldMeanMax'],
        'kldMaxMax': f['kldMaxMax'],
        'flipMaxMargin': f['flipMaxMargin'],
        'confidentFlipRateMax': f['confidentFlipRateMax'],
        'marginThreshold': f['marginThreshold'],
        'threads': f.get('threads'),
        'backends': f.get('backends'),
        'selfCheck': noise_floor.get('selfCheck'),
        'engine': noise_floor.get('engine'),
        'configs': [{'label': c['label'], 'mode': c.get('mode'), 'backend': c.get('backend'),
                     'threads': c.get('threads'), 'kldMean': c['kld'].get('mean'),
                     'kldMax': c['kld'].get('max'), 'flipsTotal': c['flips'].get('total'),
                     'confidentFlips': c['flips'].get('confident'),
                     'maxFlipMargin': c['flips'].get('maxRefMargin')}
                    for c in noise_floor.get('configs', [])],
    }


def _collect_flagged(fidelity, outcomes, quant_names, min_margin=None):
    flips = []
    for v in fidelity['variants']:
        labels = ((v.get('referencePack') or {}).get('workload') or {}).get('promptLabels') or []
        for name in quant_names:
            m = v['quants'][name]['metrics']
            for ex in m.get('flipExamples') or []:
                if ex.get('class') != metrics.CONFIDENT:
                    continue
                if min_margin is not None and float(ex.get('refMargin') or 0.0) <= float(min_margin):
                    continue
                pi = ex.get('prompt')
                label = labels[pi] if isinstance(pi, int) and 0 <= pi < len(labels) else f'p{pi}'
                flips.append({
                    'quant': name,
                    'variant': 'chat' if v.get('chat') else 'plain',
                    'prompt': pi, 'promptLabel': label, 'pos': ex.get('pos'),
                    'refMargin': ex.get('refMargin'), 'class': ex.get('class'),
                    'refToken': ex.get('refToken'), 'quantToken': ex.get('quantToken'),
                    'refText': ex.get('refText'), 'quantText': ex.get('quantText'),
                    'context': ex.get('context'),
                })
    flips.sort(key=lambda e: (-(e['refMargin'] if e['refMargin'] is not None else -1.0),
                              quant_names.index(e['quant'])))
    regs = []
    for preset in outcomes.get('presets') or []:
        stem = Path(preset['file']).stem
        for name in quant_names:
            q = (preset.get('quants') or {}).get(name)
            if q is None:
                continue
            for item in q.get('regressions') or []:
                regs.append({
                    'quant': name, 'preset': stem, 'id': item.get('id'),
                    'refMargin': item.get('refMargin'),
                    'firstDivergence': item.get('firstDivergence'),
                    'refText': item.get('refText'), 'quantText': item.get('quantText'),
                    'refReason': item.get('refReason'), 'quantReason': item.get('quantReason'),
                })
    regs.sort(key=lambda e: (-(e['refMargin'] if e['refMargin'] is not None else -1.0),
                             quant_names.index(e['quant']), str(e['id'])))
    return flips[:MAX_FLAGGED_FLIPS], regs[:MAX_FLAGGED_REGRESSIONS]


def build_report(fidelity, outcomes, thresholds, *, receipt_ref=None, created=None,
                 noise_floor=None, noise_ref=None):
    """Fidelity + outcomes + thresholds (+ noise floor) -> report dict."""
    if not isinstance(outcomes, dict) or outcomes.get('format') != 'quantcheck-outcomes/1':
        raise ReportError('outcomes result: expected format quantcheck-outcomes/1')
    if not qconfig.has_thresholds(thresholds):
        raise ReportError('no thresholds configured: give a config file (quantcheck.toml) or '
                          '--max-kld / --max-confident-flip-rate / --max-outcome-regressions')
    noise_block = _noise_block(noise_floor, noise_ref)
    measured = noise_block['status'] == 'measured'
    effective_margin = (max(float(thresholds['marginThreshold']), float(noise_block['flipMaxMargin']))
                        if measured else float(thresholds['marginThreshold']))
    per_quant = summarize_fidelity(fidelity, flip_margin_floor=effective_margin if measured else None)
    quant_names = [q['quant'] for q in per_quant]
    strict = thresholds.get('gate', 'default') == 'strict'
    failures = []
    for q in per_quant:
        q['failures'] = []
        q['checks'] = []
        margins = [float(m) for m in q.pop('flipMargins', None) or []]
        prompt_stats = q.pop('promptStats', None) or []
        if measured:
            above = [m for m in margins if m > effective_margin]
            q['flipsAboveFloor'] = len(above)
            q['confidentFlipRateAboveFloor'] = (len(above) / q['positions']) if q['positions'] else None
            q['kldMeanAboveFloor'] = max(0.0, float(q['kldMean']) - float(noise_block['kldMeanMax']))
        # 95% prompt-bootstrap intervals for the gated values (above the floor when measured)
        q['uncertainty'] = metrics.prompt_uncertainty(
            prompt_stats, kld_floor=float(noise_block['kldMeanMax']) if measured else 0.0)

        def gate_check(check, failed_default, failure_fields):
            """Record one check; append a failure when the active gate fails it."""
            q['checks'].append(check)
            failure = None
            if failed_default:
                failure = dict(failure_fields)
            elif strict and check['confidence'] != metrics.CLEAR_PASS:
                failure = dict(failure_fields, confidence=check['confidence'])
                if check.get('ci') is not None:
                    failure['ci'] = check['ci']
            if failure is not None:
                q['failures'].append(failure)
                failures.append(failure)

        max_kld = thresholds.get('maxKld')
        kld_value = q['kldMeanAboveFloor'] if measured else q['kldMean']
        kld_metric = 'kld_above_floor' if measured else 'kld'
        if max_kld is not None:
            kld_ci = q['uncertainty']['kldCi']
            check = {'metric': kld_metric, 'value': kld_value, 'threshold': max_kld,
                     'confidence': metrics.check_confidence(kld_value, max_kld, kld_ci)}
            if kld_ci is not None:
                check['ci'] = kld_ci
            gate_check(check, kld_value > max_kld,
                       {'quant': q['quant'], 'metric': kld_metric, 'value': kld_value,
                        'threshold': max_kld})
        max_flip = thresholds.get('maxConfidentFlipRate')
        flip_value = q['confidentFlipRateAboveFloor'] if measured else q['confidentFlipRate']
        flip_metric = 'confident_flip_rate_above_floor' if measured else 'confident_flip_rate'
        if max_flip is not None:
            flip_ci = q['uncertainty']['confidentFlipRateCi']
            check = {'metric': flip_metric, 'value': flip_value, 'threshold': max_flip,
                     'confidence': metrics.check_confidence(flip_value, max_flip, flip_ci)}
            if flip_ci is not None:
                check['ci'] = flip_ci
            gate_check(check, flip_value > max_flip,
                       {'quant': q['quant'], 'metric': flip_metric, 'value': flip_value,
                        'threshold': max_flip})
        max_impl = thresholds.get('maxImplausibleRate')
        if max_impl is not None:
            impl_rate = q.get('implausibleRate')
            impl_failed = impl_rate is None or impl_rate > max_impl
            # a count ratio without per-prompt data: its label is the point comparison
            check = {'metric': 'implausible_rate', 'value': impl_rate, 'threshold': max_impl,
                     'confidence': metrics.CLEAR_FAIL if impl_failed else metrics.CLEAR_PASS}
            gate_check(check, impl_failed,
                       {'quant': q['quant'], 'metric': 'implausible_rate', 'value': impl_rate,
                        'threshold': max_impl})
        if thresholds.get('requireTemplateMatch') and isinstance(q.get('chatTemplate'), dict) \
                and not q['chatTemplate'].get('matches', True):
            tmpl_value = (q['chatTemplate'].get('sha256') or 'missing')[:16]
            tmpl_thr = (q['chatTemplate'].get('referenceSha256') or 'reference')[:16]
            gate_check({'metric': 'chat_template_mismatch', 'value': tmpl_value,
                        'threshold': tmpl_thr, 'confidence': metrics.CLEAR_FAIL}, True,
                       {'quant': q['quant'], 'metric': 'chat_template_mismatch',
                        'value': tmpl_value, 'threshold': tmpl_thr})
        elif thresholds.get('requireTemplateMatch'):
            q['checks'].append({'metric': 'chat_template_mismatch', 'value': 'match',
                                'threshold': 'match', 'confidence': metrics.CLEAR_PASS})
    reg_cfg = thresholds['maxOutcomeRegressions']
    presets_out = []
    for preset in outcomes.get('presets') or []:
        if not isinstance(preset, dict) or 'file' not in preset:
            raise ReportError('outcomes result: preset without file')
        stem = Path(preset['file']).stem
        thr = reg_cfg['presets'].get(stem, reg_cfg['default'])
        rows = []
        for name in quant_names:
            q = (preset.get('quants') or {}).get(name)
            if q is None:
                raise ReportError(f'outcomes result: preset {stem} has no results for quant {name}')
            summary = q.get('summary') or {}
            oc = summary.get('outcomes') or {}
            regressions = int(oc.get('regression', 0))
            improvements = int(oc.get('improvement', 0))
            net = regressions - improvements
            p_value = metrics.mcnemar_exact_p(regressions, improvements)
            value = net if strict else regressions
            confidence = (metrics.outcome_confidence(value, thr, p_value)
                          if thr is not None else None)
            failed_default = thr is not None and regressions > thr
            # strict: outcomes are judged on net regressions (and must be a clear pass)
            failed = (confidence != metrics.CLEAR_PASS) if strict and thr is not None else failed_default
            row = {
                'quant': name,
                'cases': int(summary.get('cases', 0)),
                'unchangedPass': int(oc.get('unchanged_pass', 0)),
                'unchangedFail': int(oc.get('unchanged_fail', 0)),
                'regression': regressions,
                'improvement': improvements,
                'netRegression': net,
                'mcnemarPValue': p_value,
                'identical': int((summary.get('divergence') or {}).get('identical', 0)),
                'medianFirstDivergence': (summary.get('divergence') or {}).get('medianFirstPosition'),
                'regressionThreshold': thr,
                'confidence': confidence,
                'passed': not failed,
            }
            rows.append(row)
            if failed:
                failure = {'quant': name, 'metric': 'outcome_regressions', 'preset': stem,
                           'value': value if strict else regressions, 'threshold': thr}
                if strict:
                    failure['confidence'] = confidence
                    failure['mcnemarPValue'] = p_value
                failures.append(failure)
                per_quant[quant_names.index(name)]['failures'].append(failure)
        presets_out.append({'preset': stem, 'file': preset['file'],
                            'caseCount': preset.get('caseCount'),
                            'sha256': preset.get('sha256'),
                            'promptsSha256': preset.get('promptsSha256'),
                            'perQuant': rows})
    for q in per_quant:
        q['passed'] = not q['failures']
    passing = [q for q in per_quant if q['passed']]
    smallest, smallest_note = None, None
    if passing and all(q['bytes'] is not None for q in per_quant):
        smallest = min(passing, key=lambda q: (q['bytes'], quant_names.index(q['quant'])))
    elif passing:
        unknown = ', '.join(q['quant'] for q in per_quant if q['bytes'] is None)
        smallest_note = ('cannot label a smallest quant: unknown size for ' + unknown)
    else:
        smallest = passing[0] if passing else None
    flagged_flips, flagged_regs = _collect_flagged(fidelity, outcomes, quant_names,
                                                  min_margin=effective_margin if measured else None)
    engine_block = None
    for v in fidelity['variants']:
        engine_block = (v.get('referencePack') or {}).get('engine')
        if engine_block:
            break
    report = {
        'format': REPORT_FORMAT,
        'createdUtc': created or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': fidelity.get('model'),
        'repo': fidelity.get('repo'),
        'revision': fidelity.get('revision'),
        'run': {
            'backend': (engine_block or {}).get('backend'),
            'threads': (engine_block or {}).get('threads'),
            'n_gpu_layers': (engine_block or {}).get('n_gpu_layers'),
            'device': (engine_block or {}).get('device'),
            'gpu': (engine_block or {}).get('gpu'),
            'driver': (engine_block or {}).get('driver'),
            'llamaCommit': fidelity.get('llamaCommit') or (engine_block or {}).get('llamaCommit'),
            'buildFlags': (engine_block or {}).get('buildFlags'),
            'variants': [('chat' if v.get('chat') else 'plain') for v in fidelity['variants']],
        },
        'thresholds': thresholds,
        'fidelity': {
            'positions': per_quant[0]['positions'],
            'k': per_quant[0]['k'],
            'marginThreshold': fidelity.get('marginThreshold', thresholds['marginThreshold']),
            'effectiveMarginThreshold': effective_margin,
            'kldMethod': fidelity.get('kldMethod') or metrics.KLD_METHOD,
            'perQuant': per_quant,
        },
        'outcomes': {'presets': presets_out},
        'noiseFloor': noise_block,
        'flagged': {'confidentFlips': flagged_flips, 'regressions': flagged_regs},
        'verdict': {
            'passed': bool(passing),
            'gate': 'strict' if strict else 'default',
            'smallestQuant': smallest['quant'] if smallest else None,
            'smallestQuantBytes': smallest['bytes'] if smallest else None,
            'smallestQuantNote': smallest_note,
            'passingQuants': [q['quant'] for q in passing],
            'failures': failures,
        },
    }
    if receipt_ref is not None:
        report['receipt'] = receipt_ref
    return report


# ------------------------------------------------------------------ HTML + SVG

_CSS = """
body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;margin:0;padding:24px;
background:#f8fafc;color:#0f172a;line-height:1.45}
main{max-width:1040px;margin:0 auto}
h1{font-size:1.5rem;margin:0 0 4px}h2{font-size:1.1rem;margin:28px 0 8px}
.meta{color:#475569;font-size:.85rem}
.verdict{padding:14px 16px;border-radius:8px;margin:16px 0;font-weight:600}
.pass{background:#dcfce7;border:1px solid #16a34a;color:#14532d}
.fail{background:#fee2e2;border:1px solid #dc2626;color:#7f1d1d}
table{border-collapse:collapse;width:100%;font-size:.85rem;background:#fff}
th,td{border:1px solid #cbd5e1;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#f1f5f9}td.num{text-align:right;font-variant-numeric:tabular-nums}
.bad{color:#b91c1c;font-weight:600}.good{color:#15803d}
code,pre{font-family:ui-monospace,Consolas,monospace;font-size:.8rem}
pre{background:#f1f5f9;padding:8px;border-radius:6px;overflow-x:auto;white-space:pre-wrap}
.muted{color:#64748b}.text{white-space:pre-wrap;max-width:340px;word-break:break-word}
svg{background:#fff;border:1px solid #cbd5e1;border-radius:8px}
svg text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-size:10px;fill:#334155}
"""


def _esc(value):
    return html.escape('' if value is None else str(value), quote=True)


def _svg_panel(title, labels, values, *, fmt, threshold=None, log=False, x=0, y=0, width=440,
               height=250, color='#2563eb'):
    left, right, top, bottom = 44, 10, 30, 34
    plot_l, plot_r = left, width - right
    plot_t, plot_b = top, height - bottom
    vals = [max(0.0, float(v)) if v is not None else 0.0 for v in values]
    parts = [f'<g transform="translate({x},{y})">',
             f'<text x="{plot_l}" y="16" style="font-size:12px;font-weight:600">{_esc(title)}</text>']

    def y_of(v):
        if log:
            lo, hi = _log_range(vals, threshold)
            return plot_b - (math.log10(max(v, 10 ** lo)) - lo) / (hi - lo) * (plot_b - plot_t)
        hi = max(max(vals or [0.0]), float(threshold or 0.0), 1e-12) * 1.15
        return plot_b - (v / hi) * (plot_b - plot_t)

    def label_at(fraction):
        if log:
            lo, hi = _log_range(vals, threshold)
            v = 10 ** (lo + fraction * (hi - lo))
            return f'{v:.0e}'
        hi = max(max(vals or [0.0]), float(threshold or 0.0), 1e-12) * 1.15
        return f'{hi * fraction:.3g}'

    for i in range(4):
        frac = i / 3.0
        yy = plot_b - frac * (plot_b - plot_t)
        parts.append(f'<line x1="{plot_l}" y1="{yy:.1f}" x2="{plot_r}" y2="{yy:.1f}" '
                     f'stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{plot_l - 4}" y="{yy + 3:.1f}" text-anchor="end">'
                     f'{_esc(label_at(frac))}</text>')
    parts.append(f'<line x1="{plot_l}" y1="{plot_t}" x2="{plot_l}" y2="{plot_b}" '
                 f'stroke="#94a3b8"/><line x1="{plot_l}" y1="{plot_b}" x2="{plot_r}" '
                 f'y2="{plot_b}" stroke="#94a3b8"/>')
    n = max(1, len(vals))
    slot = (plot_r - plot_l) / n
    bar_w = min(46.0, slot * 0.7)
    for i, v in enumerate(vals):
        cx = plot_l + slot * (i + 0.5)
        yy = y_of(v)
        h = max(1.0, plot_b - yy)
        parts.append(f'<rect x="{cx - bar_w / 2:.1f}" y="{yy:.1f}" width="{bar_w:.1f}" '
                     f'height="{h:.1f}" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{cx:.1f}" y="{yy - 4:.1f}" text-anchor="middle">'
                     f'{_esc(fmt(v))}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{plot_b + 14:.1f}" text-anchor="middle">'
                     f'{_esc(labels[i])}</text>')
    if threshold is not None:
        ty = y_of(float(threshold))
        if plot_t - 1 <= ty <= plot_b + 1:
            parts.append(f'<line x1="{plot_l}" y1="{ty:.1f}" x2="{plot_r}" y2="{ty:.1f}" '
                         f'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5 3"/>')
            parts.append(f'<text x="{plot_r}" y="{ty - 4:.1f}" text-anchor="end" '
                         f'style="fill:#b91c1c">max {_esc(fmt(float(threshold)))}</text>')
    parts.append('</g>')
    return ''.join(parts)


def _log_range(vals, threshold):
    positive = [v for v in vals if v > 0] + ([float(threshold)] if threshold and threshold > 0 else [])
    lo = math.floor(math.log10(min(positive))) if positive else -4
    hi = math.ceil(math.log10(max(positive))) if positive else 0
    if hi <= lo:
        hi = lo + 1
    return lo, hi


def fidelity_svg(per_quant, thresholds):
    """Inline SVG: KLD (log scale) and confident-flip rate per quant, with thresholds."""
    ordered = sorted(per_quant, key=lambda q: (q['bytes'] is None, q['bytes'] or 0))
    labels = [q['quant'] for q in ordered]
    klds = [q['kldMean'] for q in ordered]
    flips = [q['confidentFlipRate'] for q in ordered]
    width, height = 900, 250
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
             f'role="img" aria-label="fidelity per quant" xmlns="http://www.w3.org/2000/svg">']
    parts.append(_svg_panel('KLD vs reference (mean, log scale)', labels, klds,
                            fmt=lambda v: f'{v:.4f}', threshold=thresholds.get('maxKld'),
                            log=True, x=0, y=0, width=450, height=height))
    parts.append(_svg_panel('Confident flip rate (flips / positions)', labels, flips,
                            fmt=lambda v: f'{v * 100:.2f}%',
                            threshold=thresholds.get('maxConfidentFlipRate'),
                            log=False, x=450, y=0, width=450, height=height))
    parts.append('</svg>')
    return ''.join(parts)


def _threshold_rows(thresholds):
    rows = []
    rows.append(('max KLD (mean per quant)', _fmt_float(thresholds.get('maxKld'))))
    rows.append(('max confident flip rate', _fmt_float(thresholds.get('maxConfidentFlipRate'))))
    reg = thresholds['maxOutcomeRegressions']
    rows.append(('max outcome regressions (default)',
                 'none' if reg['default'] is None else str(reg['default'])))
    for name, val in sorted(reg['presets'].items()):
        rows.append((f'max outcome regressions · {name}', str(val)))
    rows.append(('max implausible token rate', _fmt_float(thresholds.get('maxImplausibleRate'))))
    rows.append(('judge unusual ratio', _fmt_float(thresholds.get('judgeUnusualRatio'), 4)))
    rows.append(('judge implausible ratio', _fmt_float(thresholds.get('judgeImplausibleRatio'), 4)))
    rows.append(('margin threshold (nats)', _fmt_float(thresholds.get('marginThreshold'), 4)))
    rows.append(('gate', thresholds.get('gate', 'default')))
    return ''.join(f'<tr><th>{_esc(k)}</th><td class="num">{_esc(v)}</td></tr>' for k, v in rows)


def _runtime_text(info):
    flags = info.get('buildFlags') or {}
    if flags.get('runtime'):
        return f"{_esc(flags['runtime'])} <code>{_esc(flags.get('version'))}</code>"
    return f"llama.cpp <code>{_esc(info.get('llamaCommit'))}</code>"


def _fmt_ci(ci, digits=6):
    """'[low, high]' of a confidence interval, or 'n/a'."""
    if not isinstance(ci, dict):
        return 'n/a'
    return f"[{_fmt_float(ci.get('low'), digits)}, {_fmt_float(ci.get('high'), digits)}]"


def quant_confidence(q, presets):
    """Worst label across the quant's gated fidelity and outcome checks."""
    labels = [c.get('confidence') for c in q.get('checks') or [] if isinstance(c, dict)]
    labels.extend(row.get('confidence') for p in presets for row in p.get('perQuant') or []
                  if row.get('quant') == q.get('quant'))
    return metrics.worst_confidence(labels)


def _confidence_cell(q, presets):
    label = quant_confidence(q, presets)
    cls = {metrics.CLEAR_PASS: 'good', metrics.CLEAR_FAIL: 'bad'}.get(label, 'muted')
    return f"<td class='{cls}'>{_esc(label or 'n/a')}</td>"


def failure_text(f):
    """Plain-text failure reason shared by the CLI and the escaped HTML list."""
    preset = f" [{f['preset']}]" if f.get('preset') else ''
    metric = f['metric']
    if metric == 'outcome_regressions' and 'mcnemarPValue' in f:
        metric = 'net outcome_regressions'
    value, limit = f['value'], f['threshold']
    name = f"{f['quant']}: {metric}{preset}"
    if value is None:
        return f'{name}: unavailable (limit {limit})'
    if f.get('confidence') == metrics.BORDERLINE:
        if f.get('mcnemarPValue') is not None:
            reason = f"McNemar p = {f['mcnemarPValue']:.6g} must exceed {metrics.MCNEMAR_ALPHA}"
        elif f.get('ci') is not None:
            reason = f"95% CI {_fmt_ci(f['ci'])} must be strictly below {limit}"
        else:
            reason = f'95% CI unavailable (limit {limit})'
        return f'{name} = {value} (borderline: {reason})'
    op = '!=' if metric == 'chat_template_mismatch' else '>'
    return f'{name} = {value} {op} {limit}'


def render_html(report, receipt=None):
    """Report dict (+ receipt) -> one self-contained HTML document."""
    v = report['verdict']
    verdict_cls = 'pass' if v['passed'] else 'fail'
    verdict_text = ('PASS' if v['passed'] else 'FAIL')
    if v.get('gate') == 'strict':
        verdict_text += ' (strict gate)'
    if v['passed'] and v['smallestQuant']:
        detail = (f"smallest quant meeting all thresholds: <b>{_esc(v['smallestQuant'])}</b> "
                  f"({_esc(_fmt_bytes(v['smallestQuantBytes']))})")
    elif v['passed']:
        detail = _esc(v.get('smallestQuantNote') or 'smallest quant unknown')
    else:
        detail = 'no quant meets all thresholds'
    failures = ''
    if v['failures']:
        items = ''.join(f'<li>{_esc(failure_text(f))}</li>' for f in v['failures'])
        failures = f'<ul>{items}</ul>'

    presets = report['outcomes']['presets']
    noise = report.get('noiseFloor', {})
    measured = noise.get('status') == 'measured'
    fid_head = ('<tr><th>quant</th><th>size</th><th>mean KLD</th>'
                + ('<th>KLD above floor</th>' if measured else '')
                + '<th>KLD 95% CI</th><th>top-1</th><th>confident flips</th>'
                + ('<th>above floor</th>' if measured else '')
                + '<th>near-tie flips</th><th>confident flip rate</th>'
                + ('<th>above floor</th>' if measured else '')
                + '<th>flip rate 95% CI</th>'
                + '<th>implausible tokens</th><th>thresholds</th><th>confidence</th></tr>')
    fid_rows = ''.join(
        f"<tr><td>{_esc(q['quant'])}</td><td class='num'>{_esc(_fmt_bytes(q['bytes']))}</td>"
        f"<td class='num'>{_esc(_fmt_float(q['kldMean']))}</td>"
        + (f"<td class='num'>{_esc(_fmt_float(q.get('kldMeanAboveFloor')))}</td>" if measured else '')
        + f"<td class='num'>{_esc(_fmt_ci((q.get('uncertainty') or {}).get('kldCi')))}</td>"
        + f"<td class='num'>{_esc(q['top1Agreement']['agree'])}/{_esc(q['top1Agreement']['total'])}</td>"
        f"<td class='num'>{_esc(q['confidentFlips'])}</td>"
        + (f"<td class='num'>{_esc(q.get('flipsAboveFloor'))}</td>" if measured else '')
        + f"<td class='num'>{_esc(q['nearTieFlips'])}</td>"
        f"<td class='num'>{_esc(_fmt_float(q['confidentFlipRate'], 5))}</td>"
        + (f"<td class='num'>{_esc(_fmt_float(q.get('confidentFlipRateAboveFloor'), 5))}</td>"
           if measured else '')
        + f"<td class='num'>{_esc(_fmt_ci((q.get('uncertainty') or {}).get('confidentFlipRateCi'), 5))}</td>"
        + f"<td class='num'>{_esc(_implausible_cell(q.get('judgement')))}</td>"
        + f"<td class='{'good' if q['passed'] else 'bad'}'>{'pass' if q['passed'] else 'fail'}</td>"
        + _confidence_cell(q, presets) + '</tr>'
        for q in report['fidelity']['perQuant'])

    out_head = ''.join(f'<th>{_esc(p["preset"])} ({_esc(p["caseCount"])})</th>' for p in presets)
    out_rows = ''
    for i, q in enumerate(report['fidelity']['perQuant']):
        cells = ''
        for p in presets:
            row = next((r for r in p['perQuant'] if r['quant'] == q['quant']), None)
            if row is None:
                cells += '<td>n/a</td>'
                continue
            cls = 'good' if row['passed'] else 'bad'
            cells += (f"<td class='{cls}'>{_esc(row['unchangedPass'])} pass · "
                      f"{_esc(row['regression'])} regression · {_esc(row['improvement'])} improvement / {_esc(row['cases'])}"
                      f"{' · net ' + _esc(row['netRegression']) if 'netRegression' in row else ''}"
                      f"{' · McNemar p ' + _esc(_fmt_float(row['mcnemarPValue'], 4)) if row.get('mcnemarPValue') is not None else ''}"
                      f"{' · max ' + _esc(row['regressionThreshold']) if row['regressionThreshold'] is not None else ''}"
                      f"{' · ' + _esc(row['confidence']) if row.get('confidence') else ''}"
                      f"</td>")
        out_rows += f"<tr><td>{_esc(q['quant'])}</td>{cells}</tr>"

    flip_rows = ''.join(
        f"<tr><td>{_esc(e['quant'])}</td><td>{_esc(e['promptLabel'])}</td><td class='num'>{_esc(e['pos'])}</td>"
        f"<td class='num'>{_esc(_fmt_float(e['refMargin'], 3))}</td>"
        f"<td class='text'>{_esc(e['refText'])}</td><td class='text'>{_esc(e['quantText'])}</td>"
        f"<td class='text'>{_esc((e['context'] or '')[-80:])}</td></tr>"
        for e in report['flagged']['confidentFlips']) or \
        "<tr><td colspan='7' class='muted'>none</td></tr>"
    reg_rows = ''.join(
        f"<tr><td>{_esc(e['quant'])}</td><td>{_esc(e['preset'])}</td><td>{_esc(e['id'])}</td>"
        f"<td class='num'>{_esc(_fmt_float(e['refMargin'], 3))}</td>"
        f"<td class='text'>{_esc(e['refText'])}</td><td class='text'>{_esc(e['quantText'])}</td>"
        f"<td class='text'>{_esc(e['quantReason'])}</td></tr>"
        for e in report['flagged']['regressions']) or \
        "<tr><td colspan='7' class='muted'>none</td></tr>"

    receipt_html = ''
    if receipt:
        models = ''.join(
            f"<tr><td>{_esc(m['name'])}</td><td>{_esc(m['role'])}</td><td>{_esc(m['path'])}</td>"
            f"<td><code>{_esc(m['sha256'][:16])}…</code></td><td class='num'>{_esc(m['bytes'])}</td></tr>"
            for m in receipt.get('models', []))
        work = ''.join(
            f"<tr><td>{_esc(w['name'])}</td><td>{_esc(w['kind'])}</td><td>{_esc(w['path'])}</td>"
            f"<td><code>{_esc((w.get('contentSha256') or w.get('fileSha256') or '')[:16])}…</code></td></tr>"
            for w in receipt.get('workloads', []))
        bins = ''.join(
            f"<tr><td>{_esc(b['path'])}</td><td><code>{_esc(b['sha256'][:16])}…</code></td></tr>"
            for b in receipt.get('binaries', []))
        env = receipt.get('environment', {})
        cmds = ''.join(f'<pre>{_esc(c.get("command") or " ".join(c.get("argv", [])))}</pre>'
                       for c in receipt.get('commands', []))
        receipt_html = f"""
<h2>Receipt</h2>
<p class="meta">file <code>{_esc(report.get('receipt', {}).get('file'))}</code> · sha256
<code>{_esc(report.get('receipt', {}).get('sha256'))}</code></p>
<table><tr><th>model</th><th>role</th><th>path</th><th>sha256</th><th>bytes</th></tr>{models}</table>
<table><tr><th>workload</th><th>kind</th><th>path</th><th>hash</th></tr>{work}</table>
<table><tr><th>binary</th><th>sha256</th></tr>{bins}</table>
<p class="meta">CUDA {_esc(env.get('cudaVersion'))} · Python {_esc(env.get('python'))} ·
{_esc(env.get('os'))} · {_runtime_text(receipt.get('engine', {}))}</p>
{cmds}"""

    run = report.get('run', {})
    if measured:
        floor_cfgs = ''.join(
            f"<tr><td>{_esc(c['label'])}</td><td>{_esc(c.get('mode'))}</td>"
            f"<td>{_esc(c.get('backend'))}</td><td class='num'>{_esc(c.get('threads'))}</td>"
            f"<td class='num'>{_esc(_fmt_float(c.get('kldMean')))}</td>"
            f"<td class='num'>{_esc(_fmt_float(c.get('kldMax')))}</td>"
            f"<td class='num'>{_esc(c.get('flipsTotal'))}</td>"
            f"<td class='num'>{_esc(c.get('confidentFlips'))}</td>"
            f"<td class='num'>{_esc(_fmt_float(c.get('maxFlipMargin'), 4))}</td></tr>"
            for c in noise.get('configs', []))
        noise_html = (
            f"<p><b>measured</b> — floor: mean KLD ≤ {_esc(_fmt_float(noise.get('kldMeanMax')))}, "
            f"max single-position KLD {_esc(_fmt_float(noise.get('kldMaxMax')))}, "
            f"flip margin ≤ {_esc(_fmt_float(noise.get('flipMaxMargin'), 4))} nats, "
            f"confident flip rate ≤ {_esc(_fmt_float(noise.get('confidentFlipRateMax'), 5))}; "
            f"backends {_esc(', '.join(noise.get('backends') or []))}, "
            f"threads {_esc(', '.join(str(t) for t in (noise.get('threads') or [])))}; "
            f"effective margin threshold {_esc(_fmt_float(report['fidelity'].get('effectiveMarginThreshold'), 4))} nats"
            + (f" · source <code>{_esc(noise.get('source'))}</code> sha256 "
               f"<code>{_esc((noise.get('sha256') or '')[:16])}…</code>" if noise.get('source') else '')
            + f"</p><table><tr><th>configuration</th><th>mode</th><th>backend</th><th>threads</th>"
              f"<th>mean KLD</th><th>max KLD</th><th>flips</th><th>confident</th><th>max flip margin</th></tr>"
              f"{floor_cfgs}</table>")
    else:
        noise_html = f"<p><b>{_esc(noise.get('status'))}</b> — {_esc(noise.get('note'))}</p>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Quant check report · {_esc(report.get('model') or 'model')}</title>
<style>{_CSS}</style></head>
<body><main>
<h1>Quant check report</h1>
<p class="meta">{_esc(report.get('model'))} · repo {_esc(report.get('repo'))} ·
revision <code>{_esc(report.get('revision'))}</code> · {_esc(report.get('createdUtc'))}</p>
<p class="meta">backend {_esc(run.get('backend'))} · threads {_esc(run.get('threads'))} ·
n_gpu_layers {_esc(run.get('n_gpu_layers'))} · GPU {_esc(run.get('gpu'))} ·
driver {_esc(run.get('driver'))} · {_runtime_text(run)}</p>
<div class="verdict {verdict_cls}">{verdict_text} — {detail}{failures}</div>
<h2>Thresholds</h2>
<table><tr><th>threshold</th><th>value</th></tr>{_threshold_rows(report['thresholds'])}</table>
<p class="meta">source: {_esc(report['thresholds'].get('source') or 'flags only')}</p>
<h2>Fidelity per quant</h2>
{report.get('_svg', '')}
<table>{fid_head}{fid_rows}</table>
<p class="meta">KLD method: {_esc(report['fidelity']['kldMethod'])} · positions per quant
{_esc(report['fidelity']['positions'])} · k={_esc(report['fidelity']['k'])} · margin threshold
{_esc(_fmt_float(report['fidelity']['marginThreshold'], 4))} nats</p>
<h2>Outcomes per preset</h2>
<table><tr><th>quant</th>{out_head}</tr>{out_rows}</table>
<h2>Flagged examples</h2>
<h3>Top confident flips (teacher-forced)</h3>
<table><tr><th>quant</th><th>prompt</th><th>pos</th><th>ref margin</th><th>reference token</th>
<th>quant token</th><th>reference continuation</th></tr>{flip_rows}</table>
<h3>Outcome regressions (free generation)</h3>
<table><tr><th>quant</th><th>preset</th><th>case</th><th>ref margin</th><th>reference</th>
<th>quant</th><th>reason</th></tr>{reg_rows}</table>
<h2>Noise floor</h2>
{noise_html}
{receipt_html}
</main></body></html>
"""


def report_with_html(report, receipt=None):
    """Attach the inline SVG to the report copy used for HTML and return (html, report)."""
    view = dict(report)
    view['_svg'] = fidelity_svg(report['fidelity']['perQuant'], report['thresholds'])
    return render_html(view, receipt)

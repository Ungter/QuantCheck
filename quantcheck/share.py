"""Shareable, self-contained results page of a quant check run (results.html).

build_page(run_dir, out_path=None) reads the run's result files (fidelity.json,
outcomes.json, outputs.json, report.json, receipt.json, devices.json and the
per-backend directories of a multi-backend run) and writes ONE HTML file with
inline CSS, a small vanilla script and inline SVG: no network, no external
assets, works offline from file:// or GitHub Pages, light and dark via
prefers-color-scheme.

Data is embedded as JSON in <script type="application/json"> with '<', '>' and
'&' escaped as \\uXXXX, and the script renders every string with textContent,
never innerHTML. Answers are capped (MAX_ANSWER_TOKENS tokens per answer,
MAX_TEXT_CHARS characters per text) so pages stay small; the page says when it
truncated.
"""
import hashlib
import html
import json
import math
import os
from pathlib import Path

from . import config as qconfig
from . import outputs
from . import report

SHARE_FILE = 'results.html'
MAX_ANSWER_TOKENS = 200
MAX_TEXT_CHARS = 4000
MAX_PROMPTS = 100
MAX_CASES = 200
MAX_REGRESSIONS = 60
MAX_ALTERNATIVES = 3
MAX_TOKEN_TEXT = 64
TOKEN_CLASSES = ('ok', 'unusual', 'implausible')


class ShareError(RuntimeError):
    """The run directory cannot produce a shareable results page."""


# ------------------------------------------------------------------ helpers

def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _int(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return int(v)


def _str(v):
    return v if isinstance(v, str) else ('' if v is None else str(v))


def _clip(text, limit=MAX_TEXT_CHARS):
    """(clipped text, truncated?) for a string value."""
    if not isinstance(text, str):
        text = '' if text is None else str(text)
    if len(text) > limit:
        return text[:limit], True
    return text, False


def _jsonable(obj):
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return str(obj)


def _path_forms(base):
    """Every spelling of a folder that can end up in result files: as given, absolute,
    resolved (macOS /var -> /private/var) and Windows short/long names (RUNNER~1)."""
    forms = {str(base), str(base.absolute())}
    try:
        forms.add(str(base.resolve()))
    except OSError:
        pass
    if os.name == 'nt':
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(32768)
            for text in list(forms):
                for convert in (ctypes.windll.kernel32.GetShortPathNameW, ctypes.windll.kernel32.GetLongPathNameW):
                    if convert(text, buf, len(buf)):
                        forms.add(buf.value)
        except (AttributeError, OSError):
            pass
    return {f for f in forms if len(f) > 3}


def _strip_local_paths(data, run_dir):
    """Keep paths readable but drop the sharer's folders: run dir -> <run>, current
    directory -> ., home -> ~ (both slash styles, before embedding)."""
    prefixes = []
    for base, label in ((Path(run_dir), '<run>'), (Path.cwd(), '.'), (Path.home(), '~')):
        for text in _path_forms(base):
            for form in {text, text.replace('\\', '/')}:
                prefixes.append((form, label))
    prefixes.sort(key=lambda item: -len(item[0]))

    def clean(value):
        if isinstance(value, str):
            for prefix, label in prefixes:
                for variant in (prefix, prefix[0].lower() + prefix[1:]):
                    value = value.replace(variant, label)
            return value
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    return clean(data)


def _json_for_script(data):
    text = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    return (text.replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
            .replace('\u2028', '\\u2028').replace('\u2029', '\\u2029'))


def _public_model_name(text):
    """Shared pages must not reveal local folders: keep the repo or file name only."""
    path = Path(text.replace('\\', '/'))
    if path.parent.name == 'snapshots' and path.parent.parent.name.startswith('models--'):
        return path.parent.parent.name[len('models--'):].replace('--', '/')
    parts = path.parts
    for i, part in enumerate(parts):
        if part.startswith('models--'):
            return part[len('models--'):].replace('--', '/') + (f' · {path.name}' if path.suffix else '')
    local = path.is_absolute() or len(parts) > 2 or path.suffix.lower() in ('.gguf', '.safetensors')
    return path.name if local else text  # owner/name repo ids stay as they are


def _engine_of(fidelity):
    variants = fidelity.get('variants') if isinstance(fidelity, dict) else None
    v0 = variants[0] if isinstance(variants, list) and variants and isinstance(variants[0], dict) else {}
    ref = v0.get('referencePack') if isinstance(v0.get('referencePack'), dict) else {}
    eng = ref.get('engine') if isinstance(ref.get('engine'), dict) else {}
    return eng


def _thresholds_from_events(bdir):
    path = Path(bdir) / 'events.jsonl'
    try:
        with path.open('r', encoding='utf-8') as fh:
            line = fh.readline().strip()
        if not line:
            return None
        ev = json.loads(line)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(ev, dict) or ev.get('type') != 'run_start':
        return None
    thr = ev.get('thresholds')
    if not isinstance(thr, dict):
        return None
    try:
        return thr if qconfig.has_thresholds(thr) else None
    except (TypeError, ValueError, KeyError, qconfig.ConfigError):
        return None


def _report_for(bdir, fidelity, outcomes_doc):
    """report.json when present, else built from the recorded thresholds."""
    rep = _read_json(Path(bdir) / 'report.json')
    if isinstance(rep, dict) and rep.get('format') == report.REPORT_FORMAT \
            and isinstance(rep.get('verdict'), dict):
        return rep
    if fidelity is None or outcomes_doc is None:
        return None
    thresholds = _thresholds_from_events(bdir)
    if not thresholds:
        return None
    try:
        return report.build_report(fidelity, outcomes_doc, thresholds)
    except (report.ReportError, qconfig.ConfigError, ValueError, KeyError, TypeError):
        return None


def _per_quant(fidelity, report_doc):
    if report_doc:
        fid = report_doc.get('fidelity')
        rows = fid.get('perQuant') if isinstance(fid, dict) else None
        if isinstance(rows, list) and rows and all(isinstance(r, dict) and 'quant' in r for r in rows):
            return [dict(r) for r in rows]
    try:
        return report.summarize_fidelity(fidelity)
    except report.ReportError as exc:
        raise ShareError(str(exc)) from None


def _summary(j):
    if not isinstance(j, dict):
        return None
    s = j.get('summary') if isinstance(j.get('summary'), dict) else j
    if not isinstance(s, dict):
        return None
    tokens = _int(s.get('tokens'))
    if not tokens:
        return None
    out = {
        'tokens': tokens,
        'ok': _int(s.get('ok')) or 0,
        'unusual': _int(s.get('unusual')) or 0,
        'implausible': _int(s.get('implausible')) or 0,
        'implausibleRate': _num(s.get('implausibleRate')),
        'acceptance': _num(s.get('acceptance')),
        'refNll': _num(s.get('refNll')),
    }
    return out


def _performance(raw):
    if not isinstance(raw, dict):
        return None
    out = {}
    for key in ('tokensPerSecond', 'decodeTokens', 'decodeSeconds', 'peakMemoryBytes', 'sizeBytes'):
        v = _num(raw.get(key))
        if v is not None and v >= 0:
            out[key] = v
    kind = raw.get('memoryKind')
    out['memoryKind'] = kind if kind in ('vram', 'rss') else None
    if not any(k in out for k in ('tokensPerSecond', 'peakMemoryBytes', 'sizeBytes')):
        return None
    return out


def _failure(f):
    return {'quant': _str(f.get('quant')), 'metric': _str(f.get('metric')),
            'preset': f.get('preset') if isinstance(f.get('preset'), str) else None,
            'backend': f.get('backend') if isinstance(f.get('backend'), str) else None,
            'value': _jsonable(f.get('value')), 'threshold': _jsonable(f.get('threshold'))}


def _presets(outcomes_doc):
    presets = []
    if isinstance(outcomes_doc, dict):
        for p in outcomes_doc.get('presets') or []:
            if isinstance(p, dict) and p.get('file'):
                stem = Path(str(p['file'])).stem
                if stem not in presets:
                    presets.append(stem)
    return presets


def _regressions_by_preset(outcomes_doc, names):
    out = {}
    if not isinstance(outcomes_doc, dict):
        return out
    for p in outcomes_doc.get('presets') or []:
        if not isinstance(p, dict) or not p.get('file'):
            continue
        stem = Path(str(p['file'])).stem
        row = out.setdefault(stem, {})
        quants = p.get('quants') if isinstance(p.get('quants'), dict) else {}
        for name in names:
            q = quants.get(name)
            summary = q.get('summary') if isinstance(q, dict) and isinstance(q.get('summary'), dict) else {}
            oc = summary.get('outcomes') if isinstance(summary.get('outcomes'), dict) else {}
            row[name] = _int(oc.get('regression'))
    return out


def _ref_block(ref):
    if not isinstance(ref, dict):
        ref = {}
    text, truncated = _clip(ref.get('text'))
    toks = ref.get('tokens')
    return {'text': text, 'truncated': truncated, 'tokens': len(toks) if isinstance(toks, list) else None}


def _compact_judgement(j):
    if not isinstance(j, dict):
        return None
    summary = _summary(j.get('summary'))
    if summary is None:
        return None
    toks = j.get('tokens') if isinstance(j.get('tokens'), list) else []
    out = []
    for t in toks[:MAX_ANSWER_TOKENS]:
        if not isinstance(t, dict):
            continue
        cls = t.get('class')
        if cls not in TOKEN_CLASSES:
            cls = 'ok'
        text = t.get('text')
        text = text[:MAX_TOKEN_TEXT] if isinstance(text, str) else ''
        alt = []
        for a in (t.get('alternatives') or [])[:MAX_ALTERNATIVES]:
            if isinstance(a, dict):
                at = a.get('text')
                alt.append([at[:MAX_TOKEN_TEXT] if isinstance(at, str) else '', _num(a.get('logprob'))])
        out.append({'t': text, 'c': cls, 'r': _num(t.get('ratio')), 'k': _int(t.get('refRank')),
                    'a': alt})
    return {'summary': summary, 'tokens': out, 'total': len(toks),
            'truncated': len(toks) > MAX_ANSWER_TOKENS}


def _answer_entry(doc, entry, kind):
    if kind == 'prompt':
        idx = entry.get('index')
        ident = idx if isinstance(idx, int) else None
        prompt_text, prompt_truncated = _clip(entry.get('prompt'))
        out = {'kind': 'prompt', 'index': ident, 'id': _str(entry.get('id')),
               'prompt': prompt_text, 'promptTruncated': prompt_truncated,
               'reference': _ref_block(entry.get('reference'))}
    else:
        preset, cid = _str(entry.get('preset')), _str(entry.get('id'))
        ident = (preset, cid)
        out = {'kind': 'case', 'preset': preset, 'id': cid,
               'reference': _ref_block(entry.get('reference'))}
    quants_src = entry.get('quants') if isinstance(entry.get('quants'), dict) else {}
    quants_out = {}
    for name, q in quants_src.items():
        if not isinstance(q, dict):
            continue
        text, truncated = _clip(q.get('text'))
        toks = q.get('tokens')
        div = q.get('firstDivergence')
        quants_out[str(name)] = {
            'text': text,
            'textTruncated': truncated,
            'tokens': len(toks) if isinstance(toks, list) else None,
            'firstDivergence': int(div) if isinstance(div, (int, float)) and not isinstance(div, bool) else None,
            'judgement': _compact_judgement(outputs.judgement(doc, kind, ident, name)),
        }
    out['quants'] = quants_out
    return out


def _answers(doc):
    entry = {'hasOutputs': doc is not None, 'prompts': [], 'cases': []}
    if doc is None:
        return entry
    for p in (doc.get('prompts') or [])[:MAX_PROMPTS]:
        if isinstance(p, dict):
            entry['prompts'].append(_answer_entry(doc, p, 'prompt'))
    for c in (doc.get('cases') or [])[:MAX_CASES]:
        if isinstance(c, dict):
            entry['cases'].append(_answer_entry(doc, c, 'case'))
    return entry


def _outcome_regressions(report_doc, outcomes_doc, backend):
    out = []
    if report_doc:
        flagged = report_doc.get('flagged') if isinstance(report_doc.get('flagged'), dict) else {}
        for r in (flagged.get('regressions') or [])[:MAX_REGRESSIONS]:
            if isinstance(r, dict):
                out.append({
                    'backend': backend, 'quant': _str(r.get('quant')),
                    'preset': _str(r.get('preset')), 'id': _str(r.get('id')),
                    'refMargin': _num(r.get('refMargin')),
                    'firstDivergence': _int(r.get('firstDivergence')),
                    'refText': _clip(r.get('refText'))[0], 'quantText': _clip(r.get('quantText'))[0],
                    'refReason': _str(r.get('refReason')), 'quantReason': _str(r.get('quantReason')),
                })
    if not out and isinstance(outcomes_doc, dict):
        for p in outcomes_doc.get('presets') or []:
            if not isinstance(p, dict):
                continue
            stem = Path(str(p.get('file') or '')).stem
            quants = p.get('quants') if isinstance(p.get('quants'), dict) else {}
            for name, q in quants.items():
                if not isinstance(q, dict):
                    continue
                for item in q.get('regressions') or []:
                    if not isinstance(item, dict):
                        continue
                    out.append({
                        'backend': backend, 'quant': str(name), 'preset': stem,
                        'id': _str(item.get('id')), 'refMargin': _num(item.get('refMargin')),
                        'firstDivergence': _int(item.get('firstDivergence')),
                        'refText': _clip(item.get('refText'))[0],
                        'quantText': _clip(item.get('quantText'))[0],
                        'refReason': _str(item.get('refReason')),
                        'quantReason': _str(item.get('quantReason')),
                    })
                    if len(out) >= MAX_REGRESSIONS:
                        return out
    return out[:MAX_REGRESSIONS]


def _receipt(path):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    try:
        doc = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(doc, dict) or doc.get('format') != 'quantcheck-receipt/1':
        return None
    verify = None
    commands = []
    for c in doc.get('commands') or []:
        if not isinstance(c, dict):
            continue
        if c.get('label') == 'verify-receipt' and isinstance(c.get('command'), str):
            verify = c['command']
        if isinstance(c.get('command'), str):
            commands.append({'label': _str(c.get('label')), 'command': c['command']})
    models = [{'role': _str(m.get('role')), 'name': _str(m.get('name')), 'path': _str(m.get('path')),
               'sha256': _str(m.get('sha256')), 'bytes': _int(m.get('bytes'))}
              for m in doc.get('models') or [] if isinstance(m, dict)]
    binaries = [{'path': _str(b.get('path')), 'sha256': _str(b.get('sha256')),
                 'bytes': _int(b.get('bytes'))}
                for b in doc.get('binaries') or [] if isinstance(b, dict)]
    workloads = [{'kind': _str(w.get('kind')), 'name': _str(w.get('name')), 'path': _str(w.get('path')),
                  'fileSha256': _str(w.get('fileSha256')), 'contentSha256': _str(w.get('contentSha256'))}
                 for w in doc.get('workloads') or [] if isinstance(w, dict)]
    rp = doc.get('refpack') if isinstance(doc.get('refpack'), dict) else None
    refpack = None
    if rp:
        refpack = {'manifestSha256': _str(rp.get('manifestSha256')),
                   'dataSha256': _str(rp.get('dataSha256')),
                   'dataFile': _str(rp.get('dataFile')) or 'data.npz'}
    nf = doc.get('noiseFloor') if isinstance(doc.get('noiseFloor'), dict) else {}
    return {
        'file': path.name,
        'sha256': hashlib.sha256(raw).hexdigest(),
        'createdUtc': doc.get('createdUtc') if isinstance(doc.get('createdUtc'), str) else None,
        'model': _jsonable(doc.get('model')),
        'models': models, 'binaries': binaries, 'workloads': workloads, 'refpack': refpack,
        'environment': _jsonable(doc.get('environment')) if isinstance(doc.get('environment'), dict) else None,
        'noiseFloor': {'status': _str(nf.get('status')) or 'not measured'},
        'commands': commands,
        'verifyCommand': verify or f'python -m quantcheck verify-receipt --receipt {path.as_posix()}',
    }


# ---------------------------------------------------------------------- SVG

def _scatter_svg(points, *, title, x_label, y_label, y_log=False, y_fmt=None,
                 threshold=None, x_fmt=None):
    pts = [p for p in points if p.get('x') is not None and p.get('y') is not None]
    if not pts:
        return ''
    width, height = 460, 290
    left, right, top, bottom = 58, 16, 34, 44
    pl, pr, pt, pb = left, width - right, top, height - bottom
    xs = [float(p['x']) for p in pts]
    xmin, xmax = min(xs), max(xs)
    pad = (xmax - xmin) * 0.12 if xmax - xmin > 1e-12 else max(abs(xmax) * 0.1, 0.05)
    xmin, xmax = xmin - pad, xmax + pad
    ys = [float(p['y']) for p in pts]
    if y_log:
        lo = math.log10(max(min(ys), 1e-9))
        hi = math.log10(max(max(ys), 1e-9))
        if hi - lo < 1e-9:
            hi = lo + 1.0
        else:
            ypad = (hi - lo) * 0.12
            lo, hi = lo - ypad, hi + ypad

        def ypos(v):
            return pb - (math.log10(max(v, 10 ** lo)) - lo) / (hi - lo) * (pb - pt)

        def ytick(f):
            return f'{10 ** (lo + f * (hi - lo)):.1e}'
    else:
        lo = 0.0
        hi = max(max(ys), 1e-9) * 1.15
        if threshold is not None and threshold > 0:
            hi = max(hi, float(threshold) * 1.1)

        def ypos(v):
            return pb - (max(0.0, v) / hi) * (pb - pt)

        def ytick(f):
            return (y_fmt or (lambda v: f'{v:g}'))(hi * f)

    def xpos(v):
        return pl + (v - xmin) / (xmax - xmin) * (pr - pl)

    def xtick(f):
        return (x_fmt or (lambda v: f'{v:g}'))(xmin + f * (xmax - xmin))

    esc = html.escape
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-label="{esc(title, quote=True)}" xmlns="http://www.w3.org/2000/svg">',
             f'<text x="{pl}" y="20" class="chart-title">{esc(title)}</text>']
    for i in range(4):
        f = i / 3.0
        yy = pb - f * (pb - pt)
        parts.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pr}" y2="{yy:.1f}" stroke="#94a3b8" '
                     f'stroke-opacity=".3" stroke-width="1"/>')
        parts.append(f'<text x="{pl - 6}" y="{yy + 3:.1f}" text-anchor="end">{esc(ytick(f))}</text>')
        xx = pl + f * (pr - pl)
        parts.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pb}" stroke="#94a3b8" '
                     f'stroke-opacity=".2" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{pb + 14}" text-anchor="middle">{esc(xtick(f))}</text>')
    parts.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pb}" stroke="#94a3b8"/>'
                 f'<line x1="{pl}" y1="{pb}" x2="{pr}" y2="{pb}" stroke="#94a3b8"/>')
    parts.append(f'<text x="{(pl + pr) / 2:.1f}" y="{height - 6}" text-anchor="middle">'
                 f'{esc(x_label)}</text>')
    mid_y = (pt + pb) / 2
    parts.append(f'<text x="14" y="{mid_y:.1f}" text-anchor="middle" '
                 f'transform="rotate(-90 14 {mid_y:.1f})">{esc(y_label)}</text>')
    if threshold is not None and threshold > 0:
        ty = ypos(float(threshold))
        if pt - 1 <= ty <= pb + 1:
            parts.append(f'<line x1="{pl}" y1="{ty:.1f}" x2="{pr}" y2="{ty:.1f}" stroke="#dc2626" '
                         f'stroke-width="1.5" stroke-dasharray="5 3"/>')
            parts.append(f'<text x="{pr}" y="{ty - 4:.1f}" text-anchor="end" '
                         f'style="fill:#dc2626">threshold</text>')
    for p in pts:
        cx, cy = xpos(float(p['x'])), ypos(float(p['y']))
        status = p.get('status') if p.get('status') in ('pass', 'fail', 'unknown') else 'unknown'
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" class="pt-{status}" '
                     f'stroke="#ffffff" stroke-width="1"/>')
        parts.append(f'<text x="{cx + 8:.1f}" y="{cy + 3:.1f}" class="pt-label">'
                     f'{esc(str(p.get("label") or ""))}</text>')
    parts.append('</svg>')
    return ''.join(parts)


def _status(passed):
    if passed is True:
        return 'pass'
    if passed is False:
        return 'fail'
    return 'unknown'


# --------------------------------------------------------------------- page

_CSS = """
:root{--bg:#f8fafc;--fg:#0f172a;--muted:#475569;--card:#ffffff;--border:#cbd5e1;--th:#f1f5f9;--ok:#15803d;--ok-bg:#dcfce7;--warn:#b45309;--warn-bg:#fef3c7;--bad:#b91c1c;--bad-bg:#fee2e2;--accent:#2563eb;--code:#f1f5f9}
@media (prefers-color-scheme:dark){:root{--bg:#0b1120;--fg:#e2e8f0;--muted:#94a3b8;--card:#111827;--border:#334155;--th:#1e293b;--ok:#4ade80;--ok-bg:#14532d;--warn:#fbbf24;--warn-bg:#78350f;--bad:#f87171;--bad-bg:#7f1d1d;--accent:#60a5fa;--code:#1e293b}}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,'Segoe UI',sans-serif;line-height:1.45}
main{max-width:1120px;margin:0 auto}
h1{font-size:1.5rem;margin:0 0 8px}h2{font-size:1.15rem;margin:28px 0 8px}h3{font-size:.95rem;margin:0 0 4px}
h3.sub{margin-top:16px}
.muted{color:var(--muted);font-size:.85rem}
.verdict{display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:14px 16px;border-radius:8px;background:var(--card);border:1px solid var(--border);margin:12px 0}
.verdict-badge{padding:2px 10px;border-radius:999px;font-weight:700;font-size:.85rem}
.verdict-badge.pass,.badge.pass{background:var(--ok-bg);color:var(--ok);border:1px solid var(--ok)}
.verdict-badge.fail,.badge.fail{background:var(--bad-bg);color:var(--bad);border:1px solid var(--bad)}
.verdict-badge.unknown,.badge.unknown{background:var(--th);color:var(--muted);border:1px solid var(--border)}
.badge{padding:1px 7px;border-radius:999px;font-size:.75rem;font-weight:600}
.facts{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;margin:8px 0;font-size:.85rem}
.facts dt{color:var(--muted)}.facts dd{margin:0}
.failures{margin:8px 0;padding-left:18px;color:var(--bad);font-size:.85rem}
.table-wrap{overflow-x:auto;margin:8px 0}
table{border-collapse:collapse;width:100%;font-size:.82rem;background:var(--card)}
th,td{border:1px solid var(--border);padding:4px 8px;text-align:left;vertical-align:top}
th{background:var(--th);font-weight:600}
.scatter{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0}
.scatter svg{background:var(--card);border:1px solid var(--border);border-radius:8px;max-width:100%;height:auto}
.scatter svg text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-size:10px;fill:var(--muted)}
.scatter svg .pt-label{fill:var(--fg)}
.scatter svg .chart-title{font-size:12px;font-weight:600;fill:var(--fg)}
svg .pt-pass{fill:#16a34a}svg .pt-fail{fill:#dc2626}svg .pt-unknown{fill:#64748b}
.selectors{display:flex;flex-wrap:wrap;gap:16px;margin:10px 0;font-size:.85rem}
select{background:var(--card);color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:4px 8px;font:inherit}
.answer{background:var(--card);border:1px solid var(--border);border-radius:8px;padding:12px 14px;margin:10px 0}
.prompt{white-space:pre-wrap;word-break:break-word;font-size:.88rem;margin-bottom:6px}
.label{color:var(--muted);font-size:.78rem;font-weight:600;text-transform:uppercase;letter-spacing:.03em;margin-top:6px}
.summary{color:var(--muted);font-size:.78rem;margin:4px 0}
.answer-text{white-space:pre-wrap;word-break:break-word;font-family:ui-monospace,Consolas,monospace;font-size:.85rem;padding:8px;border-radius:6px;background:var(--th);max-height:420px;overflow:auto}
.tok{cursor:help;border-radius:2px}
.tok.unusual{background:var(--warn-bg);color:var(--warn);border-bottom:1px dotted var(--warn)}
.tok.implausible{background:var(--bad-bg);color:var(--bad);border-bottom:1px solid var(--bad)}
details{margin-top:8px}summary{cursor:pointer;font-size:.82rem;color:var(--accent)}
code.cmd{display:block;background:var(--code);padding:8px;border-radius:6px;font-size:.8rem;overflow-x:auto;white-space:pre-wrap}
"""

_JS = r"""
(function () {
  'use strict';
  var DATA = JSON.parse(document.getElementById('qc-data').textContent);
  function byId(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }
  function isNode(c) { return c && typeof c === 'object' && c.nodeType === 1; }
  function isNum(x) { return typeof x === 'number' && isFinite(x); }
  function fmtNum(x, d) { return isNum(x) ? x.toFixed(d === undefined ? 4 : d) : '—'; }
  function fmtPct(x, d) { return isNum(x) ? (x * 100).toFixed(d === undefined ? 1 : d) + '%' : '—'; }
  function fmtBytes(n) {
    if (!isNum(n)) return '—';
    var u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'], i = 0, v = n;
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i += 1; }
    return (i === 0 ? v.toFixed(0) : v.toFixed(1)) + ' ' + u[i];
  }
  function fmtRate(x) { return isNum(x) ? x.toFixed(1) + ' tok/s' : '—'; }
  function fmtMemory(perf) {
    if (!perf || !isNum(perf.peakMemoryBytes)) return '—';
    var kind = perf.memoryKind === 'vram' ? 'VRAM ' : (perf.memoryKind === 'rss' ? 'RSS ' : '');
    return kind + fmtBytes(perf.peakMemoryBytes);
  }
  function badge(passed) {
    if (passed === true) return el('span', 'badge pass', 'PASS');
    if (passed === false) return el('span', 'badge fail', 'FAIL');
    return el('span', 'badge unknown', 'ungated');
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function table(headers, rows) {
    var t = el('table'), thead = el('thead'), tr = el('tr');
    headers.forEach(function (h) { tr.appendChild(el('th', null, h)); });
    thead.appendChild(tr);
    t.appendChild(thead);
    var tb = el('tbody');
    rows.forEach(function (cells) {
      var r = el('tr');
      cells.forEach(function (c) {
        var td = el('td');
        if (isNode(c)) td.appendChild(c);
        else td.textContent = c === null || c === undefined ? '—' : String(c);
        r.appendChild(td);
      });
      tb.appendChild(r);
    });
    t.appendChild(tb);
    return t;
  }

  // verdict header
  var v = DATA.verdict;
  var hv = byId('verdict');
  var label = v.gated ? (v.passed ? 'PASS' : 'FAIL') : 'UNGATED';
  hv.appendChild(el('span', 'verdict-badge ' + (v.gated ? (v.passed ? 'pass' : 'fail') : 'unknown'), label));
  if (v.gated) {
    hv.appendChild(el('span', 'verdict-main', v.passed
      ? ('Smallest passing quant: ' + (v.smallestQuant || '—'))
      : 'No quant meets every threshold'));
    if (v.passed && v.passingQuants && v.passingQuants.length) {
      hv.appendChild(el('span', 'muted', 'passing: ' + v.passingQuants.join(', ')));
    }
  } else {
    hv.appendChild(el('span', 'verdict-main', 'No thresholds were set for this run: no gate verdict'));
  }
  var dl = el('dl', 'facts');
  [['Model', DATA.model || '—'], ['Devices', DATA.devicesText || '—'],
   ['Engine', DATA.engineText || '—'], ['Created', DATA.createdUtc || '—']].forEach(function (pair) {
    dl.appendChild(el('dt', null, pair[0]));
    dl.appendChild(el('dd', null, pair[1]));
  });
  byId('verdict-meta').appendChild(dl);
  if (v.failures && v.failures.length) {
    var ul = el('ul', 'failures');
    v.failures.forEach(function (f) {
      var s = f.quant + ': ' + f.metric + (f.preset ? ' [' + f.preset + ']' : '') +
        ' = ' + f.value + ' (threshold ' + f.threshold + ')' + (f.backend ? ' [' + f.backend + ']' : '');
      ul.appendChild(el('li', null, s));
    });
    byId('verdict-failures').appendChild(ul);
  }

  // tradeoffs table (tokens/s and memory when recorded)
  var trows = DATA.quants.map(function (q) {
    var perf = q.performance || null;
    var regs = DATA.presets.map(function (p) {
      var n = q.regressions ? q.regressions[p] : null;
      return n === null || n === undefined ? '—' : n;
    }).join(' / ');
    return [q.name, fmtBytes(q.sizeBytes), perf ? fmtRate(perf.tokensPerSecond) : '—',
            fmtMemory(perf), fmtNum(q.kldMean, 5), fmtPct(q.implausibleRate, 2), regs, badge(q.passed)];
  });
  byId('tradeoffs-table').appendChild(table(
    ['Quant', 'Size', 'Tokens/s', 'Peak memory', 'KLD', 'Implausible', 'Regressions', 'Gate'], trows));

  // per-quant table
  var qheaders = ['Quant', 'Size', 'KLD', 'Top-1', 'Near flips', 'Confident flips']
    .concat(DATA.presets.map(function (p) { return 'Regressions: ' + p; }))
    .concat(['Implausible', 'Acceptance', 'Tokens/s', 'Memory', 'Gate']);
  var qrows = DATA.quants.map(function (q) {
    var perf = q.performance || null;
    var top1 = q.top1 && isNum(q.top1.rate) ? fmtPct(q.top1.rate, 2)
      : ((q.top1 && isNum(q.top1.agree) && isNum(q.top1.total))
        ? q.top1.agree + '/' + q.top1.total : '—');
    var cells = [q.name, fmtBytes(q.sizeBytes), fmtNum(q.kldMean, 5), top1,
                 q.nearTie === null || q.nearTie === undefined ? '—' : q.nearTie,
                 q.confident === null || q.confident === undefined ? '—' : q.confident];
    DATA.presets.forEach(function (p) {
      var n = q.regressions ? q.regressions[p] : null;
      cells.push(n === null || n === undefined ? '—' : n);
    });
    cells.push(fmtPct(q.implausibleRate, 2), fmtNum(q.acceptance, 3),
               perf ? fmtRate(perf.tokensPerSecond) : '—', fmtMemory(perf), badge(q.passed));
    return cells;
  });
  byId('quant-table').appendChild(table(qheaders, qrows));

  // devices comparison (multi-backend runs)
  if (DATA.devices && DATA.devices.rows && DATA.devices.rows.length) {
    var dbox = byId('device-table');
    dbox.appendChild(el('h3', 'sub', 'Per-backend results'));
    var drows = [];
    DATA.devices.rows.forEach(function (row) {
      DATA.devices.backends.forEach(function (b) {
        var x = row.backends ? row.backends[b] : null;
        if (!x) return;
        var regs = Object.keys(x.regressions || {}).map(function (k) {
          return k + ' ' + x.regressions[k];
        }).join(', ') || '—';
        drows.push([b, row.quant, fmtNum(x.meanKld, 5),
                    x.top1Agree !== null && x.positions ? x.top1Agree + '/' + x.positions : '—',
                    x.flips === null || x.flips === undefined ? '—' : x.flips,
                    regs, badge(x.passed)]);
      });
    });
    dbox.appendChild(table(['Backend', 'Quant', 'KLD', 'Top-1', 'Flips', 'Regressions', 'Gate'], drows));
  }

  // judged answers
  var selB = byId('answer-backend'), selQ = byId('answer-quant');
  DATA.backendNames.forEach(function (b) {
    var o = el('option', null, b);
    o.value = b;
    selB.appendChild(o);
  });
  selB.value = DATA.primaryBackend;
  DATA.quants.forEach(function (q) {
    var o = el('option', null, q.name);
    o.value = q.name;
    selQ.appendChild(o);
  });
  var defQ = v.smallestQuant || (DATA.quants[0] && DATA.quants[0].name) || '';
  if (defQ) selQ.value = defQ;
  if (DATA.backendNames.length < 2) selB.disabled = true;

  function tokTitle(tok) {
    var s = tok.c + ' · ratio ' + fmtNum(tok.r, 4) + ' · reference rank ' +
      (tok.k === null || tok.k === undefined ? '—' : tok.k);
    if (tok.a && tok.a.length) {
      s += ' · reference alternatives: ' + tok.a.map(function (a) {
        return (a[0] || '∅') + ' (' + fmtNum(a[1], 2) + ')';
      }).join(', ');
    }
    return s;
  }
  function answerCard(title, promptText, entry, quantName) {
    var card = el('article', 'answer');
    card.appendChild(el('h3', null, title));
    if (promptText) {
      var p = el('div', 'prompt');
      p.appendChild(el('span', 'label', 'Prompt: '));
      p.appendChild(el('span', null, promptText));
      card.appendChild(p);
      if (entry.promptTruncated) card.appendChild(el('p', 'muted', 'Prompt text truncated.'));
    }
    var q = entry.quants[quantName];
    if (!q) {
      card.appendChild(el('p', 'muted', 'No answer recorded for ' + quantName + '.'));
      return card;
    }
    var j = q.judgement;
    if (j) {
      var s = j.summary;
      card.appendChild(el('p', 'summary', 'tokens ' + s.tokens + ' · ok ' + s.ok +
        ' · unusual ' + s.unusual + ' · implausible ' + s.implausible + ' (' +
        fmtPct(s.implausibleRate, 2) + ') · acceptance ' + fmtNum(s.acceptance, 3) +
        ' · reference NLL ' + fmtNum(s.refNll, 3)));
      var ans = el('div', 'answer-text');
      j.tokens.forEach(function (tok) {
        var sp = el('span', 'tok ' + tok.c, tok.t === '' ? '∅' : tok.t);
        sp.title = tokTitle(tok);
        ans.appendChild(sp);
      });
      card.appendChild(ans);
      if (j.truncated) {
        card.appendChild(el('p', 'muted', 'Showing the first ' + j.tokens.length + ' of ' +
          j.total + ' tokens.'));
      }
    } else {
      card.appendChild(el('p', 'muted', 'No reference judgement recorded for this answer.'));
      card.appendChild(el('div', 'answer-text plain', q.text));
    }
    if (q.textTruncated) card.appendChild(el('p', 'muted', 'Answer text truncated.'));
    if (q.firstDivergence !== null && q.firstDivergence !== undefined) {
      card.appendChild(el('p', 'muted', 'First divergence from the reference at token ' +
        q.firstDivergence + '.'));
    }
    var det = el('details');
    det.appendChild(el('summary', null, 'Reference answer'));
    det.appendChild(el('div', 'answer-text ref', entry.reference.text));
    if (entry.reference.truncated) det.appendChild(el('p', 'muted', 'Reference text truncated.'));
    card.appendChild(det);
    return card;
  }
  function renderAnswers() {
    var b = selB.value, q = selQ.value;
    var box = byId('answers-list');
    clear(box);
    var bd = DATA.backends[b];
    if (!bd || !bd.hasOutputs) {
      box.appendChild(el('p', 'muted',
        'outputs.json was not recorded for this run: judged answers are not available.'));
      return;
    }
    box.appendChild(el('h3', 'sub', 'Fidelity prompts (' + bd.prompts.length + ')'));
    bd.prompts.forEach(function (p) {
      var title = 'Prompt ' + ((p.index === null || p.index === undefined ? 0 : p.index) + 1) +
        (p.id ? ' · ' + p.id : '');
      box.appendChild(answerCard(title, p.prompt, p, q));
    });
    var presets = {};
    bd.cases.forEach(function (c) {
      if (!presets[c.preset]) presets[c.preset] = [];
      presets[c.preset].push(c);
    });
    Object.keys(presets).forEach(function (name) {
      box.appendChild(el('h3', 'sub', 'Outcome cases · ' + name + ' (' +
        presets[name].length + ')'));
      presets[name].forEach(function (c) {
        box.appendChild(answerCard('Case ' + c.id, '', c, q));
      });
    });
    if (!bd.prompts.length && !bd.cases.length) {
      box.appendChild(el('p', 'muted', 'No answers were recorded in outputs.json.'));
    }
  }
  selB.addEventListener('change', renderAnswers);
  selQ.addEventListener('change', renderAnswers);
  renderAnswers();

  // outcome regressions
  var rbox = byId('regressions');
  if (!DATA.regressions.length) {
    rbox.appendChild(el('p', 'muted', 'No outcome regressions recorded.'));
  }
  DATA.regressions.forEach(function (r) {
    var card = el('article', 'answer');
    card.appendChild(el('h3', null, r.quant + ' · ' + r.preset + ' · ' + r.id +
      (r.backend ? ' · ' + r.backend : '')));
    card.appendChild(el('p', 'muted', 'reference margin ' + fmtNum(r.refMargin, 3) +
      ' · first divergence at token ' +
      (r.firstDivergence === null || r.firstDivergence === undefined ? '—' : r.firstDivergence)));
    if (r.refReason || r.quantReason) {
      card.appendChild(el('p', 'muted', 'reference: ' + (r.refReason || '—') +
        ' · quant: ' + (r.quantReason || '—')));
    }
    card.appendChild(el('div', 'label', 'Reference'));
    card.appendChild(el('div', 'answer-text ref', r.refText || ''));
    card.appendChild(el('div', 'label', 'Quant'));
    card.appendChild(el('div', 'answer-text', r.quantText || ''));
    rbox.appendChild(card);
  });

  // provenance
  var pbox = byId('provenance');
  var rc = DATA.provenance.receipt;
  if (rc) {
    pbox.appendChild(el('p', null, 'Receipt ' + rc.file + ' · sha256 ' + rc.sha256));
    pbox.appendChild(el('p', 'muted', 'Re-check every hash:'));
    pbox.appendChild(el('code', 'cmd', rc.verifyCommand));
    if (rc.models.length) {
      pbox.appendChild(el('h3', 'sub', 'Hashed files'));
      pbox.appendChild(table(['Role', 'Name', 'Path', 'SHA-256', 'Bytes'], rc.models.map(function (m) {
        return [m.role, m.name, m.path, m.sha256, fmtBytes(m.bytes)];
      })));
    }
    if (rc.binaries.length) {
      pbox.appendChild(table(['Binary', 'SHA-256', 'Bytes'], rc.binaries.map(function (b) {
        return [b.path, b.sha256, fmtBytes(b.bytes)];
      })));
    }
    if (rc.refpack) {
      pbox.appendChild(table(['Refpack file', 'SHA-256'], [
        ['manifest.json', rc.refpack.manifestSha256],
        [rc.refpack.dataFile || 'data.npz', rc.refpack.dataSha256]]));
    }
    if (rc.workloads.length) {
      pbox.appendChild(table(['Workload', 'Kind', 'Name', 'SHA-256'], rc.workloads.map(function (w) {
        return [w.path, w.kind, w.name, w.fileSha256 || w.contentSha256 || '—'];
      })));
    }
  } else {
    pbox.appendChild(el('p', 'muted', 'No receipt.json was found for this run.'));
  }
  if (DATA.provenance.runCommand) {
    pbox.appendChild(el('p', 'muted', 'Run command:'));
    pbox.appendChild(el('code', 'cmd', DATA.provenance.runCommand));
  }
  if (rc && rc.commands && rc.commands.length) {
    var det = el('details');
    det.appendChild(el('summary', null, 'Recorded commands'));
    rc.commands.forEach(function (c) {
      det.appendChild(el('div', 'label', c.label));
      det.appendChild(el('code', 'cmd', c.command));
    });
    pbox.appendChild(det);
  }
  if (DATA.provenance.environment) {
    var env = DATA.provenance.environment;
    var erows = Object.keys(env).map(function (k) {
      var val = env[k];
      if (val && typeof val === 'object') val = JSON.stringify(val);
      return [k, val === null || val === undefined ? '—' : val];
    });
    pbox.appendChild(el('h3', 'sub', 'Environment'));
    pbox.appendChild(table(['Field', 'Value'], erows));
  }
})();
"""


def _page(data, scatter_html):
    payload = _json_for_script(data)
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<title>Quant check results</title>\n'
        f'<style>{_CSS}</style>\n</head>\n<body>\n<main>\n'
        '<header>\n<h1>Quant check results</h1>\n'
        '<div id="verdict" class="verdict"></div>\n'
        '<div id="verdict-meta"></div>\n<div id="verdict-failures"></div>\n</header>\n'
        '<section>\n<h2>Tradeoffs</h2>\n'
        f'<div class="scatter">{scatter_html}</div>\n'
        '<div class="table-wrap" id="tradeoffs-table"></div>\n</section>\n'
        '<section>\n<h2>Per-quant results</h2>\n'
        '<div class="table-wrap" id="quant-table"></div>\n'
        '<div id="device-table"></div>\n</section>\n'
        '<section>\n<h2>Judged answers</h2>\n'
        '<p class="muted">Every token of the quant\'s own answer is scored by the reference '
        'model. <span class="tok ok">ok</span> = likely under the reference, '
        '<span class="tok unusual">unusual</span> = low probability under the reference, '
        '<span class="tok implausible">implausible</span> = the reference finds it very '
        'unlikely. Hover a token for its ratio and the reference alternatives.</p>\n'
        '<div class="selectors">'
        '<label>Backend <select id="answer-backend"></select></label> '
        '<label>Quant <select id="answer-quant"></select></label></div>\n'
        '<div id="answers-list"></div>\n</section>\n'
        '<section>\n<h2>Outcome regressions</h2>\n<div id="regressions"></div>\n</section>\n'
        '<section>\n<h2>Provenance</h2>\n<div id="provenance"></div>\n</section>\n'
        '</main>\n'
        f'<script type="application/json" id="qc-data">{payload}</script>\n'
        f'<script>{_JS}</script>\n'
        '</body>\n</html>\n'
    )


# --------------------------------------------------------------------- build

def build_page(run_dir, out_path=None, *, receipt_path=None):
    """Write the shareable results page of one run directory -> output path.

    Missing outputs.json, report.json, receipt.json, devices.json and
    performance data degrade gracefully; a missing or malformed fidelity.json
    raises ShareError."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ShareError(f'run directory not found: {run_dir}')
    fidelity = _read_json(run_dir / 'fidelity.json')
    if not isinstance(fidelity, dict):
        raise ShareError(f'cannot read fidelity result {run_dir / "fidelity.json"}')
    if fidelity.get('format') != 'quantcheck-fidelity/1':
        raise ShareError('fidelity result: expected format quantcheck-fidelity/1 '
                         f'(got {fidelity.get("format")!r})')

    devices = _read_json(run_dir / 'devices.json')
    if not (isinstance(devices, dict) and devices.get('format') == 'quantcheck-devices/1'
            and isinstance(devices.get('backends'), list) and devices['backends']):
        devices = None
    if devices is not None:
        backends = [str(b) for b in devices['backends']]
        primary = str(devices.get('primary') or backends[0])
        if primary not in backends:
            backends.insert(0, primary)
    else:
        engine0 = _engine_of(fidelity)
        name = str(engine0.get('backend') or '').lower() or 'run'
        backends, primary = [name], name

    per_backend = {}
    for b in backends:
        bdir = run_dir if b == primary else run_dir / 'backends' / b
        fid_b = fidelity if b == primary else _read_json(bdir / 'fidelity.json')
        if not isinstance(fid_b, dict) or fid_b.get('format') != 'quantcheck-fidelity/1':
            fid_b = None
        out_b = _read_json(bdir / 'outcomes.json')
        if not isinstance(out_b, dict) or out_b.get('format') != 'quantcheck-outcomes/1':
            out_b = None
        per_backend[b] = {
            'dir': bdir, 'fidelity': fid_b, 'outcomes': out_b,
            'report': _report_for(bdir, fid_b, out_b),
            'outputs': outputs.load_outputs(bdir),
        }

    prim = per_backend[primary]
    per_quant = _per_quant(prim['fidelity'], prim['report'])
    names = [str(q['quant']) for q in per_quant]
    variants = prim['fidelity'].get('variants')
    v0 = variants[0] if isinstance(variants, list) and variants and isinstance(variants[0], dict) else {}
    quants_v0 = v0.get('quants') if isinstance(v0.get('quants'), dict) else {}
    presets = _presets(prim['outcomes'])
    regs_by = _regressions_by_preset(prim['outcomes'], names)

    quant_rows = []
    for row in per_quant:
        name = str(row['quant'])
        qv = quants_v0.get(name) if isinstance(quants_v0.get(name), dict) else {}
        perf = _performance(qv.get('performance'))
        size = (perf or {}).get('sizeBytes')
        if size is None:
            size = _num(row.get('bytes'))
        judgement = _summary(qv.get('judgement')) or _summary(row.get('judgement'))
        top1 = row.get('top1Agreement') if isinstance(row.get('top1Agreement'), dict) else {}
        impl = _num(row.get('implausibleRate'))
        if impl is None and judgement:
            impl = judgement.get('implausibleRate')
        quant_rows.append({
            'name': name,
            'sizeBytes': size,
            'kldMean': _num(row.get('kldMean')),
            'top1': {'agree': _int(top1.get('agree')), 'total': _int(top1.get('total')),
                     'rate': _num(top1.get('rate'))},
            'nearTie': _int(row.get('nearTieFlips')),
            'confident': _int(row.get('confidentFlips')),
            'flipsTotal': _int(row.get('flipsTotal')),
            'regressions': {p: regs_by.get(p, {}).get(name) for p in presets},
            'implausibleRate': impl,
            'acceptance': judgement.get('acceptance') if judgement else None,
            'judgement': judgement,
            'passed': row.get('passed') if isinstance(row.get('passed'), bool) else None,
            'failures': [_failure(f) for f in (row.get('failures') or []) if isinstance(f, dict)],
            'performance': perf,
        })

    rep = prim['report']
    thresholds = rep.get('thresholds') if rep and isinstance(rep.get('thresholds'), dict) else None
    if rep and isinstance(rep.get('verdict'), dict):
        rv = rep['verdict']
        verdict = {
            'gated': True, 'passed': bool(rv.get('passed')),
            'smallestQuant': rv.get('smallestQuant') if isinstance(rv.get('smallestQuant'), str) else None,
            'passingQuants': [str(x) for x in rv.get('passingQuants') or []],
            'failures': [_failure(f) for f in rv.get('failures') or [] if isinstance(f, dict)],
        }
    else:
        verdict = {'gated': False, 'passed': None, 'smallestQuant': None,
                   'passingQuants': [], 'failures': []}

    engine = _engine_of(prim['fidelity'])
    ref_pack = v0.get('referencePack') if isinstance(v0.get('referencePack'), dict) else {}
    tool = ref_pack.get('tool')
    commit = prim['fidelity'].get('llamaCommit') or engine.get('llamaCommit')
    eng_parts = []
    if engine.get('backend'):
        eng_parts.append(str(engine['backend']))
    if engine.get('gpu'):
        eng_parts.append(str(engine['gpu']))
    if engine.get('threads') is not None:
        eng_parts.append(f"threads {engine['threads']}")
    if commit:
        eng_parts.append('llama.cpp ' + str(commit)[:12])
    flags = engine.get('buildFlags') if isinstance(engine.get('buildFlags'), dict) else {}
    if flags.get('runtime'):
        eng_parts.append(f"{flags['runtime']} {flags.get('version') or ''}".strip())
    elif isinstance(tool, dict) and tool.get('version'):
        eng_parts.append(str(tool['version']))
    engine_text = ', '.join(eng_parts) or '—'
    if devices is not None:
        devices_text = ', '.join(backends) + f' (primary {primary})'
        gpu = devices.get('gpu')
        if gpu:
            devices_text += ' · ' + str(gpu)
    else:
        devices_text = backends[0] + (f" · {engine['gpu']}" if engine.get('gpu') else '')

    model = prim['fidelity'].get('model') or (rep or {}).get('model')
    if not model:
        model = (ref_pack.get('model') or {}).get('path') if isinstance(ref_pack.get('model'), dict) else None
    created = (rep or {}).get('createdUtc') or prim['fidelity'].get('createdUtc')
    if not created and isinstance(prim['outputs'], dict):
        created = prim['outputs'].get('createdUtc')

    # tradeoff scatter points
    kld_points, impl_points = [], []
    for q in quant_rows:
        if q['sizeBytes'] is None:
            continue
        gb = q['sizeBytes'] / 1e9
        status = _status(q['passed'])
        if q['kldMean'] is not None:
            kld_points.append({'label': q['name'], 'x': gb, 'y': q['kldMean'], 'status': status})
        if q['implausibleRate'] is not None:
            impl_points.append({'label': q['name'], 'x': gb, 'y': q['implausibleRate'],
                                'status': status})
    th_max_kld = thresholds.get('maxKld') if thresholds else None
    th_max_impl = thresholds.get('maxImplausibleRate') if thresholds else None
    charts = []
    if kld_points:
        charts.append(_scatter_svg(
            kld_points, title='Size vs KLD (mean, log scale)', x_label='model size (GB)',
            y_label='mean KLD vs reference', y_log=True,
            x_fmt=lambda v: f'{v:.2f} GB', threshold=_num(th_max_kld)))
    if impl_points:
        charts.append(_scatter_svg(
            impl_points, title='Size vs implausible rate', x_label='model size (GB)',
            y_label='implausible tokens', y_fmt=lambda v: f'{v * 100:.1f}%',
            x_fmt=lambda v: f'{v:.2f} GB', threshold=_num(th_max_impl)))
    notes = []
    if not kld_points:
        notes.append('No model sizes recorded: the tradeoff charts are not shown.')
    if kld_points and not impl_points:
        notes.append('No reference judgements recorded: the implausible-rate chart is not shown.')
    scatter_html = ''.join(charts) + ''.join(f'<p class="muted">{html.escape(n)}</p>' for n in notes)

    # judged answers per backend
    answer_data = {b: _answers(per_backend[b]['outputs']) for b in backends}

    # outcome regressions
    regressions = _outcome_regressions(rep, prim['outcomes'], primary)
    if not regressions:
        for b in backends:
            if b == primary:
                continue
            more = _outcome_regressions(per_backend[b]['report'], per_backend[b]['outcomes'], b)
            for r in more:
                if len(regressions) >= MAX_REGRESSIONS:
                    break
                regressions.append(r)

    # devices comparison rows
    dev_data = None
    if devices is not None:
        drows = []
        dev_quants = devices.get('quants') if isinstance(devices.get('quants'), dict) else {}
        for name in names:
            dq = dev_quants.get(name) if isinstance(dev_quants.get(name), dict) else {}
            row = {}
            for b in backends:
                x = (dq.get('backends') or {}).get(b) if isinstance(dq.get('backends'), dict) else None
                if not isinstance(x, dict):
                    continue
                row[b] = {
                    'meanKld': _num(x.get('meanKld')), 'top1Agree': _int(x.get('top1Agree')),
                    'positions': _int(x.get('positions')), 'flips': _int(x.get('flips')),
                    'nearTie': _int(x.get('nearTie')), 'confident': _int(x.get('confident')),
                    'regressions': _jsonable(x.get('regressions')) if isinstance(x.get('regressions'), dict) else {},
                    'passed': x.get('passed') if isinstance(x.get('passed'), bool) else None,
                }
            drows.append({'quant': name, 'backends': row})
        dv = devices.get('verdict') if isinstance(devices.get('verdict'), dict) else {}
        per_b = dv.get('backends') if isinstance(dv.get('backends'), dict) else {}
        dev_data = {
            'backends': backends, 'primary': primary, 'gpu': _str(devices.get('gpu')) or None,
            'rows': drows,
            'verdict': {
                'passed': dv.get('passed') if isinstance(dv.get('passed'), bool) else None,
                'smallestQuant': dv.get('smallestQuant') if isinstance(dv.get('smallestQuant'), str) else None,
                'perBackend': {b: {'passed': x.get('passed') if isinstance(x.get('passed'), bool) else None,
                                   'smallestQuant': x.get('smallestQuant') if isinstance(x.get('smallestQuant'), str) else None,
                                   'exitCode': _int(x.get('exitCode'))}
                               for b, x in per_b.items() if isinstance(x, dict)},
            },
        }

    # provenance
    rpath = Path(receipt_path) if receipt_path else run_dir / 'receipt.json'
    receipt_info = _receipt(rpath)
    run_doc = _read_json(run_dir / 'run.json')
    run_cmd = run_doc.get('command') if isinstance(run_doc, dict) and isinstance(run_doc.get('command'), str) else None

    data = {
        'model': _public_model_name(model) if isinstance(model, str) else None,
        'repo': prim['fidelity'].get('repo') if isinstance(prim['fidelity'].get('repo'), str) else None,
        'revision': prim['fidelity'].get('revision') if isinstance(prim['fidelity'].get('revision'), str) else None,
        'createdUtc': created if isinstance(created, str) else None,
        'verdict': verdict,
        'thresholds': _jsonable(thresholds) if thresholds else None,
        'devicesText': devices_text,
        'engineText': engine_text,
        'primaryBackend': primary,
        'backendNames': backends,
        'presets': presets,
        'quants': quant_rows,
        'devices': dev_data,
        'backends': answer_data,
        'regressions': regressions,
        'provenance': {
            'receipt': receipt_info,
            'runCommand': run_cmd,
            'environment': _jsonable(receipt_info.get('environment')) if receipt_info else None,
        },
    }
    data = _strip_local_paths(_jsonable(data), run_dir)
    out_path = Path(out_path) if out_path is not None else run_dir / SHARE_FILE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_page(data, scatter_html), encoding='utf-8')
    return out_path

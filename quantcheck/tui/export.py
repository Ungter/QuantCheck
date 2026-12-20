"""`e` in the TUI: report.json, report.html, results.html, receipt.json of a finished
run, written by the same code as `python -m quantcheck report --run DIR` and
`python -m quantcheck share --run DIR`.

The first backend's run directory is exported to <export dir>, every further
backend (a multi-backend run) to <export dir>/backends/<name>, mirroring the
run layout. Fails closed (ExportError) without thresholds, without the run's
result files or when the receipt cannot hash a recorded file.
"""
import math
import shlex
from pathlib import Path

from .. import cli
from .. import config as qconfig
from .. import detok, engine, noise, receipt, refpack, report, share, template, workloads

EXPORT_DIR = 'export'


class ExportError(RuntimeError):
    """The run cannot be exported (message is shown in the TUI)."""


def checked_thresholds(thr):
    """Recorded run_start thresholds -> validated threshold dict. Fail closed."""
    if not isinstance(thr, dict):
        raise ExportError('the run recorded no thresholds')
    try:
        reg = thr['maxOutcomeRegressions']
        presets = dict(reg['presets'])
        for name, value in presets.items():
            if not isinstance(name, str) or isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ExportError(f'recorded preset threshold {name!r}={value!r} is invalid')
        margin = thr['marginThreshold']
        if margin is None or not math.isfinite(float(margin)):
            raise ExportError('recorded margin threshold is invalid')
        cfg = qconfig.merge_config(
            qconfig.default_config(), max_kld=thr['maxKld'],
            max_confident_flip_rate=thr['maxConfidentFlipRate'],
            max_outcome_regressions=reg['default'], preset_regressions=presets,
            margin_threshold=margin, max_implausible_rate=thr.get('maxImplausibleRate'))
        cfg['source'] = thr.get('source')
        if not isinstance(thr.get('requireTemplateMatch', False), bool):
            raise ExportError('recorded require_template_match is not a boolean')
        cfg['requireTemplateMatch'] = bool(thr.get('requireTemplateMatch', False))
        for key in ('judgeUnusualRatio', 'judgeImplausibleRatio'):
            if key in thr:
                cfg[key] = thr[key]
        qconfig._check_judge_ratios(cfg, 'recorded thresholds')
    except (KeyError, TypeError, ValueError, qconfig.ConfigError) as exc:
        raise ExportError(f'recorded thresholds are invalid: {exc}') from None
    if not qconfig.has_thresholds(cfg):
        raise ExportError('this run has no thresholds, so there is no verdict to export: '
                          'start it with --config quantcheck.toml or --max-*')
    return cfg


def backend_dirs(run_dir, backends):
    run_dir = Path(run_dir)
    return [(b, run_dir if i == 0 else run_dir / 'backends' / b) for i, b in enumerate(backends)]


def _report_command(run_dir, out_json, out_html, out_receipt, thresholds, noise_floor_path):
    parts = ['python -m quantcheck report', '--run', run_dir.as_posix()]
    if thresholds.get('source'):
        parts += ['--config', str(thresholds['source'])]
    else:
        if thresholds.get('maxKld') is not None:
            parts += ['--max-kld', repr(thresholds['maxKld'])]
        if thresholds.get('maxConfidentFlipRate') is not None:
            parts += ['--max-confident-flip-rate', repr(thresholds['maxConfidentFlipRate'])]
        if thresholds.get('maxImplausibleRate') is not None:
            parts += ['--max-implausible-rate', repr(thresholds['maxImplausibleRate'])]
        reg = thresholds['maxOutcomeRegressions']
        if reg['default'] is not None:
            parts += ['--max-outcome-regressions', str(reg['default'])]
        for name, n in reg['presets'].items():
            parts += ['--preset-regressions', f'{name}={n}']
        parts += ['--margin-threshold', repr(thresholds['marginThreshold'])]
    if noise_floor_path:
        parts += ['--noise-floor', Path(noise_floor_path).as_posix()]
    parts += ['--out', out_json.as_posix(), '--html', out_html.as_posix(),
              '--receipt', out_receipt.as_posix()]
    return ' '.join(shlex.quote(p) if i else p for i, p in enumerate(parts))


def export_run(run_dir, backends, out_dir, thresholds, *, binary, noise_floor=None,
               noise_floor_path=None):
    """Write report.json, report.html, results.html and receipt.json for every
    backend of a run. -> [{'backend', 'dir', 'passed', 'smallestQuant', 'files'}]"""
    thresholds = checked_thresholds(thresholds)
    if not backends:
        raise ExportError('the run has no backends')
    if not binary or not all(isinstance(t, str) and t for t in binary):
        raise ExportError('the run recorded no qc_logits binary for the receipt')
    out_dir = Path(out_dir)
    written = []
    for b, bdir in backend_dirs(run_dir, backends):
        edir = out_dir if b == backends[0] else out_dir / 'backends' / b
        for name in ('fidelity.json', 'outcomes.json'):
            if not (bdir / name).is_file():
                raise ExportError(f'{b}: {bdir / name} not found (export needs the run directory '
                                  f'with its result files)')
        out_json, out_html, out_receipt = edir / 'report.json', edir / 'report.html', edir / 'receipt.json'
        out_results = edir / 'results.html'
        commands = cli.run_commands(bdir)
        commands.append({'label': 'report', 'command': _report_command(
            bdir, out_json, out_html, out_receipt, thresholds, noise_floor_path)})
        commands.append({'label': 'verify-receipt',
                         'command': f'python -m quantcheck verify-receipt --receipt {out_receipt.as_posix()}'})
        try:
            fidelity = cli._load_json(bdir / 'fidelity.json', 'fidelity result')
            outcomes_doc = cli._load_json(bdir / 'outcomes.json', 'outcomes result')
            doc = cli._write_report(fidelity, outcomes_doc, thresholds, out_json=out_json,
                                    out_html=out_html, out_receipt=out_receipt, binary=list(binary),
                                    commands=commands, noise_floor=noise_floor,
                                    noise_floor_path=noise_floor_path)
            share.build_page(bdir, out_results, receipt_path=out_receipt)
        except (cli.CliError, refpack.RefpackError, receipt.ReceiptError, report.ReportError,
                engine.EngineError, detok.DetokError, template.TemplateError, workloads.WorkloadError,
                noise.NoiseError, share.ShareError, qconfig.ConfigError, OSError, ValueError,
                KeyError, TypeError) as exc:
            raise ExportError(f'{b}: {exc}') from None
        v = doc['verdict']
        written.append({'backend': b, 'dir': edir, 'passed': bool(v['passed']),
                        'smallestQuant': v['smallestQuant'],
                        'files': [out_json, out_html, out_receipt, out_results]})
    return written

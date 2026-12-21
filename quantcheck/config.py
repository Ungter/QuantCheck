"""Thresholds for the quant check report, from quantcheck.toml or JSON.

Flat keys (TOML top level, JSON top level):

  margin_threshold         float, near-tie / confident flip boundary in nats (default ln 2)
  max_kld                  float >= 0, max mean KLD per quant (averaged over variants)
  max_confident_flip_rate  float in [0, 1], max confident flips / positions per quant
  max_outcome_regressions  int >= 0, default max regressions per quant and preset
  preset_regressions       table preset-name -> int (overrides the default per preset)
  require_template_match   bool (default false): fail a quant whose GGUF chat
                           template differs from the reference's (wrong-template gate)
   judge_unusual_ratio      float in (0, 1], token ratio below which a quant answer
                            token is 'unusual' (default 0.1)
   judge_implausible_ratio  float in (0, judge_unusual_ratio], token ratio below
                            which a quant answer token is 'implausible' (default 0.01)
   max_implausible_rate     float in [0, 1], max implausible tokens / judged tokens
                            per quant (default unset: not gated)

Unknown keys, wrong types and out-of-range values raise ConfigError. The CLI
flags --max-kld, --max-confident-flip-rate, --max-outcome-regressions,
--preset-regressions NAME=N, --max-implausible-rate and --margin-threshold
override the config file. A report needs at least one max_* gate (fail closed).
"""
import json
import math
import tomllib
from pathlib import Path

from . import metrics

CONFIG_KEYS = ('margin_threshold', 'max_kld', 'max_confident_flip_rate',
               'max_outcome_regressions', 'preset_regressions', 'require_template_match',
               'judge_unusual_ratio', 'judge_implausible_ratio', 'max_implausible_rate',
               'gate')
GATE_MODES = ('default', 'strict')


class ConfigError(RuntimeError):
    """The threshold config file is unreadable or a value is invalid."""


def _check_number(value, key, where, *, integer=False, lo=None, hi=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f'{where}: {key} must be a number, got {value!r}')
    if integer and not isinstance(value, int):
        raise ConfigError(f'{where}: {key} must be an integer, got {value!r}')
    if not integer and not math.isfinite(float(value)):
        raise ConfigError(f'{where}: {key} must be finite, got {value!r}')
    if lo is not None and value < lo:
        raise ConfigError(f'{where}: {key} must be >= {lo}, got {value!r}')
    if hi is not None and value > hi:
        raise ConfigError(f'{where}: {key} must be <= {hi}, got {value!r}')
    return float(value) if not integer else int(value)


def default_config():
    """No thresholds set; margin threshold at the metrics default."""
    return {'source': None, 'marginThreshold': metrics.DEFAULT_MARGIN_THRESHOLD,
            'maxKld': None, 'maxConfidentFlipRate': None,
            'maxOutcomeRegressions': {'default': None, 'presets': {}},
            'requireTemplateMatch': False,
            'judgeUnusualRatio': 0.1, 'judgeImplausibleRatio': 0.01,
            'maxImplausibleRate': None, 'gate': 'default'}


def parse_config(obj, source='<config>'):
    """Parsed TOML/JSON object -> normalized threshold dict. Fail closed."""
    if not isinstance(obj, dict):
        raise ConfigError(f'{source}: expected an object/table of thresholds')
    unknown = sorted(set(obj) - set(CONFIG_KEYS))
    if unknown:
        raise ConfigError(f'{source}: unknown key(s) {unknown}; allowed: {list(CONFIG_KEYS)}')
    cfg = default_config()
    cfg['source'] = source
    if 'margin_threshold' in obj:
        v = _check_number(obj['margin_threshold'], 'margin_threshold', source, lo=0.0)
        cfg['marginThreshold'] = v
    if 'max_kld' in obj:
        cfg['maxKld'] = _check_number(obj['max_kld'], 'max_kld', source, lo=0.0)
    if 'max_confident_flip_rate' in obj:
        cfg['maxConfidentFlipRate'] = _check_number(obj['max_confident_flip_rate'],
                                                    'max_confident_flip_rate', source, lo=0.0, hi=1.0)
    if 'max_outcome_regressions' in obj:
        cfg['maxOutcomeRegressions']['default'] = _check_number(
            obj['max_outcome_regressions'], 'max_outcome_regressions', source, integer=True, lo=0)
    if 'preset_regressions' in obj:
        table = obj['preset_regressions']
        if not isinstance(table, dict):
            raise ConfigError(f'{source}: preset_regressions must be a table of preset -> int')
        presets = {}
        for name, val in table.items():
            if not isinstance(name, str) or not name.strip():
                raise ConfigError(f'{source}: preset_regressions has an empty preset name')
            presets[name] = _check_number(val, f'preset_regressions.{name}', source, integer=True, lo=0)
        cfg['maxOutcomeRegressions']['presets'] = presets
    if 'require_template_match' in obj:
        if not isinstance(obj['require_template_match'], bool):
            raise ConfigError(f"{source}: require_template_match must be true or false, "
                              f"got {obj['require_template_match']!r}")
        cfg['requireTemplateMatch'] = obj['require_template_match']
    if 'judge_unusual_ratio' in obj:
        cfg['judgeUnusualRatio'] = _check_number(obj['judge_unusual_ratio'], 'judge_unusual_ratio',
                                                 source, lo=0.0, hi=1.0)
    if 'judge_implausible_ratio' in obj:
        cfg['judgeImplausibleRatio'] = _check_number(obj['judge_implausible_ratio'],
                                                     'judge_implausible_ratio', source, lo=0.0, hi=1.0)
    _check_judge_ratios(cfg, source)
    if 'max_implausible_rate' in obj:
        cfg['maxImplausibleRate'] = _check_number(obj['max_implausible_rate'], 'max_implausible_rate',
                                                  source, lo=0.0, hi=1.0)
    if 'gate' in obj:
        if not isinstance(obj['gate'], str) or obj['gate'] not in GATE_MODES:
            raise ConfigError(f"{source}: gate must be one of {list(GATE_MODES)}, "
                              f"got {obj['gate']!r}")
        cfg['gate'] = obj['gate']
    return cfg


def _check_judge_ratios(cfg, where):
    for key, snake in (('judgeUnusualRatio', 'judge_unusual_ratio'),
                       ('judgeImplausibleRatio', 'judge_implausible_ratio')):
        if not 0.0 < cfg[key] <= 1.0:
            raise ConfigError(f'{where}: {snake} must be in (0, 1], got {cfg[key]!r}')
    if cfg['judgeImplausibleRatio'] > cfg['judgeUnusualRatio']:
        raise ConfigError(f'{where}: judge_implausible_ratio must be <= judge_unusual_ratio')


def load_config(path):
    """Read a .toml or .json threshold file -> normalized threshold dict."""
    p = Path(path)
    try:
        text = p.read_text(encoding='utf-8')
    except OSError as exc:
        raise ConfigError(f'cannot read config {path}: {exc}') from None
    suffix = p.suffix.lower()
    try:
        if suffix == '.toml':
            obj = tomllib.loads(text)
        elif suffix == '.json':
            obj = json.loads(text)
        else:
            raise ConfigError(f'{path}: config must be .toml or .json, got {suffix or "no suffix"!r}')
    except (tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f'{path}: invalid {suffix[1:].upper()}: {exc}') from None
    return parse_config(obj, str(path).replace('\\', '/'))


def parse_preset_regressions(items):
    """['qa-exact=8', ...] -> {'qa-exact': 8}. Strict."""
    out = {}
    for item in items or []:
        if '=' not in item:
            raise ConfigError(f'--preset-regressions expects NAME=N, got {item!r}')
        name, _, val = item.partition('=')
        if not name.strip():
            raise ConfigError(f'--preset-regressions: empty preset name in {item!r}')
        try:
            n = int(val)
        except ValueError:
            raise ConfigError(f'--preset-regressions: {item!r} value is not an integer') from None
        if n < 0:
            raise ConfigError(f'--preset-regressions: {item!r} must be >= 0')
        out[name.strip()] = n
    return out


def merge_config(base, *, max_kld=None, max_confident_flip_rate=None, max_outcome_regressions=None,
                 preset_regressions=None, margin_threshold=None, max_implausible_rate=None,
                 strict_gate=False, source_note=None):
    """Return a copy of `base` with the given flag values applied."""
    cfg = {'source': base.get('source'), 'marginThreshold': base['marginThreshold'],
           'maxKld': base['maxKld'], 'maxConfidentFlipRate': base['maxConfidentFlipRate'],
           'maxOutcomeRegressions': {'default': base['maxOutcomeRegressions']['default'],
                                     'presets': dict(base['maxOutcomeRegressions']['presets'])},
           'requireTemplateMatch': bool(base.get('requireTemplateMatch')),
           'judgeUnusualRatio': base.get('judgeUnusualRatio', 0.1),
           'judgeImplausibleRatio': base.get('judgeImplausibleRatio', 0.01),
           'maxImplausibleRate': base.get('maxImplausibleRate'),
           'gate': base.get('gate', 'default')}
    where = 'flag'
    if max_kld is not None:
        cfg['maxKld'] = _check_number(max_kld, '--max-kld', where, lo=0.0)
    if max_confident_flip_rate is not None:
        cfg['maxConfidentFlipRate'] = _check_number(max_confident_flip_rate,
                                                    '--max-confident-flip-rate', where, lo=0.0, hi=1.0)
    if max_outcome_regressions is not None:
        cfg['maxOutcomeRegressions']['default'] = _check_number(
            max_outcome_regressions, '--max-outcome-regressions', where, integer=True, lo=0)
    if preset_regressions:
        cfg['maxOutcomeRegressions']['presets'].update(preset_regressions)
    if margin_threshold is not None:
        cfg['marginThreshold'] = _check_number(margin_threshold, '--margin-threshold', where, lo=0.0)
    if max_implausible_rate is not None:
        cfg['maxImplausibleRate'] = _check_number(max_implausible_rate, '--max-implausible-rate',
                                                  where, lo=0.0, hi=1.0)
    if strict_gate:
        cfg['gate'] = 'strict'
    _check_judge_ratios(cfg, where)
    if source_note:
        cfg['source'] = source_note
    return cfg


def has_thresholds(cfg):
    """True when at least one gate is set."""
    return (cfg.get('maxKld') is not None or cfg.get('maxConfidentFlipRate') is not None
            or cfg['maxOutcomeRegressions']['default'] is not None
            or bool(cfg['maxOutcomeRegressions']['presets'])
            or bool(cfg.get('requireTemplateMatch'))
            or cfg.get('maxImplausibleRate') is not None)

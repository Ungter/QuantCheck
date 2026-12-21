"""Run state behind the TUI: folds quantcheck events (live or replayed) into grid
rows, token strips, flips, outcome cases, the device comparison and the verdict.

Pure Python (no Textual, no Rich) so it can be tested on its own. Rows are one
quant on one backend, in run_start order (quant major). Live values are counted
from position/case events; once a quant_summary arrives its numbers are shown.
"""
from pathlib import Path

from .. import metrics
from ..events import EventError

FILTERS = ('all', 'confident', 'near_tie')
FILTER_LABELS = {'all': 'all', 'confident': 'confident', 'near_tie': 'near-tie'}
CASE_FILTERS = ('all', 'regressions')
CLASS_ORDER = {'regression': 0, 'improvement': 1, 'unchanged_fail': 2, 'unchanged_pass': 3}
EXIT_USAGE = 2


def preset_name(path):
    return Path(str(path)).stem


def token_text(pos):
    """Display text of a position's forced (reference greedy) token, or None."""
    if pos['token'] == pos['refToken']:
        return pos['refText']
    top = pos['refTop']
    for tid, text in zip(top['ids'], top['text']):
        if tid == pos['token']:
            return text
    return None


def quant_margin(pos):
    """Quant top-1 minus top-2 log-prob at a position (None with a single entry)."""
    lps = pos['quantTop']['logprobs']
    return lps[0] - lps[1] if len(lps) >= 2 else None


class Row:
    """One quant on one backend: progress, fidelity, flips, regressions, gate."""

    def __init__(self, quant, backend, cases_total=0):
        self.quant, self.backend = quant, backend
        self.key = (quant, backend)
        self.stage = 'queued'
        self.total = None            # scored positions (score stage total)
        self.positions = 0
        self.agree = 0
        self.kld_sum = 0.0
        self.kld_n = 0
        self.kld_inf = False         # a position with non-finite KLD
        self.near = 0
        self.confident = 0
        self.summary = None          # quant_summary event
        self.cases_total = cases_total
        self.cases = 0
        self.regressions = {}        # preset -> regressions so far
        self.preset_cases = {}       # preset -> cases so far
        self.passed = None           # gate result on this backend (None: pending or ungated)
        self.failures = []

    # live counters, then the quant_summary once it arrived
    @property
    def live_mean_kld(self):
        if self.kld_inf or not self.kld_n:
            return None
        return self.kld_sum / self.kld_n

    @property
    def agreement(self):
        if self.summary is not None:
            return self.summary['agreement']
        return self.agree / self.positions if self.positions else None

    @property
    def mean_kld(self):
        return self.summary['meanKld'] if self.summary is not None else self.live_mean_kld

    @property
    def near_tie(self):
        return self.summary['nearTie'] if self.summary is not None else self.near

    @property
    def confident_flips(self):
        return self.summary['confident'] if self.summary is not None else self.confident

    @property
    def confident_rate(self):
        if self.summary is not None:
            return self.summary['confidentRate']
        return self.confident / self.positions if self.positions else None

    @property
    def scored(self):
        return self.summary['positions'] if self.summary is not None else self.positions

    @property
    def progress(self):
        """(done, total) over scored positions and outcome cases; total 0 = not started."""
        total = (self.total or 0) + self.cases_total
        return min(self.positions + self.cases, total), total


class RunState:
    """Everything the TUI shows, built from events in order (apply)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.events = []
        self.start = None
        self.quants, self.backends, self.presets = [], [], []
        self.preset_limits = {}
        self.rows = {}
        self.order = []
        self.tokens = {}          # row key -> {prompt: {index: position event}}
        self.labels = {}          # prompt -> label
        self.last_prompt = {}     # row key -> prompt of its latest position
        self.flips = {}           # row key -> [position events with a flip]
        self.cases = {}           # row key -> [case events]
        self.generations = {}     # row key -> [generation events]
        self.judgements = {}      # row key -> {(kind, ident): judgement event}
        self.performance = {}     # row key -> performance event (role 'quant')
        self.reference_perf = {}  # backend -> reference performance event
        self.stage = None         # latest stage event
        self.verdict = None
        self.noise_floor = None   # floor block of a measured noise floor, when given
        self.error = None
        self.t = 0.0
        self.structure = 0        # bumped when rows or columns change
        self._unc_cache = {}      # only positions and the effective floor affect intervals
        self._checks_cache = {}   # row key -> (stamp, checks_for result)

    # ------------------------------------------------------------ properties
    @property
    def finished(self):
        return self.verdict is not None or self.error is not None

    @property
    def exit_code(self):
        """Exit code `run` returned: the verdict's, 2 after an error or without a verdict."""
        if self.verdict is not None:
            return self.verdict['exitCode']
        return EXIT_USAGE

    @property
    def thresholds(self):
        return (self.start or {}).get('thresholds') or {}

    @property
    def provenance(self):
        return (self.start or {}).get('provenance') or {}

    @property
    def gated(self):
        return bool(self.verdict and self.verdict['gated'])

    @property
    def has_generations(self):
        """True once any generation event arrived."""
        return any(self.generations.values())

    @property
    def has_judgements(self):
        """True once any judgement event arrived."""
        return any(self.judgements.values())

    def model_name(self):
        models = (self.start or {}).get('models') or {}
        ref = models.get((self.start or {}).get('reference') or 'BF16') or {}
        path = Path(str(ref.get('path') or 'model'))
        if path.parent.name == 'snapshots' and path.parent.parent.name.startswith('models--'):
            return path.parent.parent.name.split('--')[-1]
        stem = path.stem if path.suffix.lower() == '.gguf' else path.name
        for suffix in ('-BF16', '-bf16', '.BF16', '_BF16'):
            if stem.endswith(suffix):
                return stem[:-len(suffix)]
        return stem

    def model_bytes(self, name):
        info = ((self.start or {}).get('models') or {}).get(name)
        return info.get('bytes') if isinstance(info, dict) else None

    def preset_limit(self, preset):
        reg = self.thresholds.get('maxOutcomeRegressions') or {}
        presets = reg.get('presets') or {}
        return presets.get(preset, reg.get('default'))

    # ------------------------------------------------------------------ rows
    def _row(self, quant, backend):
        key = (quant, backend)
        row = self.rows.get(key)
        if row is None:
            if quant not in self.quants:
                self.quants.append(quant)
            if backend not in self.backends:
                self.backends.append(backend)
            row = self.rows[key] = Row(quant, backend, self._cases_total())
            self.order = [(q, b) for q in self.quants for b in self.backends if (q, b) in self.rows]
            self.structure += 1
        return row

    def _cases_total(self):
        return sum(int(w.get('cases') or 0) for w in self.provenance.get('workloads') or []
                   if isinstance(w, dict))

    def _preset(self, name):
        if name not in self.presets:
            self.presets.append(name)
            self.structure += 1

    # ----------------------------------------------------------------- apply
    def apply(self, ev):
        """Fold one event in -> the row key it changed (or None)."""
        kind = ev['type']
        self.events.append(ev)
        self.t = ev['t']
        if kind != 'run_start' and self.start is None and kind != 'error':
            raise EventError(f"{kind} event before run_start")
        handler = getattr(self, '_on_' + kind, None)
        if handler is None:
            raise EventError(f'unknown event type {kind!r}')
        return handler(ev)

    def _on_run_start(self, ev):
        if self.start is not None:
            raise EventError('second run_start')
        self.start = ev
        for w in self.provenance.get('workloads') or []:
            if isinstance(w, dict) and w.get('file'):
                self._preset(preset_name(w['file']))
        for q in ev['quants']:
            for b in ev['backends']:
                self._row(q, b)
        self.structure += 1
        return None

    def _on_stage(self, ev):
        self.stage = ev
        if ev['stage'] == 'refpack' or ev['quant'] is None:
            return None
        key = (ev['quant'], ev['backend'])
        if ev['stage'] == 'outcomes' and key not in self.rows:
            return None                     # the BF16 reference generation
        row = self._row(*key)
        if ev['stage'] == 'score':
            if ev['status'] == 'start':
                row.total = ev['total']
                row.stage = 'scoring'
            elif ev['status'] == 'done':
                row.stage = 'scored'
        elif ev['stage'] in ('generation', 'outcomes', 'judge'):
            row.stage = ev['stage']
        return key

    def _on_position(self, ev):
        key = (ev['quant'], ev['backend'])
        row = self._row(*key)
        self._unc_cache.pop(key, None)
        self._checks_cache.pop(key, None)
        row.positions += 1
        if ev['flip'] is None:
            row.agree += 1
        elif ev['flip'] == 'near_tie':
            row.near += 1
            self.flips.setdefault(key, []).append(ev)
        else:
            row.confident += 1
            self.flips.setdefault(key, []).append(ev)
        if ev['kld'] is None:
            row.kld_inf = True
        else:
            row.kld_sum += ev['kld']
            row.kld_n += 1
        self.tokens.setdefault(key, {}).setdefault(ev['prompt'], {})[ev['index']] = ev
        self.labels[ev['prompt']] = ev['label']
        self.last_prompt[key] = ev['prompt']
        return key

    def _on_prompt_done(self, ev):
        self.labels[ev['prompt']] = ev['label']
        return (ev['quant'], ev['backend'])

    def _on_quant_summary(self, ev):
        key = (ev['quant'], ev['backend'])
        self._row(*key).summary = ev
        self._checks_cache.pop(key, None)
        return key

    def _on_generation(self, ev):
        key = (ev['quant'], ev['backend'])
        self._row(*key)
        self.labels[ev['prompt']] = ev['label']
        self.generations.setdefault(key, []).append(ev)
        return key

    def _on_judgement(self, ev):
        key = (ev['quant'], ev['backend'])
        self._row(*key)
        if ev['kind'] == 'prompt':
            ident = ev['prompt']
            if ev['id'] is not None:
                self.labels.setdefault(ev['prompt'], ev['id'])
        else:
            ident = (ev['preset'], ev['id'])
            if ev['preset'] is not None:
                self._preset(ev['preset'])
        self.judgements.setdefault(key, {})[(ev['kind'], ident)] = ev
        self._checks_cache.pop(key, None)
        return key

    def _on_performance(self, ev):
        if ev['role'] == 'reference':
            self.reference_perf[ev['backend']] = ev
            return None
        key = (ev['quant'], ev['backend'])
        self._row(*key)
        self.performance[key] = ev
        return key

    def _on_case(self, ev):
        key = (ev['quant'], ev['backend'])
        row = self._row(*key)
        self._preset(ev['preset'])
        row.cases += 1
        row.preset_cases[ev['preset']] = row.preset_cases.get(ev['preset'], 0) + 1
        row.regressions.setdefault(ev['preset'], 0)
        if ev['class'] == 'regression':
            row.regressions[ev['preset']] += 1
        self.cases.setdefault(key, []).append(ev)
        self._checks_cache.pop(key, None)
        return key

    def _on_verdict(self, ev):
        self.verdict = ev
        self._checks_cache.clear()
        multi = ev['backends'] is not None
        for (q, b), row in self.rows.items():
            row.stage = 'done'
            if not ev['gated']:
                continue
            res = ev['quants'].get(q)
            if res is None:
                continue
            if multi:
                row.failures = [f for f in res['failures'] if f.get('backend') == b]
                row.passed = not row.failures
            else:
                row.failures = list(res['failures'])
                row.passed = bool(res['passed'])
        return None

    def _on_error(self, ev):
        self.error = ev
        return None

    # --------------------------------------------------------------- queries
    def positions_of(self, key, prompt):
        """Position events of one row and prompt, in index order."""
        by_index = self.tokens.get(key, {}).get(prompt, {})
        return [by_index[i] for i in sorted(by_index)]

    def prompts_of(self, key):
        return sorted(self.tokens.get(key, {}))

    def flips_for(self, key, kind='all'):
        """Flips of a row, confident first, then by reference margin (largest first)."""
        if kind not in FILTERS:
            raise ValueError(f'unknown flip filter {kind!r}')
        items = [f for f in self.flips.get(key, []) if kind == 'all' or f['flip'] == kind]
        return sorted(items, key=lambda f: (f['flip'] != 'confident', -f['refMargin'],
                                            f['prompt'], f['index']))

    def generations_for(self, key):
        """Generation events of one row ordered by prompt -> list of dicts with
        prompt, label, promptText, refText, quantText, firstDivergence, truncated."""
        return [{'prompt': g['prompt'], 'label': g['label'], 'promptText': g['promptText'],
                 'refText': g['refText'], 'quantText': g['quantText'],
                 'firstDivergence': g['firstDivergence'], 'truncated': g['truncated']}
                for g in sorted(self.generations.get(key, []), key=lambda g: g['prompt'])]

    def cases_for(self, key, kind='all'):
        """Outcome cases of a row, regressions first; within a class, cases whose
        generation diverged from the reference come before identical ones."""
        if kind not in CASE_FILTERS:
            raise ValueError(f'unknown case filter {kind!r}')
        items = [c for c in self.cases.get(key, []) if kind == 'all' or c['class'] == 'regression']
        presets = {p: i for i, p in enumerate(self.presets)}
        return sorted(items, key=lambda c: (CLASS_ORDER[c['class']], c['firstDivergence'] is None,
                                            presets.get(c['preset'], 99)))

    def judgement_for(self, key, kind, ident):
        """Judgement of one quant answer -> {texts, classes, flags, summary, truncated}
        or None. kind 'prompt': ident is the prompt index; kind 'case': ident is
        (preset, id)."""
        if kind == 'prompt':
            ident = ident
        elif kind == 'case':
            ident = tuple(ident) if isinstance(ident, (tuple, list)) else ident
        else:
            raise ValueError(f'unknown judgement kind {kind!r}')
        ev = self.judgements.get(key, {}).get((kind, ident))
        if ev is None:
            return None
        return {'texts': ev['texts'], 'classes': ev['classes'], 'flags': ev['flags'],
                'summary': ev['summary'], 'truncated': ev['truncated']}

    def judgement_summary(self, key, *, prompts_only=False):
        """Aggregate a row's judgement events, optionally limiting to fidelity prompts."""
        items = [ev for ev in self.judgements.get(key, {}).values()
                 if not prompts_only or ev['kind'] == 'prompt']
        if not items:
            return None
        tokens = sum(e['summary']['tokens'] for e in items)
        if tokens <= 0:
            return None
        implausible = sum(e['summary']['implausible'] for e in items)
        unusual = sum(e['summary']['unusual'] for e in items)
        acceptance = sum(e['summary']['acceptance'] * e['summary']['tokens']
                         for e in items) / tokens
        return {'tokens': tokens, 'implausible': implausible, 'unusual': unusual,
                'implausibleRate': implausible / tokens, 'acceptance': acceptance}

    def performance_for(self, key):
        """Decode speed and peak memory of one quant row -> event dict or None."""
        return self.performance.get(tuple(key))

    # ------------------------------------------------------------ uncertainty
    def prompt_stats(self, key):
        """Per-prompt bootstrap inputs of one row from its streamed positions:
        [{'positions', 'meanKld', 'confident', 'margins'}] (empty before scoring)."""
        prompts = self.tokens.get(tuple(key)) or {}
        stats = []
        for pi in sorted(prompts):
            ps = [prompts[pi][i] for i in sorted(prompts[pi])]
            if not ps:
                continue
            klds = [p.get('kld') for p in ps]
            mean_kld = None if any(k is None for k in klds) else sum(klds) / len(klds)
            conf = [p for p in ps if p.get('flip') == metrics.CONFIDENT]
            stats.append({'prompt': pi, 'positions': len(ps), 'meanKld': mean_kld,
                          'confident': len(conf),
                          'margins': [float(p.get('refMargin') or 0.0) for p in conf]})
        return stats

    @staticmethod
    def _effective_floor(floor, thr):
        """(kld_floor, flip_margin_floor) of a measured noise floor, else (None, None)."""
        if floor is None or floor.get('kldMeanMax') is None:
            return None, None
        return (float(floor['kldMeanMax']),
                max(float(thr.get('marginThreshold') or 0.0),
                    float(floor.get('flipMaxMargin') or 0.0)))

    @staticmethod
    def _threshold_stamp(thr):
        reg = thr.get('maxOutcomeRegressions') or {}
        return (thr.get('maxKld'), thr.get('maxConfidentFlipRate'), thr.get('maxImplausibleRate'),
                thr.get('requireTemplateMatch'), thr.get('gate'), thr.get('marginThreshold'),
                reg.get('default'), tuple(sorted((reg.get('presets') or {}).items())))

    def uncertainty_for(self, key):
        """95% prompt-bootstrap intervals for a row's gated mean KLD and confident
        flip rate, from its position events; None while nothing is scored. Cached
        per row until its positions or the effective threshold/floor change."""
        key = tuple(key)
        floor = self.noise_floor if isinstance(self.noise_floor, dict) else None
        kld_floor, margin_floor = self._effective_floor(floor, self.thresholds or {})
        stamp = (kld_floor, margin_floor)
        cached = self._unc_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        stats = self.prompt_stats(key)
        result = (metrics.prompt_uncertainty(stats, kld_floor=kld_floor or 0.0,
                                             flip_margin_floor=margin_floor)
                  if stats else None)
        self._unc_cache[key] = (stamp, result)
        return result

    def _outcome_checks(self, key, row, thr):
        """Outcome confidence checks per preset from the case events: a strict
        gate judges net regressions, the default gate raw regressions. A preset
        the verdict failed without case events is borderline (evidence missing)."""
        strict = thr.get('gate') == 'strict'
        counts = {}
        for c in self.cases.get(key, []):
            pair = counts.setdefault(c['preset'], [0, 0])
            if c['class'] == 'regression':
                pair[0] += 1
            elif c['class'] == 'improvement':
                pair[1] += 1
        failed = [f.get('preset') for f in row.failures
                  if f.get('metric') == 'outcome_regressions']
        checks, covered = [], set()
        for preset in dict.fromkeys(list(counts) + failed):
            limit = self.preset_limit(preset)
            if preset in counts:
                if limit is None:
                    continue                         # not gated: no check
                regs, imps = counts[preset]
                value = regs - imps if strict else regs
                p_value = metrics.mcnemar_exact_p(regs, imps)
                checks.append({'metric': 'outcome_regressions', 'preset': preset, 'value': value,
                               'threshold': limit,
                               'confidence': metrics.outcome_confidence(value, limit, p_value),
                               'mcnemarPValue': p_value})
            else:
                checks.append({'metric': 'outcome_regressions', 'preset': preset, 'value': None,
                               'threshold': limit, 'confidence': metrics.BORDERLINE})
            covered.add(preset)
        return checks, covered

    @staticmethod
    def _failed(row, metric):
        return any(f.get('metric') == metric for f in row.failures)

    def checks_for(self, key):
        """Per-check confidence labels of one row from its positions, outcome cases,
        judgements and the thresholds -> [{'metric', 'value', 'threshold', 'confidence',
        'ci', ...}] or None while the row is pending. Cached per row until its data
        or the effective thresholds/floor change."""
        key = tuple(key)
        row = self.rows.get(key)
        if row is None or row.passed is None:
            return None
        thr = self.thresholds or {}
        floor = self.noise_floor if isinstance(self.noise_floor, dict) else None
        kld_floor, margin_floor = self._effective_floor(floor, thr)
        stamp = (kld_floor, margin_floor, self._threshold_stamp(thr), row.passed)
        cached = self._checks_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return [dict(c) for c in cached[1]]
        checks = self._compute_checks(key, row, thr, kld_floor, margin_floor)
        self._checks_cache[key] = (stamp, checks)
        return [dict(c) for c in checks]

    def _compute_checks(self, key, row, thr, kld_floor, margin_floor):
        measured = kld_floor is not None
        unc = self.uncertainty_for(key) or {}
        checks, covered = [], set()
        if thr.get('maxKld') is not None:
            kld = row.mean_kld
            value = max(0.0, float(kld) - kld_floor) if measured and kld is not None else kld
            ci = unc.get('kldCi')
            checks.append({'metric': 'kld_above_floor' if measured else 'kld', 'value': value,
                           'threshold': thr['maxKld'],
                           'confidence': metrics.check_confidence(value, thr['maxKld'], ci), 'ci': ci})
            covered.update(('kld', 'kld_above_floor'))
        if thr.get('maxConfidentFlipRate') is not None:
            if measured:
                flips = self.flips_for(key, 'confident')
                above = sum(1 for f in flips if float(f.get('refMargin') or 0.0) > margin_floor)
                scored = row.scored
                value = (above / scored) if scored else None
            else:
                value = row.confident_rate
            ci = unc.get('confidentFlipRateCi')
            checks.append({'metric': 'confident_flip_rate_above_floor' if measured
                           else 'confident_flip_rate', 'value': value,
                           'threshold': thr['maxConfidentFlipRate'],
                           'confidence': metrics.check_confidence(value, thr['maxConfidentFlipRate'], ci),
                           'ci': ci})
            covered.update(('confident_flip_rate', 'confident_flip_rate_above_floor'))
        outcome, covered_outcomes = self._outcome_checks(key, row, thr)
        checks.extend(outcome)
        max_impl = thr.get('maxImplausibleRate')
        if max_impl is not None:
            # The report gates fidelity prompts only, not the separately judged cases.
            judge = self.judgement_summary(key, prompts_only=True)
            rate = judge.get('implausibleRate') if judge else None
            if rate is None:
                # no judgement events: a failure is a clear fail, a pass is unevidenced
                conf = (metrics.CLEAR_FAIL if self._failed(row, 'implausible_rate')
                        else metrics.BORDERLINE)
            else:
                conf = metrics.CLEAR_FAIL if rate > max_impl else metrics.CLEAR_PASS
            checks.append({'metric': 'implausible_rate', 'value': rate, 'threshold': max_impl,
                           'confidence': conf})
            covered.add('implausible_rate')
        # any gate failure without a derived check above (e.g. a chat template
        # mismatch) must still rule out a clear pass
        for f in row.failures:
            metric = f.get('metric')
            if metric == 'outcome_regressions':
                if f.get('preset') in covered_outcomes:
                    continue
            elif metric in covered:
                continue
            label = f.get('confidence')
            checks.append({'metric': metric, 'value': f.get('value'), 'threshold': f.get('threshold'),
                           'confidence': label if label in metrics.CONFIDENCE_ORDER
                           else metrics.CLEAR_FAIL})
            if metric == 'outcome_regressions':
                covered_outcomes.add(f.get('preset'))
            else:
                covered.add(metric)
        if row.passed is False and metrics.worst_confidence(c['confidence'] for c in checks) in (
                None, metrics.CLEAR_PASS):
            checks.append({'metric': 'gate', 'value': None, 'threshold': None,
                           'confidence': metrics.CLEAR_FAIL})
        return checks

    def confidence_for(self, key):
        """Worst confidence label of a row's checks, or None."""
        checks = self.checks_for(key)
        if not checks:
            return None
        return metrics.worst_confidence(c['confidence'] for c in checks)

    def reference_performance(self, backend):
        """Decode speed and peak memory of the reference on `backend` -> dict or None."""
        return self.reference_perf.get(backend)

    def context_of(self, pos, limit=240):
        """Reference continuation before a position (same row and prompt)."""
        key = (pos['quant'], pos['backend'])
        parts = [token_text(p) or '' for p in self.positions_of(key, pos['prompt'])
                 if p['index'] < pos['index']]
        text = ''.join(parts)
        return text if len(text) <= limit else '…' + text[-limit:]

    def smallest_bytes(self):
        name = (self.verdict or {}).get('smallestQuant')
        return self.model_bytes(name) if name else None

    def devices(self, floor=None):
        """Backend comparison from the position and case events -> dict, or None
        with a single backend. `floor` is a noise floor's `floor` block."""
        if len(self.backends) < 2:
            return None
        primary = self.backends[0]
        others = self.backends[1:]
        out = {'primary': primary, 'others': others, 'floor': floor, 'reference': {}, 'quants': []}
        for b in others:
            ref = {'positions': 0, 'common': 0, 'prompts': 0, 'identical': 0}
            for q in self.quants:
                pa, pb = self.tokens.get((q, primary)), self.tokens.get((q, b))
                if not pa or not pb:
                    continue
                for prompt in sorted(pa):
                    la, lb = pa[prompt], pb.get(prompt, {})
                    n = len(la)
                    common = 0
                    for i in sorted(la):
                        if i in lb and lb[i]['token'] == la[i]['token']:
                            common += 1
                        else:
                            break
                    ref['positions'] += n
                    ref['common'] += common
                    ref['prompts'] += 1
                    ref['identical'] += common == n and len(lb) == n
                break                       # forced tokens are the same for every quant
            out['reference'][b] = ref
        for q in self.quants:
            for b in others:
                out['quants'].append(self._compare(q, primary, b, floor))
        return out

    def _compare(self, quant, a, b, floor):
        ra, rb = self.rows.get((quant, a)), self.rows.get((quant, b))
        pa, pb = self.tokens.get((quant, a), {}), self.tokens.get((quant, b), {})
        comparable = same_top = same_flip = 0
        disagree = []
        for prompt in sorted(pa):
            la, lb = pa[prompt], pb.get(prompt, {})
            for i in sorted(la):
                ea, eb = la[i], lb.get(i)
                if eb is None:
                    break
                comparable += 1                 # same context: tokens before i agree
                same_flip += ea['flip'] == eb['flip']
                if ea['quantToken'] == eb['quantToken']:
                    same_top += 1
                else:
                    margin = quant_margin(ea)
                    within = None
                    if floor is not None and margin is not None:
                        within = margin <= floor['flipMaxMargin']
                    disagree.append({'prompt': prompt, 'label': ea['label'], 'index': i,
                                     'refText': token_text(ea), 'a': ea['quantText'],
                                     'b': eb['quantText'], 'margin': margin, 'withinFloor': within,
                                     'flipA': ea['flip'], 'flipB': eb['flip']})
                if ea['token'] != eb['token']:
                    break                       # contexts differ from the next position on
        kld_a = ra.mean_kld if ra else None
        kld_b = rb.mean_kld if rb else None
        delta = abs(kld_a - kld_b) if kld_a is not None and kld_b is not None else None
        ca = {(c['preset'], c['id']): c['class'] for c in self.cases.get((quant, a), [])}
        cb = {(c['preset'], c['id']): c['class'] for c in self.cases.get((quant, b), [])}
        same_class = sum(1 for k, v in ca.items() if cb.get(k) == v)
        above = None
        kld_within = None
        if floor is not None:
            above = sum(1 for d in disagree if d['withinFloor'] is False)
            if delta is not None:
                kld_within = delta <= floor['kldMeanMax']
        return {'quant': quant, 'a': a, 'b': b,
                'kld': {a: kld_a, b: kld_b}, 'deltaKld': delta, 'kldWithinFloor': kld_within,
                'top1': {a: ra.agreement if ra else None, b: rb.agreement if rb else None},
                'flips': {a: (ra.near_tie, ra.confident_flips) if ra else None,
                          b: (rb.near_tie, rb.confident_flips) if rb else None},
                'regressions': {a: sum(ra.regressions.values()) if ra else None,
                                b: sum(rb.regressions.values()) if rb else None},
                'passed': {a: ra.passed if ra else None, b: rb.passed if rb else None},
                'comparable': comparable, 'sameTop1': same_top, 'sameFlip': same_flip,
                'disagreements': disagree, 'aboveFloor': above,
                'cases': len(ca), 'sameClass': same_class}

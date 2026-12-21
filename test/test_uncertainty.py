"""Uncertainty in the verdict: prompt bootstrap, exact McNemar, strict gate."""
import copy
import json
import math
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

import test_cli as tc  # noqa: E402
from quantcheck import config, metrics, report, summary  # noqa: E402
from quantcheck.tui import render as R  # noqa: E402
from quantcheck.tui import state as tstate  # noqa: E402


def fidelity_with_prompts(quants):
    """tc._fidelity + perPrompt data: quants[name] = (kld, conf, near, bytes, prompts)
    where prompts = [(positions, meanKld, confident, margins)]."""
    fid = tc._fidelity({k: ((v[0], v[1], v[2]), v[3]) for k, v in quants.items()})
    for name, info in quants.items():
        m = fid["variants"][0]["quants"][name]["metrics"]
        prompts = info[4] if len(info) > 4 else None
        if prompts is not None:
            m["perPrompt"] = [
                {"prompt": i, "label": f"p{i}", "positions": p[0], "meanKld": p[1],
                 "flips": {"total": p[2], "nearTie": 0, "confident": p[2]},
                 "top1Agreement": {"agree": p[0] - p[2], "total": p[0], "rate": 1 - p[2] / p[0]}}
                for i, p in enumerate(prompts)]
            examples = []
            for i, p in enumerate(prompts):
                for j, margin in enumerate(p[3] if len(p) > 3 else []):
                    examples.append({"prompt": i, "pos": j, "refToken": 3, "quantToken": 4,
                                     "refTokenLabel": 3, "refMargin": margin,
                                     "class": "confident"})
            m["flipExamples"] = examples
    return fid


def outcomes_with(quants, regressions, improvements=None):
    out = tc._outcomes(quants, regressions)
    for name, n in (improvements or {}).items():
        oc = out["presets"][0]["quants"][name]["summary"]["outcomes"]
        oc["improvement"] = n
        oc["unchanged_fail"] = 0
        oc["unchanged_pass"] = 10 - oc["regression"] - n
    return out


class TestBootstrap(unittest.TestCase):
    def test_deterministic_and_contains_the_mean(self):
        values = [0.01, 0.02, 0.015, 0.03, 0.005]
        weights = [10, 10, 10, 10, 10]
        a = metrics.bootstrap_mean_ci(values, weights)
        b = metrics.bootstrap_mean_ci(values, weights)
        self.assertEqual(a, b)
        self.assertEqual(a["low"], metrics.bootstrap_mean_ci(values, weights, seed=metrics.BOOTSTRAP_SEED)["low"])
        mean = sum(v * w for v, w in zip(values, weights)) / sum(weights)
        self.assertLessEqual(a["low"], mean + 1e-12)
        self.assertGreaterEqual(a["high"], mean - 1e-12)
        self.assertEqual(metrics.bootstrap_mean_ci([], []), None)

    def test_resamples_prompts_not_positions(self):
        # prompt A: 100 positions all at 0.10; prompt B: 1 position at 0.0. A position
        # bootstrap would give a narrow interval around 0.099; resampling the two
        # prompts gives mass at 0.10, 0.099 and 0.0, so the lower bound reaches 0.
        ci = metrics.bootstrap_mean_ci([0.10, 0.0], [100, 1], seed=7)
        self.assertEqual(ci["low"], 0.0)
        self.assertGreater(ci["high"], 0.09)

    def test_floor_clamps_at_zero(self):
        ci = metrics.bootstrap_mean_ci([0.004, 0.006], [10, 10], floor=0.005, seed=1)
        self.assertEqual(ci["low"], 0.0)
        self.assertAlmostEqual(ci["high"], 0.001, places=12)

    def test_invalid_input_fails_closed(self):
        with self.assertRaises(ValueError):
            metrics.bootstrap_mean_ci([0.1], [1, 2])
        with self.assertRaises(ValueError):
            metrics.bootstrap_mean_ci([0.1], [0])
        with self.assertRaises(ValueError):
            metrics.bootstrap_mean_ci([float("nan")], [1])
        with self.assertRaises(ValueError):
            metrics.bootstrap_mean_ci([0.1], [1], resamples=0)

    def test_prompt_uncertainty_with_floor_and_margins(self):
        stats = [{"positions": 10, "meanKld": 0.01, "confident": 1, "margins": [1.0]},
                 {"positions": 10, "meanKld": 0.02, "confident": 1, "margins": [0.1]}]
        raw = metrics.prompt_uncertainty(stats)
        self.assertIsNotNone(raw["kldCi"])
        self.assertIsNotNone(raw["confidentFlipRateCi"])
        self.assertEqual(raw["resamples"], 2000)
        self.assertEqual(raw["unit"], "prompt")
        floored = metrics.prompt_uncertainty(stats, kld_floor=0.005, flip_margin_floor=0.693)
        # only the margin 1.0 flip is above the floor: rate 0.1 or 0.0 per prompt
        self.assertGreaterEqual(floored["confidentFlipRateCi"]["high"], 0.05)
        self.assertLessEqual(floored["confidentFlipRateCi"]["high"], 0.1 + 1e-12)
        self.assertGreaterEqual(floored["kldCi"]["low"], 0.0)
        missing = metrics.prompt_uncertainty([{"positions": 10, "meanKld": None, "confident": 0,
                                               "margins": []}])
        self.assertIsNone(missing["kldCi"])
        self.assertIsNotNone(missing["confidentFlipRateCi"])
        # margins inconsistent with the confident count -> above-floor CI withheld
        bad = metrics.prompt_uncertainty([{"positions": 10, "meanKld": 0.01, "confident": 2,
                                           "margins": [1.0]}], flip_margin_floor=0.693)
        self.assertIsNone(bad["confidentFlipRateCi"])
        self.assertIsNone(metrics.prompt_uncertainty([])["kldCi"])


class TestMcNemarAndLabels(unittest.TestCase):
    def test_exact_one_sided_mcnemar(self):
        self.assertEqual(metrics.mcnemar_exact_p(0, 0), 1.0)
        self.assertEqual(metrics.mcnemar_exact_p(0, 5), 1.0)
        self.assertAlmostEqual(metrics.mcnemar_exact_p(5, 0), 1 / 32, places=15)
        self.assertAlmostEqual(metrics.mcnemar_exact_p(3, 3), 42 / 64, places=15)
        self.assertAlmostEqual(metrics.mcnemar_exact_p(8, 1), 10 / 512, places=15)
        self.assertAlmostEqual(metrics.mcnemar_exact_p(1, 3), 15 / 16, places=15)
        with self.assertRaises(ValueError):
            metrics.mcnemar_exact_p(-1, 0)

    def test_check_confidence_labels(self):
        below = {"low": 0.001, "high": 0.004}
        above = {"low": 0.03, "high": 0.04}
        straddle = {"low": 0.015, "high": 0.025}
        self.assertEqual(metrics.check_confidence(0.002, 0.005, below), metrics.CLEAR_PASS)
        self.assertEqual(metrics.check_confidence(0.035, 0.005, above), metrics.CLEAR_FAIL)
        self.assertEqual(metrics.check_confidence(0.02, 0.02, straddle), metrics.BORDERLINE)
        self.assertEqual(metrics.check_confidence(0.001, 0.005, None), metrics.BORDERLINE)
        # boundary: the upper bound must be strictly under the threshold
        self.assertEqual(metrics.check_confidence(0.005, 0.005, {"low": 0.004, "high": 0.005}),
                         metrics.BORDERLINE)
        self.assertEqual(metrics.worst_confidence(["clear pass", "borderline"]), "borderline")
        self.assertEqual(metrics.worst_confidence(["borderline", "clear fail", "clear pass"]), "clear fail")
        self.assertIsNone(metrics.worst_confidence([]))

    def test_outcome_confidence_labels(self):
        self.assertEqual(metrics.outcome_confidence(5, 2, 1.0), metrics.CLEAR_FAIL)
        self.assertEqual(metrics.outcome_confidence(0, 2, 1.0), metrics.CLEAR_PASS)
        self.assertEqual(metrics.outcome_confidence(7, 7, 0.0195), metrics.BORDERLINE)
        self.assertEqual(metrics.outcome_confidence(7, 7, 0.109), metrics.CLEAR_PASS)


class TestReportUncertainty(unittest.TestCase):
    def setUp(self):
        self.default = config.parse_config({"max_kld": 0.02, "max_confident_flip_rate": 0.005,
                                            "max_outcome_regressions": 2}, "t.toml")
        self.strict = config.parse_config({"max_kld": 0.02, "max_confident_flip_rate": 0.005,
                                           "max_outcome_regressions": 2, "gate": "strict"}, "t.toml")

    def test_borderline_kld_passes_default_and_fails_strict(self):
        quants = {"Q8_0": (0.015, 0, 0, 2000, [(50, 0.001, 0, []), (50, 0.029, 0, [])])}
        fid = fidelity_with_prompts(quants)
        out = outcomes_with(quants, {})
        rep = report.build_report(fid, out, self.default)
        q = rep["fidelity"]["perQuant"][0]
        ci = q["uncertainty"]["kldCi"]
        self.assertLess(ci["low"], 0.02)
        self.assertGreater(ci["high"], 0.02)
        self.assertEqual(q["uncertainty"]["resamples"], 2000)
        labels = {c["metric"]: c["confidence"] for c in q["checks"]}
        self.assertEqual(labels, {"kld": "borderline", "confident_flip_rate": "clear pass"})
        self.assertTrue(rep["verdict"]["passed"])                 # default gate: point value 0.015 <= 0.02
        self.assertEqual(rep["verdict"]["gate"], "default")
        self.assertEqual(q["checks"][0]["ci"], ci)
        # strict: every check must be a clear pass
        strict_rep = report.build_report(fid, out, self.strict)
        sq = strict_rep["fidelity"]["perQuant"][0]
        self.assertFalse(sq["passed"])
        self.assertFalse(strict_rep["verdict"]["passed"])
        self.assertEqual(strict_rep["verdict"]["gate"], "strict")
        fail = strict_rep["verdict"]["failures"][0]
        self.assertEqual((fail["metric"], fail["confidence"], fail["value"], fail["threshold"]),
                         ("kld", "borderline", 0.015, 0.02))
        self.assertEqual(fail["ci"], ci)
        html = report.report_with_html(strict_rep)
        self.assertIn("strict gate", html)
        self.assertIn("borderline", html)
        self.assertIn("95% CI", html)

    def test_partial_and_inconsistent_prompt_evidence_never_clears_strict(self):
        quants = {"Q8_0": (0.015, 0, 0, 2000, [(50, 0.001, 0, []), (50, 0.029, 0, [])])}
        for problem in ("missing", "duplicate", "variant", "mean", "flips"):
            with self.subTest(problem=problem):
                fid = fidelity_with_prompts(quants)
                variant = fid["variants"][0]
                prompts = variant["quants"]["Q8_0"]["metrics"]["perPrompt"]
                if problem == "missing":
                    prompts.pop()
                elif problem == "duplicate":
                    prompts[1]["prompt"] = prompts[0]["prompt"]
                elif problem == "variant":
                    fid["variants"].append(copy.deepcopy(variant))
                    del variant["quants"]["Q8_0"]["metrics"]["perPrompt"]
                elif problem == "mean":
                    prompts[1]["meanKld"] = 0.001
                else:
                    prompts[1]["flips"]["confident"] = 1
                rep = report.build_report(fid, outcomes_with(quants, {}), self.strict)
                unc = rep["fidelity"]["perQuant"][0]["uncertainty"]
                self.assertEqual(unc["kldCi"] is None, problem != "flips")
                self.assertEqual(unc["confidentFlipRateCi"] is None, problem != "mean")
                self.assertFalse(rep["verdict"]["passed"])

    def test_html_fidelity_columns_and_strict_failure_reasons(self):
        quants = {"Q8_0": (0.015, 0, 0, 2000, [(50, 0.001, 0, []), (50, 0.029, 0, [])])}
        for floor in (None, NOISE_DOC):
            rep = report.build_report(fidelity_with_prompts(quants), outcomes_with(quants, {}),
                                      self.strict, noise_floor=floor)
            html = report.report_with_html(rep)
            table = html.split("<h2>Fidelity per quant</h2>")[1].split("</table>")[0]
            headers = re.findall(r"<th>(.*?)</th>", table)
            values = re.findall(r"<td[^>]*>(.*?)</td>", table)
            self.assertEqual(len(headers), len(values))
            self.assertEqual(headers[headers.index("top-1") - 1], "KLD 95% CI")
            self.assertEqual(values[headers.index("top-1")], "100/100")
            self.assertEqual(values[headers.index("confidence")], "borderline")
            self.assertIn("borderline: 95% CI", html)
            self.assertNotIn("&gt; 0.02", html)

    def test_strict_passes_when_every_check_is_clear(self):
        quants = {"Q8_0": (0.001, 0, 0, 2000, [(25, 0.001, 0, []), (25, 0.001, 0, []),
                                              (25, 0.001, 0, []), (25, 0.001, 0, [])])}
        rep = report.build_report(fidelity_with_prompts(quants), outcomes_with(quants, {}), self.strict)
        q = rep["fidelity"]["perQuant"][0]
        self.assertTrue(q["passed"])
        self.assertEqual({c["confidence"] for c in q["checks"]}, {"clear pass"})
        self.assertEqual(rep["verdict"]["smallestQuant"], "Q8_0")
        self.assertEqual(rep["verdict"]["passingQuants"], ["Q8_0"])
        row = rep["outcomes"]["presets"][0]["perQuant"][0]
        self.assertEqual((row["regression"], row["improvement"], row["netRegression"]), (0, 0, 0))
        self.assertEqual(row["mcnemarPValue"], 1.0)
        self.assertEqual(row["confidence"], "clear pass")

    def test_outcome_rows_carry_net_regressions_and_mcnemar(self):
        quants = {"Q8_0": (0.001, 0, 0, 2000, [(100, 0.001, 0, [])]),
                  "Q4_K_M": (0.001, 0, 0, 1000, [(100, 0.001, 0, [])])}
        out = outcomes_with(quants, {"Q4_K_M": 5}, {"Q4_K_M": 5})
        rep = report.build_report(fidelity_with_prompts(quants), out, self.default)
        rows = {r["quant"]: r for r in rep["outcomes"]["presets"][0]["perQuant"]}
        row = rows["Q4_K_M"]
        self.assertEqual((row["regression"], row["improvement"], row["netRegression"]), (5, 5, 0))
        self.assertAlmostEqual(row["mcnemarPValue"], metrics.mcnemar_exact_p(5, 5), places=15)
        self.assertEqual(row["confidence"], "clear fail")         # default check value is regressions
        self.assertFalse(row["passed"])                           # default gate: 5 regressions > 2
        self.assertEqual(rep["verdict"]["passingQuants"], ["Q8_0"])
        # strict gate judges outcomes on net regressions: 5 - 5 = 0 <= 2, p = 0.62
        strict_rep = report.build_report(fidelity_with_prompts(quants), out, self.strict)
        srows = {r["quant"]: r for r in strict_rep["outcomes"]["presets"][0]["perQuant"]}
        self.assertTrue(srows["Q4_K_M"]["passed"])
        self.assertEqual(strict_rep["verdict"]["passingQuants"], ["Q8_0", "Q4_K_M"])
        # a significant excess of regressions over improvements stays borderline in strict mode
        out2 = outcomes_with(quants, {"Q4_K_M": 8}, {"Q4_K_M": 1})
        strict2 = config.parse_config({"max_kld": 0.02, "max_confident_flip_rate": 0.005,
                                       "preset_regressions": {"qa": 7}, "gate": "strict"}, "t.toml")
        rep2 = report.build_report(fidelity_with_prompts(quants), out2, strict2)
        r2 = {r["quant"]: r for r in rep2["outcomes"]["presets"][0]["perQuant"]}["Q4_K_M"]
        self.assertEqual((r2["netRegression"], r2["regressionThreshold"]), (7, 7))
        self.assertAlmostEqual(r2["mcnemarPValue"], 10 / 512, places=12)
        self.assertEqual(r2["confidence"], "borderline")
        self.assertFalse(r2["passed"])
        self.assertIn("borderline: McNemar p", report.report_with_html(rep2))
        self.assertNotIn("7 &gt; 7", report.report_with_html(rep2))
        self.assertEqual(report.quant_confidence(rep2["fidelity"]["perQuant"][1],
                                                 rep2["outcomes"]["presets"]), "borderline")
        fail = [f for f in rep2["verdict"]["failures"] if f["quant"] == "Q4_K_M"][0]
        self.assertEqual((fail["metric"], fail["preset"], fail["value"], fail["threshold"],
                          fail["confidence"]), ("outcome_regressions", "qa", 7, 7, "borderline"))

    def test_old_fidelity_without_per_prompt_still_works(self):
        quants = {"Q8_0": ((0.001, 0, 0), 2000)}
        rep = report.build_report(tc._fidelity(quants), tc._outcomes(quants, {}), self.default)
        q = rep["fidelity"]["perQuant"][0]
        self.assertIsNone(q["uncertainty"]["kldCi"])
        self.assertIsNone(q["uncertainty"]["confidentFlipRateCi"])
        self.assertEqual({c["confidence"] for c in q["checks"]}, {"borderline"})
        self.assertTrue(rep["verdict"]["passed"])                 # default verdict unchanged
        strict_rep = report.build_report(tc._fidelity(quants), tc._outcomes(quants, {}), self.strict)
        self.assertFalse(strict_rep["verdict"]["passed"])         # strict cannot confirm without intervals
        self.assertIn("95% CI unavailable", report.report_with_html(strict_rep))


NOISE_DOC = {
    "format": "quantcheck-noise/1",
    "model": {"sha256": "b" * 64},
    "workload": {"promptsSha256": "c" * 64},
    "base": {"backend": "cuda", "threads": 8, "ngl": 99},
    "engine": {"llamaCommit": "a" * 40},
    "selfCheck": {"flips": 0, "kld": {"mean": 0.0}},
    "configs": [{
        "label": "cpu-t8", "mode": "force", "backend": "cpu", "threads": 8, "ngl": 0,
        "positions": 100, "kld": {"mean": 0.001, "max": 0.002},
        "top1Agreement": {"agree": 99, "total": 100, "rate": 0.99},
        "flips": {"total": 0, "nearTie": 0, "confident": 0, "maxRefMargin": 0.0},
    }],
    "floor": {"kldMeanMax": 0.001, "kldMaxMax": 0.002, "flipMaxMargin": 0.2,
              "confidentFlipRateMax": 0.0, "marginThreshold": 0.6931471805599453,
              "threads": [8], "backends": ["cpu"]},
}


class TestMeasuredFloorUncertainty(unittest.TestCase):
    def _report(self, margins_value):
        cfg = config.parse_config({"max_kld": 0.02, "max_confident_flip_rate": 0.5}, "t.toml")
        # 12 confident flips in one prompt, all above the effective margin floor
        quants = {"Q8_0": (0.005, 12, 0, 2000, [(100, 0.005, 12, [1.0] * 12)])}
        fid = fidelity_with_prompts(quants)
        m = fid["variants"][0]["quants"]["Q8_0"]["metrics"]
        m["flips"]["refMargins"] = [1.0] * 12
        # cli._enrich_metrics caps flipExamples; perPrompt carries the complete margins
        m["flipExamples"] = m["flipExamples"][:2]
        if margins_value is not ...:
            m["perPrompt"][0]["confidentMargins"] = margins_value
        return report.build_report(fid, outcomes_with(quants, {}), cfg, noise_floor=NOISE_DOC)

    def test_lower_report_cutoff_counts_near_ties_in_the_interval(self):
        quants = {"Q8_0": (0.001, 0, 1, 2000, [(50, 0.001, 0, []), (50, 0.001, 0, [])])}
        fid = fidelity_with_prompts(quants)
        m = fid["variants"][0]["quants"]["Q8_0"]["metrics"]
        m["flips"]["refMargins"] = [0.5]
        first, second = m["perPrompt"]
        first["flips"].update(total=1, nearTie=1)
        first["flipMargins"], second["flipMargins"] = [0.5], []
        cfg = config.parse_config({"margin_threshold": 0.3, "max_confident_flip_rate": 0.015,
                                   "gate": "strict"})
        for legacy in (False, True):
            if legacy:
                for pp in m["perPrompt"]:
                    del pp["flipMargins"]
                    pp["confidentMargins"] = []
            rep = report.build_report(fid, outcomes_with(quants, {}), cfg, noise_floor=NOISE_DOC)
            q = rep["fidelity"]["perQuant"][0]
            self.assertEqual(q["confidentFlipRateAboveFloor"], 0.01)
            self.assertEqual(q["uncertainty"]["confidentFlipRateCi"],
                             None if legacy else {"low": 0.0, "high": 0.02})
            self.assertFalse(q["passed"])

    def test_per_prompt_margins_survive_capped_flip_examples(self):
        rep = self._report([1.0] * 12)
        q = rep["fidelity"]["perQuant"][0]
        self.assertEqual(q["confidentFlipRateAboveFloor"], 12 / 100)
        ci = q["uncertainty"]["confidentFlipRateCi"]
        self.assertIsNotNone(ci)
        self.assertGreater(ci["high"], 0.0)

    def test_malformed_per_prompt_margins_withhold_the_ci(self):
        rep = self._report("not-a-list")
        self.assertIsNone(rep["fidelity"]["perQuant"][0]["uncertainty"]["confidentFlipRateCi"])

    def test_missing_per_prompt_margins_fall_back_to_examples(self):
        rep = self._report(...)
        # only 2 of 12 confident margins are in the capped examples -> withheld, never invented
        self.assertIsNone(rep["fidelity"]["perQuant"][0]["uncertainty"]["confidentFlipRateCi"])


class TestConfigAndSummary(unittest.TestCase):
    def test_shared_strict_fixture_matches_python_verdict(self):
        # the web viewer recomputes its verdict from the same report.json; both
        # sides must agree with the report quantcheck.report builds here
        fixture = json.loads((ROOT / "test" / "fixtures" / "verdict" / "strict.json")
                             .read_text(encoding="utf-8"))
        rep = report.build_report(fixture["fidelity"], fixture["outcomes"], fixture["thresholds"],
                                  created="2026-01-01T00:00:00Z")
        self.assertEqual(rep["verdict"], fixture["report"]["verdict"])
        self.assertEqual(rep["fidelity"]["perQuant"], fixture["report"]["fidelity"]["perQuant"])
        self.assertEqual(rep["outcomes"]["presets"], fixture["report"]["outcomes"]["presets"])
        self.assertEqual(rep["verdict"]["gate"], "strict")
        self.assertEqual(rep["verdict"]["passingQuants"], ["Q8_0"])
        self.assertEqual([(f["quant"], f["metric"], f.get("confidence"))
                          for f in rep["verdict"]["failures"]],
                         [("Q4_K_M", "kld", "borderline"), ("Q3_K_M", "kld", None)])

    def test_gate_config_and_flag(self):
        self.assertEqual(config.default_config()["gate"], "default")
        cfg = config.parse_config({"gate": "strict", "max_kld": 0.02}, "t.toml")
        self.assertEqual(cfg["gate"], "strict")
        with self.assertRaises(config.ConfigError):
            config.parse_config({"gate": "loose"}, "t.toml")
        merged = config.merge_config(config.default_config(), strict_gate=True)
        self.assertEqual(merged["gate"], "strict")
        self.assertEqual(config.merge_config(cfg)["gate"], "strict")
        self.assertFalse(config.has_thresholds(config.parse_config({"gate": "strict"}, "t")))

    def test_summary_rows_carry_interval_and_confidence(self):
        strict = config.parse_config({"max_kld": 0.02, "max_confident_flip_rate": 0.005,
                                      "max_outcome_regressions": 2, "gate": "strict"}, "t.toml")
        quants = {"Q8_0": (0.015, 0, 0, 2000, [(50, 0.001, 0, []), (50, 0.029, 0, [])])}
        rep = report.build_report(fidelity_with_prompts(quants), outcomes_with(quants, {}), strict)
        row = summary._report_quant_rows("cuda", rep)[0]
        self.assertEqual(row["confidence"], "borderline")
        self.assertIn("kldCi", row["uncertainty"])
        self.assertEqual(row["checks"][0]["confidence"], "borderline")
        doc = {"run": "r", "gated": True, "passed": False, "smallestPassingQuant": None,
               "quants": [row], "recommendation": None}
        text = summary.text(doc)
        self.assertIn("KLD 95% CI", text)
        self.assertIn("borderline", text)
        self.assertIn("[", text)


class TestTuiUncertainty(unittest.TestCase):
    def state(self):
        st = tstate.RunState()
        st.start = {"thresholds": {"maxKld": 0.02, "maxConfidentFlipRate": 0.005}}
        st._row("Q8_0", "cpu")
        row = st.rows[("Q8_0", "cpu")]
        row.passed = True
        row.total = 200
        tokens = {}
        for pi, (kld, flip) in enumerate([(0.001, None), (0.029, None)]):
            tokens[pi] = {}
            for i in range(100):
                tokens[pi][i] = {"kld": kld, "flip": flip if i == 0 else None,
                                 "refMargin": 1.5, "quant": "Q8_0", "backend": "cpu",
                                 "prompt": pi, "index": i, "token": 1, "refToken": 1}
            row.positions += 100
            row.kld_sum += kld * 100
            row.kld_n += 100
            if flip:
                row.confident += 1
                st.flips.setdefault(("Q8_0", "cpu"), []).append(tokens[pi][0])
        st.tokens[("Q8_0", "cpu")] = tokens
        return st

    def test_state_uncertainty_and_confidence(self):
        st = self.state()
        unc = st.uncertainty_for(("Q8_0", "cpu"))
        self.assertEqual(unc["unit"], "prompt")
        self.assertLess(unc["kldCi"]["low"], 0.02)
        self.assertGreater(unc["kldCi"]["high"], 0.02)
        checks = {c["metric"]: c["confidence"] for c in st.checks_for(("Q8_0", "cpu"))}
        self.assertEqual(checks, {"kld": "borderline", "confident_flip_rate": "clear pass"})
        self.assertEqual(st.confidence_for(("Q8_0", "cpu")), "borderline")

    def test_verdict_bar_shows_the_label(self):
        st = self.state()
        st.verdict = {"gated": True, "passed": True, "smallestQuant": "Q8_0", "exitCode": 0,
                      "backends": None,
                      "quants": {"Q8_0": {"passed": True, "failures": []}}}
        text = R.verdict_bar(st, True).plain
        self.assertIn("confidence:", text)
        self.assertIn("Q8_0 borderline", text)
        compact = R.verdict_bar(st, True, compact=True).plain
        self.assertIn("Q8_0 borderline", compact)


if __name__ == "__main__":
    unittest.main()

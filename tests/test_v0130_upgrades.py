"""v0.13.0 upgrades: E-detectors, alert triage, feature drift, PSIS/SWITCH-DR/OPE CS,
Venn-Abers intervals, 3-bucket caps, Dual Mirror Descent budget pacing, CSLS/QB-Norm
hubness mitigation, 2D multi-risk Learn-then-Test, and offline doctor readiness check.

Every runtime feature is opt-in and off by default; every new diagnostic is offline
and report-only; locked SPEC_LOCK.sha256 is untouched.
"""

import calendar
import contextlib
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from decision_router import (cache, calibration, catalog, certify, doctor, evaluate,
                             fit_profile, gate, monitor, providers, router, shadow, spec)
from decision_router.calibration import SettingError
from decision_router.providers import EMBED, GEMINI, JEV, RERANK, WIZ


ROOT = Path(__file__).resolve().parents[1]
ALL_PRICES = {model: {"input": 1.0, "output": 0.0} for model in (JEV, WIZ, GEMINI, EMBED, RERANK)}


def _ts(text: str) -> float:
    return float(calendar.timegm(time.strptime(text, "%Y-%m-%d %H:%M:%S")))


class EDetectorAndTriageTests(unittest.TestCase):
    def test_edetector_quiet_under_null_and_fast_after_changepoint(self):
        rng = random.Random(42)
        # 250 pre-change observations at rate 0.05 (below target 0.10), then jump to 0.45.
        pre = [int(rng.random() < 0.05) for _ in range(250)]
        quiet = monitor.detect_changepoint(pre, target=0.10, gamma=0.01)
        self.assertEqual(quiet["schema"], monitor.EDETECTOR_SCHEMA)
        self.assertFalse(quiet["change_detected"])
        self.assertIsNone(quiet["first_alarm_index"])

        post = [int(rng.random() < 0.45) for _ in range(60)]
        shifted = monitor.detect_changepoint(pre + post, target=0.10, gamma=0.01)
        self.assertTrue(shifted["change_detected"])
        self.assertTrue(shifted["cusum_detected"])
        self.assertIsNotNone(shifted["first_alarm_index"])
        self.assertGreaterEqual(shifted["first_alarm_index"], 250)
        self.assertLess(shifted["first_alarm_index"], 290)
        self.assertGreaterEqual(shifted["peak_sr"], shifted["peak_cusum"])

    def test_edetector_edge_targets_and_validation(self):
        zero_clean = monitor.detect_changepoint([0, 0, 0], target=0.0, gamma=0.05)
        self.assertFalse(zero_clean["change_detected"])
        zero_hit = monitor.detect_changepoint([0, 1, 0], target=0.0, gamma=0.05)
        self.assertTrue(zero_hit["change_detected"])
        self.assertEqual(zero_hit["first_alarm_index"], 1)
        self.assertTrue(math.isfinite(zero_hit["peak_sr"]))

        one_target = monitor.detect_changepoint([1, 1, 1], target=1.0, gamma=0.05)
        self.assertFalse(one_target["change_detected"])

        with self.assertRaises(ValueError):
            monitor.BettingEDetector(0.1, gamma=0.5)
        with self.assertRaises(ValueError):
            monitor.BettingEDetector(1.5, gamma=0.01)

    def test_triage_alert_distinguishes_needs_confirmation_from_unexplained(self):
        none_case = monitor.triage_alert(cs_alert=False, changepoint_alert=False, calibrated=False)
        self.assertEqual(none_case["alert_status"], "none")
        self.assertFalse(none_case["needs_confirmation"])
        self.assertFalse(none_case["unexplained_alert"])

        conf_case = monitor.triage_alert(
            cs_alert=True, calibrated=False, fallback_rate=0.25,
            budget_override_rate=0.05, model_alias_unpinned=True, independent_runs=2,
        )
        self.assertEqual(conf_case["alert_status"], "needs_confirmation")
        self.assertTrue(conf_case["needs_confirmation"])
        self.assertFalse(conf_case["unexplained_alert"])
        self.assertEqual(
            set(conf_case["matched_explanations"]),
            {"uncalibrated_raw", "fallback_recovered", "budget_override",
             "alias_unpinned", "low_independent_runs"},
        )

        unexplained = monitor.triage_alert(
            changepoint_alert=True, calibrated=True, fallback_rate=0.02,
            budget_override_rate=0.0, model_alias_unpinned=False, independent_runs=5,
        )
        self.assertEqual(unexplained["alert_status"], "unexplained")
        self.assertTrue(unexplained["unexplained_alert"])
        self.assertEqual(unexplained["matched_explanations"], [])

    def test_feature_drift_summary_detects_shift_without_labels(self):
        small = monitor.feature_drift_summary([{"script": "hangul"}] * 10)
        self.assertFalse(small["compared"])
        self.assertEqual(small["reason"], "too_few_rows")

        steady = [{"script": "hangul", "route": "decision", "strength": 0.92}] * 40
        steady_res = monitor.feature_drift_summary(steady)
        self.assertTrue(steady_res["compared"])
        self.assertEqual(steady_res["max_tvd"], 0.0)
        self.assertFalse(steady_res["drift_warning"])

        drifted = (
            [{"script": "hangul", "route": "decision", "strength": 0.92}] * 20
            + [{"script": "latin", "route": "decision", "strength": 0.62}] * 20
        )
        drift_res = monitor.feature_drift_summary(drifted)
        self.assertTrue(drift_res["drift_warning"])
        self.assertEqual(drift_res["features"]["script"]["tvd"], 1.0)
        self.assertEqual(drift_res["features"]["strength_bin"]["tvd"], 1.0)

    def test_summarize_rates_includes_changepoint_and_triage_with_targets(self):
        rows = [[0, 0]] * 80 + [[1, 1]] * 40
        report = monitor.summarize_rates(
            rows, alpha=0.05, error_target=0.1, escalation_target=0.1,
            e_gamma=0.02, context={"calibrated": True, "independent_runs": 4},
        )
        self.assertEqual(report["changepoint"]["per_detector_gamma"], 0.01)
        self.assertTrue(report["changepoint"]["error_rate"]["change_detected"])
        self.assertTrue(report["changepoint"]["escalation_rate"]["change_detected"])
        self.assertEqual(report["triage"]["alert_status"], "unexplained")


class OffPolicyUpgradeTests(unittest.TestCase):
    def test_psis_k_hat_separates_constant_light_and_heavy_tails(self):
        const = shadow.psis_diagnostics([2.0] * 100)
        self.assertEqual(const["k_hat"], 0.0)
        self.assertEqual(const["reliability"], "good")

        # Exact Pareto quantiles: U^{-k} for light tail (k=0.15) vs heavy tail (k=1.1).
        n = 500
        light = [((i + 0.5) / n) ** (-0.15) for i in range(n)]
        heavy = [((i + 0.5) / n) ** (-1.10) for i in range(n)]
        light_diag = shadow.psis_diagnostics(light)
        heavy_diag = shadow.psis_diagnostics(heavy)
        self.assertEqual(light_diag["reliability"], "good")
        self.assertLess(light_diag["k_hat"], 0.5)
        self.assertEqual(heavy_diag["reliability"], "unreliable")
        self.assertGreaterEqual(heavy_diag["k_hat"], 0.7)
        self.assertEqual(len(heavy_diag["smoothed_weights"]), n)
        self.assertLessEqual(max(heavy_diag["smoothed_weights"]), max(heavy) + 1e-9)

    def test_switch_dr_and_promotion_gate_promote_reject_hold(self):
        rng = random.Random(11)
        # Candidate ("accept") has reward 0.95, logging ("escalate") has reward 0.25,
        # explored with propensity 0.5 -> strong positive gain -> promote!
        promote_rows = []
        for _ in range(240):
            explored = rng.random() < 0.5
            promote_rows.append({
                "logging_action": "accept" if explored else "escalate",
                "candidate_action": "accept",
                "propensity": 0.5,
                "reward": (1.0 if rng.random() < 0.95 else 0.0) if explored
                          else (1.0 if rng.random() < 0.25 else 0.0),
                "strength": 0.75,
            })
        res = shadow.off_policy_evaluation(promote_rows)
        self.assertEqual(res["reason"], "estimated")
        self.assertGreater(res["gain_cs"]["lower"], 0.0)
        self.assertEqual(res["promotion_gate"], "promote")
        self.assertEqual(res["switch_dr_switched_rows"], 0)
        self.assertEqual(res["covariate_balance"]["shortfall"], 0)

        # Flip rewards -> candidate much worse -> reject!
        reject_rows = [dict(r, reward=1.0 - r["reward"]) for r in promote_rows]
        rej = shadow.off_policy_evaluation(reject_rows)
        self.assertLess(rej["gain_cs"]["upper"], 0.0)
        self.assertEqual(rej["promotion_gate"], "reject")

        # Clipped or switched rows hold instead of promoting with bias.
        clipped = shadow.off_policy_evaluation(promote_rows, clip_weight=1.5)
        self.assertEqual(clipped["promotion_gate"], "hold")
        switched = shadow.off_policy_evaluation(promote_rows, switch_tau=1.5)
        self.assertGreater(switched["switch_dr_switched_rows"], 0)
        self.assertEqual(switched["promotion_gate"], "hold")

    def test_covariate_balance_reports_shortfall(self):
        rows = [
            {"logging_action": "accept", "candidate_action": "accept", "propensity": 1.0,
             "reward": 1.0, "strength": 0.92},
            {"logging_action": "escalate", "candidate_action": "accept", "propensity": 0.5,
             "reward": 0.5, "strength": 0.75},
        ]
        res = shadow.off_policy_evaluation(rows)
        bal = res["covariate_balance"]
        self.assertEqual(bal["shortfall"], 1)
        self.assertGreater(bal["mean_strength_gap"], 0.1)

    def test_hidden_counterfactual_switch_bias_holds_promotion_and_validates_reward_bounds(self):
        # B-1 regression: epsilon=0.002 (< 1/switch_tau=0.1) with zero true gain MUST hold,
        # even when switched_rows == 0 because differing rows have 1/(1-p) = 500 > 10!
        rows = (
            [{"logging_action": "accept", "candidate_action": "accept", "propensity": 1.0,
              "reward": 1.0, "strength": 0.92}] * 300
            + [{"logging_action": "escalate", "candidate_action": "accept", "propensity": 0.998,
                "reward": 0.0, "strength": 0.72}] * 300
        )
        res = shadow.off_policy_evaluation(rows)
        self.assertEqual(res["switch_dr_switched_rows"], 0)
        self.assertEqual(res["gain_cs"]["counterfactual_switched_risk_rows"], 300)
        self.assertEqual(res["promotion_gate"], "hold")

        # Exact boundary epsilon=0.1 (propensity=0.9) at default switch_tau=10.0 is NOT flagged.
        boundary = [{"logging_action": "escalate", "candidate_action": "accept",
                     "propensity": 0.9, "reward": 0.0, "strength": 0.75}] * 5
        res_b = shadow.off_policy_evaluation(boundary)
        self.assertEqual(res_b["gain_cs"]["counterfactual_switched_risk_rows"], 0)

        # B-2 regression: reward outside supplied reward_bounds raises ValueError.
        with self.assertRaises(ValueError):
            shadow.off_policy_evaluation(
                [{"logging_action": "accept", "candidate_action": "accept",
                  "propensity": 1.0, "reward": 5.0, "strength": 0.9}],
                reward_bounds=(0.0, 1.0),
            )
        # Non-finite weight rejected directly by psis_diagnostics.
        with self.assertRaises(ValueError):
            shadow.psis_diagnostics([1.0, float("nan")])


class VennAbersTests(unittest.TestCase):
    def test_venn_abers_bounds_monotonicity_and_shrinking_width(self):
        rng = random.Random(99)
        def make_rows(count):
            rows = []
            for _ in range(count):
                s = 0.1 + 0.85 * rng.random()
                rows.append((s, int(rng.random() < s)))
            return rows

        small = make_rows(40)
        large = make_rows(400)
        grid = [0.2, 0.4, 0.6, 0.8, 0.9]
        iv_small = fit_profile.venn_abers_intervals(small, grid)
        iv_large = fit_profile.venn_abers_intervals(large, grid)
        for iv in (iv_small, iv_large):
            for row in iv:
                self.assertGreaterEqual(row["p0"], 0.0)
                self.assertLessEqual(row["p0"], row["p"])
                self.assertLessEqual(row["p"], row["p1"])
                self.assertLessEqual(row["p1"], 1.0)
                self.assertAlmostEqual(row["width"], row["p1"] - row["p0"], places=6)
            for a, b in zip(iv, iv[1:]):
                self.assertLessEqual(a["p0"], b["p0"] + 1e-8)
                self.assertLessEqual(a["p1"], b["p1"] + 1e-8)
        mean_small = sum(r["width"] for r in iv_small) / len(iv_small)
        mean_large = sum(r["width"] for r in iv_large) / len(iv_large)
        self.assertLess(mean_large, mean_small)

    def test_fit_profile_emits_venn_abers_section(self):
        rng = random.Random(3)
        rows = []
        for _ in range(200):
            s = 0.55 + 0.44 * rng.random()
            p = 1.0 / (1.0 + math.exp(-math.log(s / (1.0 - s)) / 2.0))
            rows.append([s, int(rng.random() < p)])
        res = fit_profile.fit_profile(rows)
        self.assertTrue(res["accepted"])
        va = res["venn_abers"]
        self.assertEqual(va["schema"], fit_profile.VENN_ABERS_SCHEMA)
        self.assertGreaterEqual(va["mean_width"], 0.0)
        self.assertEqual(len(va["grid"]), 6)


class BucketCapAndPacingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        env = patch.dict(os.environ, {"AVDR_STATE_DIR": tmp.name, "BIZROUTER_API_KEY": "unit-key"})
        env.start()
        self.addCleanup(env.stop)
        self.settings = {}
        self.calls = []
        self.answers = []
        self.now = [_ts("2026-12-16 02:00:00")]  # early UTC day (day_fraction ~ 0.083)
        for mock in (
            patch.object(router.catalog, "config", side_effect=lambda: self.settings),
            patch.object(providers, "_exchange", side_effect=self.exchange),
            patch.object(router, "_daily_cap", side_effect=self._make_cap),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def _make_cap(self, policy):
        if (policy.daily_call_cap is None and policy.daily_cost_cap_usd is None
                and not policy.daily_bucket_caps and policy.budget_pacing is None):
            return None
        return cache.DailyCap(
            policy.daily_call_cap, policy.daily_cost_cap_usd, policy.cost_prices,
            clock=lambda: self.now[0], bucket_caps=policy.daily_bucket_caps,
            pacing=policy.budget_pacing,
        )

    def exchange(self, origin, path, key, body, deadline):
        payload = json.loads(body)
        model = payload["model"]
        self.calls.append(model)
        conf = self.answers.pop(0)
        qid, question = next(iter(payload["questions"].items()))
        labels = question["criteria"]
        probs = {k: conf if k == "write" else (1.0 - conf) / (len(labels) - 1) for k in labels}
        tokens = 4000 if model == GEMINI else 1000
        return {
            "model": model,
            "answers": {qid: {"type": "choice", "choice": "write", "confidence": conf, "probabilities": probs}},
            "usage": {"input_tokens": tokens, "output_tokens": 0},
        }

    def submit(self, *confs):
        self.answers = list(confs)
        self.calls.clear()
        return router.route("회의 안내문을 작성해 줘")

    def test_setting_validation_for_bucket_caps_and_pacing(self):
        with self.assertRaises(SettingError):
            router._policy({"daily_bucket_caps": {"unknown": 5}})
        with self.assertRaises(SettingError):
            router._policy({"daily_bucket_caps": {"cheap": 0}})
        with self.assertRaises(SettingError):
            router._policy({"budget_pacing": {"enabled": True}})  # missing daily cap
        with self.assertRaises(SettingError):
            router._policy({"daily_call_cap": 10, "budget_pacing": {"enabled": True, "max_threshold_drop": 0.9}})
        ok = router._policy({
            "daily_call_cap": 100,
            "daily_bucket_caps": {"escalation": 5},
            "budget_pacing": {"enabled": True, "step_size": 0.5, "max_threshold_drop": 0.15},
        })
        self.assertEqual(ok.daily_bucket_caps, {"escalation": 5})
        self.assertEqual(ok.budget_pacing["step_size"], 0.5)

    def test_three_bucket_cap_isolates_escalation_from_cheap(self):
        self.settings = {"daily_bucket_caps": {"cheap": 10, "escalation": 1}}
        out1 = self.submit(0.55, 0.95)
        self.assertEqual(self.calls, [JEV, GEMINI])
        self.assertFalse(out1.failed)
        # Second borderline prompt: Jev (cheap) still runs, Gemini (escalation) hits bucket cap.
        out2 = self.submit(0.55, 0.95)
        self.assertEqual(self.calls, [JEV])
        self.assertFalse(out2.failed)
        self.assertIn("Review skipped (local daily cap).", out2.message)
        self.assertIn("escalation bucket: 1 call", out2.notice)

    def test_dual_mirror_descent_pacing_lowers_threshold_when_overspending(self):
        self.settings = {
            "daily_call_cap": 4,
            "telemetry": True,
            "budget_pacing": {"enabled": True, "step_size": 1.0, "max_threshold_drop": 0.15, "tail_cost_guard": False},
        }
        # First submission at 02:00 UTC (day_frac ~0.083) spends 2 of 4 calls (50% >> 8.3%)
        # Wait: after first Jev call (1/4 = 25% > 8.3%), mu jumps up and lowers threshold from 0.80.
        out1 = self.submit(0.55, 0.95)
        self.assertEqual(self.calls, [JEV, GEMINI])
        # Now 3/4 = 75% spent at 02:00 UTC -> mu saturates toward 1.0 -> threshold drops to 0.65!
        # A 0.72 Jev confidence (below base 0.80, above paced 0.65) is accepted WITHOUT Gemini!
        out2 = self.submit(0.72)
        self.assertEqual(self.calls, [JEV])
        self.assertFalse(out2.failed)
        rows = [json.loads(line) for line in (self.state / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertLess(rows[-1]["threshold"], 0.72)
        self.assertTrue(rows[-1]["threshold_source"].startswith("paced:"))

    def test_tail_cost_guard_skips_escalation_before_cap_breach(self):
        # Each Jev call costs $0.001 (1000 tokens @ $1/1M), each Gemini call costs $0.004 (4000 tokens).
        # Cap = $0.0175. After 3 escalated submissions (3 * $0.005 = $0.015), remaining after Jev4 ($0.001)
        # is $0.0015 < q90($0.004) -> tail_cost_guard skips Gemini!
        self.settings = {
            "daily_cost_cap_usd": 0.0175,
            "cost_prices": ALL_PRICES,
            "telemetry": True,
            "budget_pacing": {"enabled": True, "step_size": 0.01, "max_threshold_drop": 0.0,
                              "tail_quantile": 0.9, "tail_cost_guard": True},
        }
        for _ in range(3):
            self.assertFalse(self.submit(0.55, 0.95).failed)
            self.assertEqual(self.calls, [JEV, GEMINI])
        out4 = self.submit(0.55, 0.95)
        self.assertEqual(self.calls, [JEV])
        self.assertIn("Review skipped (budget: tail_cost_guard).", out4.message)
        rows = [json.loads(line) for line in (self.state / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[-1]["budget_stop"], "tail_cost_guard")

    def test_pacing_never_raises_tiny_base_threshold(self):
        cap = cache.DailyCap(10, None, {}, clock=lambda: self.now[0],
                             pacing={"step_size": 0.25, "max_threshold_drop": 0.15,
                                     "tail_quantile": 0.9, "tail_cost_guard": False})
        pace = cap.pacing_adjustment(0.005)
        self.assertLessEqual(pace["effective_threshold"], 0.005)


class HubnessTests(unittest.TestCase):
    def test_csls_and_qbnorm_demote_universal_hub(self):
        # 5 orthogonal-axis docs + 1 universal hub near the centroid.
        docs = [
            [1.0, 0.0, 0.0, 0.0, 0.0],  # true match for query
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.50, 0.44, 0.44, 0.44, 0.44],  # hub close to everything
        ]
        # Query slightly closer in raw cosine to the hub (0.867) than to doc 0 (0.862).
        query = [0.85, 0.25, 0.25, 0.25, 0.25]
        raw = [catalog._cosine(query, d) for d in docs]
        self.assertEqual(raw.index(max(raw)), 5)  # raw cosine fooled by hub

        probes = [
            [0.9, 0.2, 0.2, 0.2, 0.2],
            [0.2, 0.9, 0.2, 0.2, 0.2],
            [0.2, 0.2, 0.9, 0.2, 0.2],
            [0.2, 0.2, 0.2, 0.9, 0.2],
            [0.2, 0.2, 0.2, 0.2, 0.9],
        ]
        csls = catalog.hubness_normalize_scores(raw, docs, probes, mode="csls", k=4)
        qbn = catalog.hubness_normalize_scores(raw, docs, probes, mode="qbnorm", temperature=0.1)
        self.assertEqual(csls.index(max(csls)), 0)
        self.assertEqual(qbn.index(max(qbn)), 0)

        # Peer-only mode (no probes) also demotes hub cleanly.
        csls_peer = catalog.hubness_normalize_scores(raw, docs, None, mode="csls", k=4)
        self.assertEqual(csls_peer.index(max(csls_peer)), 0)

    def test_hubness_diagnostics_and_router_setting(self):
        names = [f"tool_{i}" for i in range(6)]
        # Symmetric mutual nearest-neighbour pairs -> exact uniform k=1 occurrence (1 each).
        balanced = [
            [1.0, 0.3, 0.0, 0.0, 0.0, 0.0],
            [0.3, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.3, 0.0, 0.0],
            [0.0, 0.0, 0.3, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.3],
            [0.0, 0.0, 0.0, 0.0, 0.3, 1.0],
        ]
        bal = catalog.hubness_diagnostics(names, balanced, k=1)
        self.assertTrue(bal["analyzed"])
        self.assertEqual(bal["robin_hood_index"], 0.0)
        self.assertFalse(bal["hubness_warning"])

        # Hub-dominated set: doc 5 is near every probe!
        docs = [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.45, 0.45, 0.45, 0.45, 0.45],
        ]
        probes = [[0.55 if j == i else 0.35 for j in range(5)] for i in range(5)]
        skewed = catalog.hubness_diagnostics(names, docs, probes, k=1)
        self.assertTrue(skewed["hubness_warning"])
        self.assertEqual(skewed["top_hubs"][0]["name"], "tool_5")

        self.assertEqual(router._policy({}).hubness_norm, "off")
        self.assertEqual(router._policy({"hubness_norm": "csls"}).hubness_norm, "csls")
        self.assertEqual(router._policy({"hubness_norm": "qbnorm"}).hubness_norm, "qbnorm")
        with self.assertRaises(SettingError):
            router._policy({"hubness_norm": "invalid"})

    def test_evaluate_hubness_cli_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.json"
            state = root / "state"
            cfg.write_text("{}", encoding="utf-8")
            with patch.dict(os.environ, {"AVDR_CONFIG": str(cfg), "AVDR_STATE_DIR": str(state)}):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = evaluate.main(["--hubness"])
            report = json.loads(out.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(report["schema"], catalog.HUBNESS_SCHEMA)
            self.assertFalse(report["analyzed"])
            self.assertEqual(report["reason"], "too_few_cached_vectors")


class MultiRiskLTTTests(unittest.TestCase):
    def test_multi_risk_certifies_when_both_bounds_hold_and_rejects_when_escalation_exceeds_max(self):
        # 200 rows: 150 at score 0.95 (148 correct, 2 wrong -> error rate 1.3%),
        # 50 at score 0.60 (wrong -> escalation rate 25% at threshold 0.65..0.95).
        rows = [[0.95, True]] * 148 + [[0.95, False]] * 2 + [[0.60, False]] * 50
        grid = (0.95, 0.85, 0.75, 0.65, 0.55)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            cfg = Path(tmp) / "config.json"
            cfg.write_text("{}", encoding="utf-8")
            with patch.dict(os.environ, {"AVDR_CONFIG": str(cfg)}):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = certify.main([str(path), "--alpha", "0.1", "--delta", "0.1",
                                         "--max-escalation", "0.35", "--top", "0.95",
                                         "--bottom", "0.55", "--step", "0.10", "--model", JEV])
                self.assertEqual(code, 0)
                report = json.loads(out.getvalue())
                self.assertTrue(report["certified"])
                self.assertTrue(report["multi_risk"]["certified_both"])
                self.assertEqual(report["multi_risk"]["delta_error"], "0.05")
                self.assertEqual(report["multi_risk"]["delta_escalation"], "0.05")
                self.assertTrue(spec.check_certificate(report["certificate"], rows)["holds"])
                self.assertIn("apply", report)

                # Too tight max_escalation (0.20 < observed 0.25) -> fails closed!
                out2 = io.StringIO()
                with contextlib.redirect_stdout(out2):
                    code2 = certify.main([str(path), "--alpha", "0.1", "--delta", "0.1",
                                          "--max-escalation", "0.20", "--top", "0.95",
                                          "--bottom", "0.55", "--step", "0.10"])
                self.assertEqual(code2, 0)
                report2 = json.loads(out2.getvalue())
                self.assertFalse(report2["certified"])
                self.assertFalse(report2["multi_risk"]["certified_both"])
                self.assertEqual(report2["reason"], "escalation_bound_above_max")
                self.assertNotIn("apply", report2)
                self.assertNotIn("certificate", report2)

                # --check rejects --max-escalation
                cert_path = Path(tmp) / "cert.json"
                cert_path.write_text(json.dumps(report["certificate"]), encoding="utf-8")
                out3 = io.StringIO()
                with contextlib.redirect_stdout(out3):
                    code3 = certify.main([str(path), "--check", str(cert_path), "--max-escalation", "0.3"])
                self.assertEqual(code3, 2)

    def test_gate_and_spec_lock_remain_untouched(self):
        self.assertTrue(gate.run()["all_pass"])


class DoctorReadinessTests(unittest.TestCase):
    def test_doctor_separates_facts_measured_never_leaks_key_and_checks_certificate(self):
        secret_key = "sk-br-secret-never-echo-99999"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.json"
            state = root / "state"
            cfg.write_text(json.dumps({"catalog": [{"name": "a.tool", "description": "Test tool"}]}),
                           encoding="utf-8")

            # Missing API key -> failed (exit 1)
            env_no_key = {"AVDR_CONFIG": str(cfg), "AVDR_STATE_DIR": str(state)}
            with patch.dict(os.environ, env_no_key, clear=False):
                os.environ.pop("BIZROUTER_API_KEY", None)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = doctor.main([])
            report = json.loads(out.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual(report["state"], "failed")
            self.assertFalse(report["ready"])

            # Present API key, uncached vector -> degraded (exit 0), key never echoed!
            with patch.dict(os.environ, {**env_no_key, "BIZROUTER_API_KEY": secret_key}):
                out2 = io.StringIO()
                with contextlib.redirect_stdout(out2):
                    code2 = doctor.main([])
                raw2 = out2.getvalue()
                self.assertNotIn(secret_key, raw2)
                rep2 = json.loads(raw2)
                self.assertEqual(code2, 0)
                self.assertTrue(rep2["ready"])
                self.assertEqual(rep2["state"], "degraded")
                self.assertEqual(rep2["measured"]["vector_index"]["missing"], 1)
                self.assertTrue(rep2["facts"]["api_key_present"])

                # Check invalid config never leaks rejected value
                cfg.write_text(json.dumps({"hubness_norm": "SECRET_BAD_VALUE"}), encoding="utf-8")
                out3 = io.StringIO()
                with contextlib.redirect_stdout(out3):
                    code3 = doctor.main([])
                raw3 = out3.getvalue()
                self.assertEqual(code3, 1)
                self.assertNotIn("SECRET_BAD_VALUE", raw3)
                self.assertNotIn(secret_key, raw3)

                # Check --certificate protocol match vs mismatch
                cfg.write_text("{}", encoding="utf-8")
                rows_path = root / "rows.json"
                rows_path.write_text(json.dumps([[0.99, True]] * 100), encoding="utf-8")
                cert_out = io.StringIO()
                with contextlib.redirect_stdout(cert_out):
                    certify.main([str(rows_path), "--model", JEV])
                cert_file = root / "cert.json"
                cert_file.write_text(json.dumps(json.loads(cert_out.getvalue())["certificate"]), encoding="utf-8")
                d_out = io.StringIO()
                with contextlib.redirect_stdout(d_out):
                    d_code = doctor.main(["--certificate", str(cert_file), "--model", JEV])
                d_rep = json.loads(d_out.getvalue())
                self.assertEqual(d_code, 0)
                self.assertTrue(d_rep["measured"]["certificate"]["spec_matches"])
                self.assertTrue(d_rep["measured"]["certificate"]["protocol_matches"])
                d_out2 = io.StringIO()
                with contextlib.redirect_stdout(d_out2):
                    doctor.main(["--certificate", str(cert_file), "--model", WIZ])
                d_rep2 = json.loads(d_out2.getvalue())
                self.assertFalse(d_rep2["measured"]["certificate"]["protocol_matches"])
                self.assertIn("model", d_rep2["measured"]["certificate"]["protocol_differs"])

    def test_doctor_rejects_nan_certificate_non_numeric_threshold_and_corrupt_sqlite(self):
        # B-3 regression: NaN/Inf JSON, string threshold, and corrupt SQLite floats never crash allow_nan=False.
        import sqlite3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.json"
            state = root / "state"
            state.mkdir()
            cfg.write_text("{}", encoding="utf-8")
            env = {"AVDR_CONFIG": str(cfg), "AVDR_STATE_DIR": str(state), "BIZROUTER_API_KEY": "unit-key"}

            nan_cert = root / "nan_cert.json"
            nan_cert.write_text('{"spec_sha256": "abc", "threshold": NaN}', encoding="utf-8")
            str_cert = root / "str_cert.json"
            str_cert.write_text('{"spec_sha256": "abc", "threshold": "SECRET_MARKER"}', encoding="utf-8")

            with contextlib.closing(sqlite3.connect(state / cache.DAILY_USAGE_DB)) as db, db:
                db.execute("CREATE TABLE daily_usage (day TEXT PRIMARY KEY, calls INTEGER, priced INTEGER, cost_usd REAL)")
                db.execute("INSERT INTO daily_usage VALUES (?, 1, 1, ?)", (cache._utc_day(time.time()), float("inf")))

            with patch.dict(os.environ, env):
                for cert_p in (nan_cert, str_cert):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        code = doctor.main(["--certificate", str(cert_p)])
                    raw = out.getvalue()
                    self.assertEqual(code, 1)
                    self.assertNotIn("SECRET_MARKER", raw)
                    rep = json.loads(raw)
                    self.assertEqual(rep["state"], "failed")
                    self.assertEqual(rep["measured"]["daily_usage"]["error"], "unreadable_daily_usage")

    def test_runtime_hook_path_does_not_import_doctor(self):
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import decision_router.host, "
                "decision_router.router; print(json.dumps(sorted(sys.modules)))")
        done = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT)],
                              capture_output=True, text=True, timeout=60, check=True)
        loaded = json.loads(done.stdout)
        for name in ("decision_router.doctor", "decision_router.certify", "decision_router.spec",
                     "decision_router.gate", "decision_router.evaluate", "decision_router.monitor"):
            self.assertNotIn(name, loaded)


if __name__ == "__main__":
    unittest.main()

"""v0.17.0: Hydra cost/latency relative bandit reward, failure taxonomy and error-as-zero
hygiene, audit flags with clean metrics, and via-align orthogonal score/z axes, third-party
vote adjustment, content-key ordering and truncation monotonicity.

Every runtime feature is opt-in (default off), so the default routing path and outputs stay
identical to v0.16.0; locked SPEC_LOCK.sha256 is untouched.
"""

import contextlib
from contextlib import closing
import io
import json
import os
from pathlib import Path
import random
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from decision_router import (bandit, catalog, evaluate, feedback, monitor, providers, router, shadow)
from decision_router.bandit import Bandit, BanditConfig
from decision_router.calibration import SettingError
from decision_router.providers import EMBED, GEMINI, JEV, PPLX, RERANK, ProviderError


LONG_DESCRIPTION = ("The quick brown fox jumps over the lazy dog " * 5)[:199]


def _choice_answer(qid, question, choice, confidence):
    keys = list(question["criteria"])
    rest = (1.0 - confidence) / max(1, len(keys) - 1)
    return {"type": "choice", "choice": choice, "confidence": confidence,
            "probabilities": {key: (confidence if key == choice else rest) for key in keys}}


class _Isolated(unittest.TestCase):
    """No network, no API key, and a private state directory per test."""

    def setUp(self):
        exchange = patch.object(providers, "_exchange", side_effect=AssertionError("network disabled"))
        self.wire = exchange.start()
        self.addCleanup(exchange.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).absolute()
        self.state = self.root / "state"
        self.env = patch.dict(os.environ, {"DR_STATE_DIR": str(self.state), "BIZROUTER_API_KEY": ""})
        self.env.start()
        self.addCleanup(self.env.stop)


class _RouterHarness(_Isolated):
    """Real router against a scripted provider exchange and a per-test settings object."""

    def setUp(self):
        super().setUp()
        os.environ["BIZROUTER_API_KEY"] = "unit-only-credential"
        self.settings = {}
        self.calls = []
        self.scripted = []
        self.vectors = None
        self.query_vector = [1.0, 0.0]
        self.rerank_scores = {}
        for mock in (patch.object(catalog, "config", side_effect=lambda: self.settings),
                     patch.object(providers, "_exchange", side_effect=self._exchange)):
            mock.start()
            self.addCleanup(mock.stop)

    def _exchange(self, origin, path, key, body, deadline):
        payload = json.loads(body)
        model = payload["model"]
        self.calls.append((model, payload))
        if model == EMBED:
            if payload.get("input_type") == "query":
                rows = [{"index": i, "embedding": list(self.query_vector) + [0.0] * (1024 - len(self.query_vector))}
                        for i in range(len(payload["input"]))]
            else:
                rows = [{"index": i, "embedding": [1.0] + [0.0] * 1023} for i in range(len(payload["input"]))]
            return {"object": "list", "data": rows, "model": model,
                    "usage": {"prompt_tokens": 10, "total_tokens": 10}}
        if model == RERANK:
            names = [json.loads(doc)["name"] for doc in payload["documents"]]
            rows = [{"index": i, "relevance_score": self.rerank_scores.get(name, 0.9 - 0.1 * i)}
                    for i, name in enumerate(names)]
            return {"object": "list", "data": rows, "model": model,
                    "usage": {"prompt_tokens": 6, "total_tokens": 6}}
        action = self.scripted.pop(0)
        if isinstance(action, ProviderError):
            raise action
        qid, question = next(iter(payload["questions"].items()))
        choice, confidence = action
        return {"model": model,
                "answers": {qid: _choice_answer(qid, question, choice, confidence)},
                "usage": {"input_tokens": 200, "output_tokens": 0}}

    def submit(self, prompt, *actions):
        self.calls.clear()
        self.scripted = list(actions)
        outcome = router.route(prompt)
        self.assertEqual(self.scripted, [], "unconsumed scripted actions")
        return outcome

    def telemetry(self):
        path = self.state / "telemetry.jsonl"
        return json.loads(path.read_text(encoding="utf-8").splitlines()[-1])

    def shadow_rows(self):
        path = self.state / "shadow.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------- 1-1 Hydra reward


class RelativeRewardPureTests(unittest.TestCase):
    def test_ratios_gate_zero_denominator_and_clamp(self):
        mean_cost, mean_latency = 2.0, 100.0
        first = bandit.relative_reward(base_reward=1.0, cost_usd=1.0, latency_ms=100.0,
                                       mean_cost=mean_cost, mean_latency=mean_latency,
                                       group_has_success=True, lambda_cost=0.1, lambda_latency=0.1)
        second = bandit.relative_reward(base_reward=1.0, cost_usd=3.0, latency_ms=100.0,
                                        mean_cost=mean_cost, mean_latency=mean_latency,
                                        group_has_success=True, lambda_cost=0.1, lambda_latency=0.1)
        self.assertAlmostEqual(first, 1.0 - (0.1 * 0.5 + 0.1 * 1.0))
        self.assertAlmostEqual(second, 1.0 - (0.1 * 1.5 + 0.1 * 1.0))
        # Nonzero-group gate: an all-failed group skips the penalty entirely.
        for cost in (1.0, 3.0):
            self.assertEqual(bandit.relative_reward(base_reward=0.0, cost_usd=cost, latency_ms=100.0,
                                                    mean_cost=mean_cost, mean_latency=mean_latency,
                                                    group_has_success=False, lambda_cost=1.0,
                                                    lambda_latency=1.0), 0.0)
        # Zero (or missing) denominators contribute no penalty.
        self.assertEqual(bandit.relative_reward(base_reward=0.7, cost_usd=5.0, latency_ms=5.0,
                                                mean_cost=0.0, mean_latency=0.0, group_has_success=True,
                                                lambda_cost=1.0, lambda_latency=1.0), 0.7)
        self.assertEqual(bandit.relative_reward(base_reward=0.7, cost_usd=5.0, latency_ms=5.0,
                                                mean_cost=None, mean_latency=None, group_has_success=True,
                                                lambda_cost=1.0, lambda_latency=1.0), 0.7)
        # Clamped at zero.
        self.assertEqual(bandit.relative_reward(base_reward=0.05, cost_usd=10.0, latency_ms=100.0,
                                                mean_cost=1.0, mean_latency=100.0, group_has_success=True,
                                                lambda_cost=1.0, lambda_latency=1.0), 0.0)

    def test_lambda_cost_can_swap_an_expensive_accurate_arm_and_a_cheap_one(self):
        cheap = bandit.relative_reward(base_reward=0.9, cost_usd=1.0, latency_ms=100.0,
                                       mean_cost=2.0, mean_latency=100.0, group_has_success=True,
                                       lambda_cost=0.2, lambda_latency=0.0)
        expensive = bandit.relative_reward(base_reward=1.0, cost_usd=3.0, latency_ms=100.0,
                                           mean_cost=2.0, mean_latency=100.0, group_has_success=True,
                                           lambda_cost=0.2, lambda_latency=0.0)
        self.assertAlmostEqual(cheap, 0.8)
        self.assertAlmostEqual(expensive, 0.7)
        self.assertGreater(cheap, expensive)
        # With lambda_cost 0 the accurate arm stays ahead.
        self.assertGreater(
            bandit.relative_reward(base_reward=1.0, cost_usd=3.0, latency_ms=100.0, mean_cost=2.0,
                                   mean_latency=100.0, group_has_success=True, lambda_cost=0.0,
                                   lambda_latency=0.0),
            bandit.relative_reward(base_reward=0.9, cost_usd=1.0, latency_ms=100.0, mean_cost=2.0,
                                   mean_latency=100.0, group_has_success=True, lambda_cost=0.0,
                                   lambda_latency=0.0))

    def test_critical_path_ms_serial_sum_and_parallel_max(self):
        stages = {"jev": 100.0, "gemini": 200.0, "embed": 50.0, "rerank": 80.0}
        self.assertEqual(bandit.critical_path_ms(stages), 430.0)
        self.assertEqual(bandit.critical_path_ms(stages, lanes=[["jev", "gemini"], ["embed"]]), 330.0)
        self.assertEqual(bandit.critical_path_ms({"a": {"ms": 12.5}, "b": None, "c": -1, "d": "x"}), 12.5)
        self.assertEqual(bandit.critical_path_ms(None), 0.0)

    def test_group_stats_windows_means_and_completeness(self):
        rows = [
            {"group_digest": "g1", "ts": 1000, "cost_usd": 1.0, "latency_ms": 100.0, "reward": 1.0},
            {"group_digest": "g1", "ts": 1001, "cost_usd": 3.0, "latency_ms": 300.0, "reward": 0.5},
            {"group_digest": "g2", "ts": 1000, "cost_usd": 1.0, "latency_ms": 100.0, "reward": 0.0},
        ]
        stats = bandit.group_stats(rows, window_seconds=86400, now=1100)
        self.assertEqual(stats["g1"]["count"], 2)
        self.assertAlmostEqual(stats["g1"]["mean_cost"], 2.0)
        self.assertAlmostEqual(stats["g1"]["mean_latency"], 200.0)
        self.assertTrue(stats["g1"]["nonzero"])
        self.assertTrue(stats["g1"]["cost_complete"])
        self.assertFalse(stats["g2"]["nonzero"])
        self.assertEqual(bandit.group_stats(rows, window_seconds=60, now=2000), {})
        incomplete = bandit.group_stats(
            rows + [{"group_digest": "g1", "ts": 1002, "cost_usd": None, "latency_ms": 100.0, "reward": 0.0}],
            window_seconds=86400, now=1100)
        self.assertFalse(incomplete["g1"]["cost_complete"])
        self.assertIsNone(incomplete["g1"]["mean_cost"])


class BanditConfigV017Tests(unittest.TestCase):
    def test_defaults_stay_legacy_and_new_keys_validate(self):
        self.assertIsNone(bandit.load_config({}))
        config = bandit.load_config({"bandit": {"enabled": True}})
        self.assertEqual(config.reward_model, "legacy")
        self.assertFalse(config.relative)
        self.assertEqual((config.lambda_cost, config.lambda_latency), (0.1, 0.1))
        self.assertEqual((config.group_window_seconds, config.min_group), (86400.0, 2))
        relative = bandit.load_config({"bandit": {
            "enabled": True, "reward_model": "relative_usd_latency", "lambda_cost": 0.25,
            "lambda_latency": 0.5, "group_window_seconds": 600, "min_group": 3}})
        self.assertTrue(relative.relative)
        self.assertEqual((relative.lambda_cost, relative.lambda_latency, relative.min_group),
                         (0.25, 0.5, 3))
        for bad in ({"reward_model": "other"}, {"reward_model": 1}, {"lambda_cost": 2},
                    {"lambda_cost": -0.1}, {"lambda_latency": "0.1"}, {"lambda_latency": 1.5},
                    {"group_window_seconds": 30}, {"group_window_seconds": 90000},
                    {"min_group": 1}, {"min_group": 17}, {"min_group": 2.0}, {"min_group": True}):
            with self.subTest(bad=bad), self.assertRaises(SettingError) as ctx:
                bandit.load_config({"bandit": {"enabled": True, **bad}})
            self.assertTrue(ctx.exception.key.startswith("bandit."))


class RelativeReceiptFlowTests(_Isolated):
    def _config(self, **overrides):
        options = {"reward_model": "relative_usd_latency", "lambda_cost": 0.1, "lambda_latency": 0.1,
                   "min_group": 2, "group_window_seconds": 86400}
        options.update(overrides)
        return bandit.load_config({"bandit": {"enabled": True, **options}})

    def _tables(self):
        path = self.state / "bandit.sqlite3"
        with closing(sqlite3.connect(path)) as db:
            return {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def _group_rows(self):
        with closing(sqlite3.connect(self.state / "bandit.sqlite3")) as db:
            return db.execute("SELECT group_digest, reward, reward_shaping, shaping_reason FROM reward_groups"
                              " ORDER BY rowid").fetchall()

    def test_group_digest_is_salted_and_content_free(self):
        first = bandit.group_digest("default", "task")
        self.assertRegex(first, r"^[0-9a-f]{32}$")
        self.assertEqual(first, bandit.group_digest("default", "task"))
        self.assertNotEqual(first, bandit.group_digest("selected", "task"))
        self.assertNotEqual(first, bandit.group_digest("default", "claim"))
        self.assertIsNone(bandit.group_digest("", "task"))
        salt = (self.state / "reward_salt").read_bytes()
        self.assertGreaterEqual(len(salt), 32)
        with tempfile.TemporaryDirectory() as other:
            with patch.dict(os.environ, {"DR_STATE_DIR": other}):
                self.assertNotEqual(first, bandit.group_digest("default", "task"))

    def test_relative_reward_applied_over_group_mean_and_stored_numbers(self):
        selector = Bandit(self._config())
        group = bandit.group_digest("default", "task")
        receipts = []
        for arm, cost, latency in ((JEV, 1.0, 100.0), (GEMINI, 3.0, 300.0)):
            receipt = selector.issue_receipt(arm, group_digest=group)
            self.assertIsNotNone(receipt)
            self.assertTrue(Bandit(self._config()).complete_receipt(
                receipt, cost_usd=cost, tool_cost_usd=0.0, latency_ms=latency, stage_ms={"jev": latency}))
            receipts.append(receipt)
        with closing(sqlite3.connect(self.state / "bandit.sqlite3")) as db:
            stored = db.execute("SELECT cost_usd, tool_cost_usd, latency_ms, stage_ms, completed"
                                " FROM pending_feedback").fetchall()
        self.assertEqual([row[:3] for row in stored], [(1.0, 0.0, 100.0), (3.0, 0.0, 300.0)])
        self.assertIn('"jev":', stored[0][3])
        self.assertTrue(all(row[4] == 1 for row in stored))
        self.assertTrue(selector.submit_feedback(receipts[0], correct=True))
        first = selector.last_feedback
        self.assertEqual(first["reward_shaping"], "applied")
        self.assertAlmostEqual(first["reward"], 1.0 - (0.1 * 0.5 + 0.1 * 0.5))
        self.assertTrue(selector.submit_feedback(receipts[1], correct=True))
        second = selector.last_feedback
        self.assertEqual(second["reward_shaping"], "applied")
        self.assertAlmostEqual(second["reward"], 0.9 - (0.1 * 1.5 + 0.1 * 1.5))
        self.assertEqual([row[2] for row in self._group_rows()], ["applied", "applied"])
        self.assertAlmostEqual(self._group_rows()[0][1], first["reward"])
        self.assertAlmostEqual(self._group_rows()[1][1], second["reward"])
        # No prompt, label or tool name is stored: only digests, models and numbers.
        raw = (self.state / "bandit.sqlite3").read_bytes()
        self.assertNotIn("회의".encode("utf-8"), raw)

    def test_singleton_and_incomplete_groups_skip_shaping_with_base_reward(self):
        selector = Bandit(self._config(min_group=3))
        group = bandit.group_digest("default", "task")
        receipts = []
        for arm, cost, latency in ((JEV, 1.0, 100.0), (GEMINI, 3.0, 300.0)):
            receipt = selector.issue_receipt(arm, group_digest=group)
            Bandit(self._config(min_group=3)).complete_receipt(
                receipt, cost_usd=cost, tool_cost_usd=0.0, latency_ms=latency, stage_ms={"jev": latency})
            receipts.append(receipt)
        self.assertTrue(selector.submit_feedback(receipts[0], correct=True))
        self.assertEqual(selector.last_feedback["reward_shaping"], "not_applied")
        self.assertEqual(selector.last_feedback["shaping_reason"], "singleton")
        self.assertEqual(selector.last_feedback["reward"], 1.0)
        self.assertAlmostEqual(selector.stats()[JEV]["mean"], round(2.0 / 3.0, 4))

        missing_cost = Bandit(self._config(min_group=2))
        group2 = bandit.group_digest("selected", "task")
        receipts = []
        for arm in (JEV, GEMINI):
            receipt = missing_cost.issue_receipt(arm, group_digest=group2)
            Bandit(self._config(min_group=2)).complete_receipt(
                receipt, cost_usd=None if arm == JEV else 2.0, tool_cost_usd=0.0, latency_ms=100.0)
            receipts.append(receipt)
        self.assertTrue(missing_cost.submit_feedback(receipts[0], correct=True))
        self.assertEqual(missing_cost.last_feedback["shaping_reason"], "cost_incomplete")
        self.assertEqual(missing_cost.last_feedback["reward"], 1.0)

    def test_missing_latency_skips_shaping(self):
        config = self._config(min_group=2)
        selector = Bandit(config)
        group = bandit.group_digest("default", "task")
        receipts = []
        for arm in (JEV, GEMINI):
            receipt = selector.issue_receipt(arm, group_digest=group)
            Bandit(config).complete_receipt(receipt, cost_usd=1.0, tool_cost_usd=0.0, latency_ms=None)
            receipts.append(receipt)
        self.assertTrue(selector.submit_feedback(receipts[0], correct=True))
        self.assertEqual(selector.last_feedback["shaping_reason"], "latency_missing")
        self.assertEqual(selector.last_feedback["reward"], 1.0)

    def test_legacy_config_writes_no_new_tables_or_numbers(self):
        config = bandit.load_config({"bandit": {"enabled": True}})
        selector = Bandit(config)
        receipt = selector.issue_receipt(JEV)
        self.assertTrue(Bandit(config).complete_receipt(receipt, cost_usd=1.0, latency_ms=100.0))
        with closing(sqlite3.connect(self.state / "bandit.sqlite3")) as db:
            row = db.execute("SELECT cost_usd, reward_model FROM pending_feedback").fetchone()
        self.assertEqual(row, (None, None))
        self.assertTrue(selector.submit_feedback(receipt, correct=True))
        self.assertEqual(self._tables(), {"arm_feedback", "pending_feedback"})
        self.assertAlmostEqual(selector.stats()[JEV]["mean"], round((1.0 + 1.0) / 3.0, 4))

    def test_relative_receipt_not_completed_skips_with_cost_incomplete(self):
        config = self._config(min_group=2)
        selector = Bandit(config)
        group = bandit.group_digest("default", "task")
        receipt = selector.issue_receipt(JEV, group_digest=group)
        self.assertTrue(selector.submit_feedback(receipt, correct=True))
        self.assertEqual(selector.last_feedback["shaping_reason"], "cost_incomplete")
        self.assertEqual(selector.last_feedback["reward"], 1.0)


# --------------------------------------------------------------------------- 1-2 failure taxonomy


class FailureTaxonomyTests(_Isolated):
    def test_classify_failure_table(self):
        self.assertEqual(shadow.classify_failure(None), "none")
        for code in ("transport", "rate_limit", "http_error", "authentication"):
            self.assertEqual(shadow.classify_failure(code), "infra")
        self.assertEqual(shadow.classify_failure("timeout", "before_send"), "infra")
        self.assertEqual(shadow.classify_failure("timeout", "after_send"), "policy")
        self.assertEqual(shadow.classify_failure("timeout", "send_unknown"), "policy")
        self.assertEqual(shadow.classify_failure("malformed_response"), "policy")
        for code in ("local_cap", "missing_api_key", "invalid_input", "sensitive_input", "unsupported_model"):
            self.assertEqual(shadow.classify_failure(code), "not_an_outcome")
        self.assertEqual(shadow.classify_failure("something-unknown"), "not_an_outcome")
        self.assertEqual(shadow.FAILURE_KINDS, ("none", "infra", "policy", "not_an_outcome"))

    def test_feedback_cli_infra_and_policy_errors(self):
        config = BanditConfig()
        selector = Bandit(config)
        infra_receipt = selector.issue_receipt(JEV)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(feedback.main([infra_receipt, "infra-error"]), 0)
        self.assertIn("Excluded from training", out.getvalue())
        self.assertEqual(selector.stats()[JEV], {"mean": 0.5, "pulls": 0})
        self.assertEqual(selector.excluded_counts(), {"infra": 1})
        # Consumed: a second submission fails.
        self.assertFalse(selector.submit_feedback(infra_receipt, correct=True))

        policy_receipt = selector.issue_receipt(JEV)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(feedback.main([policy_receipt, "policy-error"]), 0)
        self.assertEqual(selector.stats()[JEV], {"mean": round(1.0 / 3.0, 4), "pulls": 1})
        self.assertFalse(selector.submit_feedback(selector.issue_receipt(JEV), correct=True,
                                                  failure_kind="policy"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            feedback.main(["a" * 32, "bogus-label"])

    def test_submit_feedback_compatibility_and_validation(self):
        selector = Bandit()
        self.assertFalse(selector.submit_feedback("a" * 32, failure_kind="bogus"))
        receipt = selector.issue_receipt(JEV)
        self.assertFalse(selector.submit_feedback(receipt, correct=True, failure_kind="infra"))
        self.assertFalse(selector.submit_feedback(receipt, correct=None))
        self.assertFalse(selector.submit_feedback(receipt, correct=True, failure_kind="policy"))
        self.assertTrue(selector.submit_feedback(receipt, correct=False))
        self.assertEqual(selector.stats()[JEV], {"mean": round(1.0 / 3.0, 4), "pulls": 1})

    def test_shadow_clean_record_optional_failure_fields(self):
        base = {"event_id": "a" * 32, "model": JEV, "strength": 0.75, "current_threshold": 0.8,
                "candidate_threshold": 0.7, "logging_action": "escalate", "candidate_action": "accept",
                "propensity": 1.0, "explored": False, "epsilon": 0.0, "band": 0.1}
        plain = shadow._clean_record(base)
        self.assertNotIn("failure_kind", plain)
        self.assertNotIn("failure_code", plain)
        row = shadow._clean_record({**base, "failure_kind": "policy", "failure_code": "timeout"})
        self.assertEqual((row["failure_kind"], row["failure_code"]), ("policy", "timeout"))
        derived = shadow._clean_record({**base, "failure_code": "transport"})
        self.assertEqual(derived["failure_kind"], "infra")
        self.assertIsNone(shadow._clean_record({**base, "failure_kind": "weird"}))
        self.assertIsNone(shadow._clean_record({**base, "failure_code": "weird"}))

    def test_ope_error_as_zero_and_exclusion(self):
        rows = [
            {"logging_action": "accept", "candidate_action": "accept", "propensity": 1.0, "reward": 1.0},
            {"logging_action": "escalate", "candidate_action": "accept", "propensity": 0.9, "reward": 0.0},
        ]
        baseline = shadow.off_policy_evaluation(rows)
        self.assertNotIn("failure_breakdown", baseline)
        self.assertEqual(baseline, shadow.off_policy_evaluation(
            [{**row, "failure_kind": "none"} for row in rows]))

        with_failure = [
            {"logging_action": "accept", "candidate_action": "accept", "propensity": 1.0, "reward": 1.0,
             "failure_kind": "none"},
            {"logging_action": "accept", "candidate_action": "accept", "propensity": 1.0, "reward": 1.0,
             "failure_kind": "policy"},
            {"logging_action": "accept", "candidate_action": "accept", "propensity": None, "reward": 1.0,
             "failure_kind": "infra"},
            {"logging_action": "accept", "candidate_action": "accept", "propensity": 1.0, "reward": 1.0,
             "failure_kind": "not_an_outcome"},
        ]
        report = shadow.off_policy_evaluation(with_failure)
        self.assertEqual(report["failure_breakdown"],
                         {"none": 1, "infra": 1, "policy": 1, "not_an_outcome": 1})
        self.assertEqual(report["excluded_infra"], 2)
        # Main estimate keeps none and policy rows only; the policy row is forced to reward 0.
        self.assertEqual(report["rows"], 2)
        self.assertAlmostEqual(report["logging_policy_value"], 0.5)
        self.assertAlmostEqual(report["ips"], 0.5)
        # Error-as-zero keeps infra in the denominator at reward 0 (not_an_outcome dropped).
        eaz = report["error_as_zero"]
        self.assertEqual(eaz["rows"], 3)
        self.assertEqual(eaz["forced_zero_rows"], 2)
        self.assertAlmostEqual(eaz["logging_policy_value"], 1.0 / 3.0)
        self.assertAlmostEqual(eaz["ips"], 1.0 / 3.0)
        with self.assertRaises(ValueError):
            shadow.off_policy_evaluation([{**rows[0], "failure_kind": "weird"}])

    def test_monitor_failure_breakdown_and_error_as_zero(self):
        plain = [[0, 0], [1, 0], [0, 0]]
        base = monitor.summarize_rates(plain)
        self.assertNotIn("failure_breakdown", base)
        self.assertEqual(base, monitor.summarize_rates(
            [{"error": 0, "escalated": 0}, {"error": 1, "escalated": 0}, {"error": 0, "escalated": 0}]))
        report = monitor.summarize_rates([
            {"error": 0, "escalated": 0, "failure_kind": "infra"},
            {"error": 0, "escalated": 0, "failure_kind": "policy"},
            {"error": 1, "escalated": 0},
            {"error": 0, "escalated": 0},
        ])
        self.assertEqual(report["failure_breakdown"],
                         {"none": 2, "infra": 1, "policy": 1, "not_an_outcome": 0})
        eaz = report["error_as_zero"]
        self.assertEqual(eaz["n"], 4)
        self.assertEqual(eaz["forced_rows"], 2)
        self.assertAlmostEqual(eaz["mean"], 0.75)
        self.assertAlmostEqual(report["error_rate"]["mean"], 0.25)
        with self.assertRaises(ValueError):
            monitor.summarize_rates([{"error": 0, "escalated": 0, "failure_kind": "weird"}])

    def test_offline_runtime_keeps_failed_cases_in_the_denominator(self):
        report = evaluate.run_runtime()
        self.assertEqual(report["total"], len(report["cases"]))
        self.assertEqual(len(report["cases"]), 13)
        fallback = next(row for row in report["cases"] if row["id"] == "fallback")
        self.assertEqual(fallback["error"], "timeout")
        self.assertTrue(fallback["completed"])
        self.assertTrue(fallback["passed"])

        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "public.json"
            config.write_text(json.dumps(evaluate._SETTINGS), encoding="utf-8")
            with patch.dict(os.environ, {"DR_CONFIG": str(config), "DR_STATE_DIR": str(Path(tmp) / "state")}):
                def transport(client, model, path, payload):
                    raise ProviderError("transport", "before_send")
                case = evaluate._Case("infra-fail", "Implement a function and add tests",
                                      "code or tests", JEV, "code")
                row = evaluate._run_case(case, transport, 10)
        self.assertEqual(row["error"], "transport")
        self.assertFalse(row["passed"])
        self.assertFalse(row["completed"])


class ShadowFailureKindRouterTests(_RouterHarness):
    def test_review_failures_are_classified_in_shadow_rows(self):
        self.settings = {"shadow_policy": {"enabled": True, "threshold": 0.7}}
        out = self.submit("회의 안내문을 작성해 줘", ("write", 0.5), ProviderError("timeout", "after_send"))
        self.assertTrue(out.failed)
        row = self.shadow_rows()[-1]
        self.assertEqual((row["failure_kind"], row["failure_code"]), ("policy", "timeout"))

        out = self.submit("회의 안내문을 작성해 줘", ("write", 0.5), ProviderError("transport", "before_send"))
        self.assertTrue(out.failed)
        row = self.shadow_rows()[-1]
        self.assertEqual((row["failure_kind"], row["failure_code"]), ("infra", "transport"))

    def test_local_cap_and_successful_rows(self):
        self.settings = {"shadow_policy": {"enabled": True, "threshold": 0.7}}
        out = self.submit("회의 안내문을 작성해 줘", ("write", 0.95))
        self.assertFalse(out.failed)
        row = self.shadow_rows()[-1]
        self.assertNotIn("failure_kind", row)
        self.assertNotIn("failure_code", row)

    def test_review_local_cap_is_not_an_outcome(self):
        self.settings = {"shadow_policy": {"enabled": True, "threshold": 0.7}, "daily_call_cap": 1}
        out = self.submit("회의 안내문을 작성해 줘", ("write", 0.5))
        self.assertFalse(out.failed)
        self.assertIn("Review skipped (local daily cap)", out.message)
        row = self.shadow_rows()[-1]
        self.assertEqual((row["failure_kind"], row["failure_code"]), ("not_an_outcome", "local_cap"))
        self.assertEqual(row["override"], "daily_cap")


# --------------------------------------------------------------------------- 1-3 audit flags


class AuditFlagTests(_Isolated):
    def test_tool_retrieval_clean_metrics_keep_denominator(self):
        report = evaluate.evaluate_tool_retrieval(permutations=10)
        raw = {name: report["variants"][name]["mrr_at_3"] for name in report["variants"]}
        self.assertEqual(raw, {"baseline_rrf_off": 0.75, "usage_boost_on": 0.833333,
                               "exact_name_fast_path_on": 0.916667, "peak_fusion_on": 0.5})
        clean = report["clean"]
        self.assertEqual(tuple(clean["flags"]), monitor.AUDIT_FLAGS)
        for name, block in clean["variants"].items():
            self.assertEqual(block["raw_mrr_at_3"], raw[name])
            self.assertEqual(block["flagged_rows"], 5)
            self.assertEqual(block["flagged_rate"], 0.833333)
            self.assertEqual(block["by_flag"]["query_names_answer"], 5)
            self.assertLessEqual(block["clean_mrr_at_3"], block["raw_mrr_at_3"])
        self.assertGreater(clean["variants"]["exact_name_fast_path_on"]["by_flag"]["exact_name_shortcut"], 0)
        self.assertEqual(clean["variants"]["baseline_rrf_off"]["by_flag"]["exact_name_shortcut"], 0)
        # The single unflagged case stays in the denominator of 6.
        points = []
        for case in json.loads(evaluate.DEFAULT_DATASET.read_text(encoding="utf-8"))["tool_retrieval"]["hybrid_cases"]:
            if case["expected"] not in case["query"]:
                records, examples = catalog.entries_with_examples(
                    {"catalog": json.loads(evaluate.DEFAULT_DATASET.read_text(encoding="utf-8"))
                     ["tool_retrieval"]["catalog"]})
                order = evaluate._tool_retrieval_order(records, examples, case, fusion="rrf")
                points.append(evaluate._mrr_at_k(order, case["expected"], 3))
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(clean["variants"]["baseline_rrf_off"]["clean_mrr_at_3"], round(points[0] / 6, 6))

    def test_monitor_flags_audit_block_and_triage_candidate(self):
        plain = [[0, 0], [1, 0]]
        self.assertEqual(monitor.summarize_rates(plain),
                         monitor.summarize_rates([{"error": 0, "escalated": 0, "flags": []},
                                                  {"error": 1, "escalated": 0, "flags": []}]))
        report = monitor.summarize_rates([
            {"error": 0, "escalated": 0, "flags": ["query_names_answer"]},
            {"error": 1, "escalated": 0},
            {"error": 0, "escalated": 0, "flags": ["exact_name_shortcut"]},
            {"error": 0, "escalated": 0},
        ])
        audit = report["audit"]
        self.assertEqual(audit["flagged_rows"], 2)
        self.assertEqual(audit["flagged_rate"], 0.5)
        self.assertEqual(sum(audit["by_flag"].values()), audit["flagged_rows"])
        self.assertEqual(audit["by_flag"]["query_names_answer"], 1)
        self.assertEqual(audit["by_flag"]["exact_name_shortcut"], 1)
        self.assertEqual(audit["clean_error_rate"]["n"], 4)
        self.assertAlmostEqual(audit["clean_error_rate"]["mean"], 0.75)
        self.assertAlmostEqual(report["error_rate"]["mean"], 0.25)
        with self.assertRaises(ValueError):
            monitor.summarize_rates([{"error": 0, "escalated": 0, "flags": ["weird"]}])
        triage = monitor.triage_alert(cs_alert=True, audit_flags=2)
        self.assertTrue(triage["needs_confirmation"])
        self.assertIn("audit_flags", triage["matched_explanations"])
        without = monitor.triage_alert(cs_alert=True)
        self.assertNotIn("audit_flags", without["matched_explanations"])
        self.assertEqual(without["alert_status"], "unexplained")
        # Flags also feed the triage explanation candidate from summarize_rates with a target.
        targeted = monitor.summarize_rates(
            [{"error": 0, "escalated": 0, "flags": ["query_names_answer"]}] * 5 + [[1, 0]] * 5,
            error_target=0.5)
        self.assertIn("triage", targeted)

    def test_cli_ope_and_monitor_accept_failure_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            ope_path = Path(folder) / "ope.jsonl"
            ope_path.write_text("\n".join(json.dumps(row) for row in [
                {"logging_action": "accept", "candidate_action": "accept", "propensity": 1.0,
                 "reward": 1.0, "failure_kind": "none"},
                {"logging_action": "accept", "candidate_action": "accept", "propensity": 1.0,
                 "reward": 0.0, "failure_kind": "infra"},
            ]), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(evaluate.main(["--ope", str(ope_path)]), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["failure_breakdown"]["infra"], 1)
            self.assertEqual(report["excluded_infra"], 1)
            self.assertIn("error_as_zero", report)

            monitor_path = Path(folder) / "monitor.jsonl"
            monitor_path.write_text("\n".join(json.dumps(row) for row in [
                {"error": 0, "escalated": 0, "flags": ["delimiter_spoof"]},
                {"error": 0, "escalated": 0, "failure_kind": "policy"},
                {"error": 1, "escalated": 0},
            ]), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(evaluate.main(["--monitor", str(monitor_path)]), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["audit"]["by_flag"]["delimiter_spoof"], 1)
            self.assertEqual(report["failure_breakdown"]["policy"], 1)
            self.assertEqual(report["error_as_zero"]["n"], 3)


# --------------------------------------------------------------------------- 2-1 score axes


class ScoreAxesTests(_Isolated):
    def test_fit_expectation_needs_twenty_samples_and_two_lengths(self):
        self.assertIsNone(catalog.fit_length_expectation([[10, 0.5]] * 19))
        self.assertIsNone(catalog.fit_length_expectation([[10, 0.5]] * 25))
        self.assertIsNone(catalog.fit_length_expectation([[10, "x"]] * 25))
        table = catalog.fit_length_expectation([[10, 0.2]] * 10 + [[100, 0.4]] * 10)
        self.assertEqual(table["n"], 20)
        self.assertAlmostEqual(catalog.expected_score_at(10, table), 0.2)
        self.assertAlmostEqual(catalog.expected_score_at(55, table), 0.3)
        self.assertAlmostEqual(catalog.expected_score_at(1, table), 0.2)
        self.assertAlmostEqual(catalog.expected_score_at(1000, table), 0.4)
        self.assertAlmostEqual(catalog.length_adjusted_z(0.5, 10, table), 3.0)
        self.assertIsNone(catalog.length_adjusted_z(0.5, 10, None))
        self.assertIsNone(catalog.length_adjusted_z(0.5, 10, {"points": [[10, 0.0]]}))
        self.assertIsNone(catalog.length_adjusted_z("x", 10, table))

    def test_bands_and_bounds(self):
        self.assertEqual(catalog.classify_score_band(0.5, None), "unknown")
        self.assertEqual(catalog.classify_score_band(0.5, 1.0), "uncalibrated")
        bands = {"high": 4.0, "medium": 2.0}
        self.assertEqual(catalog.classify_score_band(1.0, 3.0, bands), "high")
        self.assertEqual(catalog.classify_score_band(1.0, 1.0, bands), "medium")
        self.assertEqual(catalog.classify_score_band(0.5, 1.0, bands), "low")

    def test_score_axes_report_disagreement_and_order_unchanged(self):
        # Short entry expected 0.4 at length 10; long entry expected 0.2 at length 200.
        table = catalog.fit_length_expectation([[10, 0.4]] * 10 + [[200, 0.2]] * 10)
        entries = [{"name": "short", "score": 0.5, "length": 10},
                   {"name": "long", "score": 0.4, "length": 200}]
        report = catalog.score_axes_report(entries, table=table, bands={"high": 2.0, "medium": 1.0})
        self.assertAlmostEqual(report["items"]["short"]["score_z"], 0.5)
        self.assertAlmostEqual(report["items"]["long"]["score_z"], 2.0)
        self.assertEqual(report["items"]["short"]["rank_score"], 1)
        self.assertEqual(report["items"]["long"]["rank_z"], 1)
        self.assertEqual(report["items"]["short"]["axis_band"], "medium")
        self.assertEqual(report["items"]["long"]["axis_band"], "high")
        self.assertTrue(report["disagreement"])
        self.assertEqual(report["band_counts"]["uncalibrated"], 0)
        uncalibrated = catalog.score_axes_report(entries, table=table)
        self.assertEqual(uncalibrated["items"]["short"]["axis_band"], "uncalibrated")
        no_table = catalog.score_axes_report(entries, table=None, bands={"high": 1.0, "medium": 0.0})
        self.assertIsNone(no_table["items"]["short"]["score_z"])
        self.assertEqual(no_table["items"]["short"]["axis_band"], "unknown")
        self.assertFalse(no_table["disagreement"])
        agreed = catalog.score_axes_report(
            [{"name": "short", "score": 0.9, "length": 10}, {"name": "long", "score": 0.4, "length": 200}],
            table=table)
        self.assertFalse(agreed["disagreement"])

    def test_sample_store_is_bounded_and_local(self):
        samples = catalog.load_score_samples()
        self.assertEqual(samples, [])
        self.assertFalse(catalog.record_score_samples([["x", 1.0]]))
        for index in range(300):
            catalog.record_score_samples([[10 + index % 3, 0.1 + 0.001 * index]])
        stored = catalog.load_score_samples()
        catalog.record_score_samples([[1, 0.1]] * 300)
        stored = catalog.load_score_samples()
        self.assertEqual(len(stored), catalog.SCORE_AXES_MAX_SAMPLES)
        text = (self.state / catalog.SCORE_AXES_SAMPLES_FILE).read_text(encoding="utf-8")
        self.assertNotIn("tool", text)

    def test_policy_settings_validation(self):
        policy = router._policy({})
        self.assertFalse(policy.score_axes)
        self.assertIsNone(policy.score_bands)
        self.assertIsNone(policy.tool_adjust)
        self.assertFalse(policy.content_key_order)
        ok = router._policy({"score_axes": True, "score_bands": {"high": 3.0, "medium": 1.0},
                             "content_key_order": True,
                             "tool_adjust": {"enabled": True, "max_neighbors": 8, "max_rank_drop": 2,
                                             "max_score_drop_ratio": 0.2, "vote_weight": 0.5}})
        self.assertTrue(ok.score_axes)
        self.assertEqual(ok.score_bands, {"high": 3.0, "medium": 1.0})
        self.assertTrue(ok.tool_adjust["enabled"])
        self.assertEqual(ok.tool_adjust["max_neighbors"], 8)
        self.assertTrue(ok.content_key_order)
        self.assertIsNone(router._policy({"tool_adjust": False}).tool_adjust)
        self.assertIsNone(router._policy({"tool_adjust": {"enabled": False}}).tool_adjust)
        for bad in ({"score_axes": 1}, {"score_bands": {"high": 1.0}},
                    {"score_bands": {"high": 1.0, "medium": 2.0}},
                    {"score_bands": {"high": 1.0, "medium": 0.5, "low": 0.1}},
                    {"content_key_order": "yes"},
                    {"tool_adjust": True}, {"tool_adjust": {"enabled": "yes"}},
                    {"tool_adjust": {"enabled": True, "unknown": 1}},
                    {"tool_adjust": {"enabled": True, "max_neighbors": 0}},
                    {"tool_adjust": {"enabled": True, "max_rank_drop": 11}},
                    {"tool_adjust": {"enabled": True, "max_score_drop_ratio": 2}},
                    {"tool_adjust": {"enabled": True, "vote_weight": -1}}):
            with self.subTest(bad=bad), self.assertRaises(SettingError):
                router._policy(bad)


class ScoreAxesRouterTests(_RouterHarness):
    def setUp(self):
        super().setUp()
        self.settings = {
            "catalog": [
                {"name": "short.tool", "description": "a" * 10},
                {"name": "long.tool", "description": LONG_DESCRIPTION},
            ],
            "score_axes": True,
            "score_bands": {"high": 2.0, "medium": 1.0},
            "telemetry": True,
            "report_detail": True,
        }
        self.query_vector = [1.0, 0.0]
        self.vectors = [[1.0, 0.0], [1.0, 0.0]]
        self.rerank_scores = {"short.tool": 0.5, "long.tool": 0.4}

    def _route(self):
        with patch.object(catalog, "document_vectors", lambda *a, **k: [list(v) for v in self.vectors]):
            return self.submit("도구를 찾아줘")

    def test_without_samples_z_is_null_and_order_is_unchanged(self):
        out = self._route()
        payload, _ = json.JSONDecoder().raw_decode(out.message.split("as data: ", 1)[1])
        self.assertEqual([item["name"] for item in payload], ["short.tool", "long.tool"])
        self.assertIsNone(payload[0]["score_z"])
        self.assertEqual(payload[0]["axis_band"], "unknown")
        self.assertEqual(payload[0]["len_chars"], 10)
        self.assertEqual(payload[1]["len_chars"], 199)
        telemetry = self.telemetry()
        self.assertEqual(telemetry["score_axes"]["z_items"], 0)
        self.assertFalse(telemetry["score_axes"]["disagreement"])
        self.assertNotIn("score and z ranks differ", out.message)

    def test_with_samples_z_band_disagreement_and_regression_when_off(self):
        catalog.record_score_samples([[10, 0.4]] * 10 + [[199, 0.2]] * 10)
        out = self._route()
        payload, _ = json.JSONDecoder().raw_decode(out.message.split("as data: ", 1)[1])
        self.assertEqual([item["name"] for item in payload], ["short.tool", "long.tool"])
        self.assertAlmostEqual(payload[0]["score_z"], 0.5)
        self.assertAlmostEqual(payload[1]["score_z"], 2.0)
        self.assertEqual(payload[0]["axis_band"], "medium")
        self.assertEqual(payload[1]["axis_band"], "high")
        self.assertIn("score and z ranks differ", out.message)
        telemetry = self.telemetry()
        self.assertEqual(telemetry["score_axes"]["z_items"], 2)
        self.assertTrue(telemetry["score_axes"]["disagreement"])
        self.assertEqual(telemetry["score_axes"]["band_counts"], {"high": 1, "medium": 1, "low": 0,
                                                                   "unknown": 0, "uncalibrated": 0})

    def test_default_off_matches_explicit_false(self):
        default_settings = {key: value for key, value in self.settings.items()
                            if key not in ("score_axes", "score_bands", "telemetry", "report_detail")}
        self.settings = default_settings
        off = self._route().message
        self.settings = {**default_settings, "score_axes": False, "score_bands": {"high": 2.0, "medium": 1.0}}
        explicit = self._route().message
        self.assertEqual(off, explicit)
        self.assertNotIn("score_z", off)


# --------------------------------------------------------------------------- 2-2 tool_adjust


class ToolAdjustTests(_Isolated):
    def test_guards_and_determinism(self):
        order = ["a", "b", "c", "d"]
        base_scores = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}
        query = [1.0, 0.0]
        vectors = {"a": [1.0, 0.0], "b": [0.99, 0.14], "c": [0.0, 1.0], "d": [0.0, 1.0]}
        first = catalog.apply_tool_adjust(order, base_scores, query, vectors,
                                          cfg={"max_neighbors": 16, "max_rank_drop": 1,
                                               "max_score_drop_ratio": 0.1, "vote_weight": 0.2})
        second = catalog.apply_tool_adjust(order, base_scores, query, vectors,
                                           cfg={"max_neighbors": 16, "max_rank_drop": 1,
                                                "max_score_drop_ratio": 0.1, "vote_weight": 0.2})
        self.assertEqual(first, second)
        new_order, info = first
        self.assertTrue(info["applied"])
        self.assertEqual(set(order), set(new_order))
        self.assertIsInstance(info["voted_neighbors"], int)
        self.assertIsInstance(info["changed_positions"], int)
        self.assertIsInstance(info["guard_blocked"], int)
        # No candidate drops more than max_rank_drop places.
        base_pos = {name: idx for idx, name in enumerate(order)}
        for idx, name in enumerate(new_order):
            self.assertLessEqual(idx - base_pos[name], 1)

    def test_zero_rank_drop_keeps_base_order_and_guard_blocks(self):
        order = ["a", "b", "c"]
        base_scores = {"a": 0.5, "b": 0.3, "c": 0.2}
        vectors = {"a": [1.0, 0.0], "b": [0.8, 0.6], "c": [0.8, 0.6]}
        new_order, info = catalog.apply_tool_adjust(
            order, base_scores, [1.0, 0.0], vectors,
            cfg={"max_neighbors": 16, "max_rank_drop": 0, "max_score_drop_ratio": 0.0, "vote_weight": 1.0})
        self.assertEqual(new_order, order)
        self.assertGreater(info["guard_blocked"], 0)
        # Missing vectors or fewer than two candidates: no adjustment.
        _, missing = catalog.apply_tool_adjust(order, base_scores, [1.0, 0.0], {"a": [1.0, 0.0]})
        self.assertFalse(missing["applied"])
        _, single = catalog.apply_tool_adjust(["a"], {"a": 1.0}, [1.0, 0.0], vectors)
        self.assertFalse(single["applied"])
        no_votes, none = catalog.apply_tool_adjust(
            order, base_scores, [0.0, 1.0], {"a": [1.0, 0.0], "b": [1.0, 0.0], "c": [1.0, 0.0]})
        self.assertFalse(none["applied"])
        self.assertEqual(no_votes, order)

    def test_ranked_candidates_default_off_and_on(self):
        records, examples = catalog.entries_with_examples({"catalog": [
            {"name": "a.tool", "description": "alpha tool for orders"},
            {"name": "b.tool", "description": "beta tool for calendar"},
            {"name": "c.tool", "description": "gamma tool for vault"},
        ]})
        query_vector = [1.0, 0.0]
        vectors = [[1.0, 0.0], [0.6, 0.8], [0.6, 0.8]]

        class _Client:
            def embed(self, texts, *, query=False):
                return [list(query_vector)]

        with patch.object(catalog, "document_vectors", lambda *a, **k: [list(v) for v in vectors]):
            base_names, _ = catalog.ranked_candidates(_Client(), "도구를 찾아줘", records, examples=examples,
                                                      info={})
            info = {}
            names, _ = catalog.ranked_candidates(
                _Client(), "도구를 찾아줘", records, examples=examples, info=info,
                tool_adjust={"enabled": True, **catalog.TOOL_ADJUST_DEFAULTS})
            info_off = {}
            off_names, _ = catalog.ranked_candidates(
                _Client(), "도구를 찾아줘", records, examples=examples, info=info_off,
                tool_adjust={"enabled": False, **catalog.TOOL_ADJUST_DEFAULTS})
        self.assertEqual(off_names, base_names)
        self.assertNotIn("tool_adjust", info_off)
        self.assertEqual(set(names), set(base_names))
        self.assertIn("tool_adjust", info)
        self.assertEqual(set(info["tool_adjust"]), {"applied", "voted_neighbors", "changed_positions",
                                                    "guard_blocked"})


class ToolAdjustRouterTests(_RouterHarness):
    def test_tool_adjust_meta_is_numeric_only(self):
        self.settings = {
            "catalog": [
                {"name": "a.tool", "description": "alpha tool for orders"},
                {"name": "b.tool", "description": "beta tool for calendar"},
                {"name": "c.tool", "description": "gamma tool for vault"},
            ],
            "tool_adjust": {"enabled": True, "max_neighbors": 8, "max_rank_drop": 1,
                            "max_score_drop_ratio": 0.1, "vote_weight": 0.2},
            "telemetry": True,
        }
        self.query_vector = [1.0, 0.0]
        self.vectors = [[1.0, 0.0], [0.6, 0.8], [0.6, 0.8]]
        with patch.object(catalog, "document_vectors", lambda *a, **k: [list(v) for v in self.vectors]):
            out = self.submit("도구를 찾아줘")
        self.assertFalse(out.failed)
        meta = self.telemetry()
        self.assertIn("tool_adjust", meta)
        self.assertEqual(set(meta["tool_adjust"]), {"applied", "voted_neighbors", "changed_positions",
                                                    "guard_blocked"})
        for key, value in meta["tool_adjust"].items():
            if key == "applied":
                self.assertIsInstance(value, bool)
            else:
                self.assertIsInstance(value, int)

    def test_tool_adjust_off_is_identical_to_v0160(self):
        self.settings = {"catalog": [
            {"name": "a.tool", "description": "alpha tool for orders"},
            {"name": "b.tool", "description": "beta tool for calendar"},
        ], "telemetry": True}
        self.vectors = [[1.0, 0.0], [0.6, 0.8]]
        with patch.object(catalog, "document_vectors", lambda *a, **k: [list(v) for v in self.vectors]):
            first = self.submit("도구를 찾아줘").message
            self.settings = {**self.settings, "tool_adjust": False}
            second = self.submit("도구를 찾아줘").message
        self.assertEqual(first, second)
        self.assertNotIn("tool_adjust", self.telemetry())


# --------------------------------------------------------------------------- 2-3 content key order


class ContentKeyOrderTests(_Isolated):
    def test_content_key_depends_only_on_content(self):
        raw_a = json.dumps({"name": "a.tool", "description": "one"})
        raw_b = json.dumps({"name": "b.tool", "description": "one"})
        self.assertEqual(catalog.entry_content_key("a.tool", raw_a), catalog.entry_content_key("a.tool", raw_a))
        self.assertNotEqual(catalog.entry_content_key("a.tool", raw_a), catalog.entry_content_key("b.tool", raw_b))
        self.assertNotEqual(catalog.entry_content_key("a.tool", raw_a, examples=["x"]),
                            catalog.entry_content_key("a.tool", raw_a))
        self.assertNotEqual(catalog.entry_content_key("a.tool", raw_a, body="text"),
                            catalog.entry_content_key("a.tool", raw_a))
        keys = catalog.content_keys({"a.tool": raw_a}, examples={"a.tool": ["x"]})
        self.assertRegex(keys["a.tool"], r"^[0-9a-f]{64}$")

    def test_ranked_candidates_order_invariant_to_catalog_array_and_ties(self):
        entries = [
            {"name": "tool.b", "description": "second tool for orders"},
            {"name": "tool.a", "description": "first tool for orders"},
            {"name": "tool.c", "description": "third tool for calendar"},
        ]
        # Equal vectors and equal lexical scores create ties at every stage.
        query_vector = [1.0, 0.0]
        vectors = [[1.0, 0.0]] * 3

        class _Client:
            def embed(self, texts, *, query=False):
                return [list(query_vector)]

        def run(order_indices, *, content_key_order):
            settings = {"catalog": [entries[i] for i in order_indices]}
            records, examples = catalog.entries_with_examples(settings)
            with patch.object(catalog, "document_vectors", lambda *a, **k: [list(v) for v in vectors]):
                names, _ = catalog.ranked_candidates(
                    _Client(), "orders", records, examples=examples, lexical_query="orders",
                    content_key_order=content_key_order, info={})
            return names

        baseline_on = run([0, 1, 2], content_key_order=True)
        rng = random.Random(7)
        for _ in range(10):
            order = [0, 1, 2]
            rng.shuffle(order)
            self.assertEqual(run(order, content_key_order=True), baseline_on)
        baseline_off = run([0, 1, 2], content_key_order=False)
        differing = {tuple(run(order, content_key_order=False)) for order in
                     ([0, 1, 2], [2, 0, 1], [1, 2, 0])}
        self.assertGreater(len(differing), 1)
        self.assertEqual(baseline_off, run([0, 1, 2], content_key_order=False))
        # The content-key order is the content key ascending (hash) with name tie-break.
        records = catalog.entries({"catalog": entries})
        keys = catalog.content_keys(records)
        self.assertEqual(baseline_on, sorted(keys, key=lambda name: (keys[name], name)))

    def test_fusion_ties_and_exact_name_multi_match_use_tie_keys(self):
        keys = {"a": "f" * 64, "b": "0" * 64}
        lex = {"a": 1.0, "b": 1.0}
        dense = {"a": 0.5, "b": 0.5}
        order, scores = catalog.fusion_order_scores(["a", "b"], dense, lex, fusion="rrf", tie_keys=keys)
        self.assertEqual(order, ["b", "a"])
        order2, _ = catalog.fusion_order_scores(["b", "a"], dense, lex, fusion="rrf", tie_keys=keys)
        self.assertEqual(order2, ["b", "a"])
        boosted, _ = catalog.apply_usage_boost(["a", "b"], {"a": 1.0, "b": 1.0}, {"a": 1, "b": 1},
                                              cap=0.06, tie_keys=keys)
        self.assertEqual(boosted, ["b", "a"])
        matched = catalog.match_exact_names("use a.tool or b.tool now",
                                            {"a.tool": "{}", "b.tool": "{}"},
                                            tie_keys={"a.tool": "f", "b.tool": "0"})
        self.assertEqual(matched, ["b.tool", "a.tool"])

    def test_order_invariance_report(self):
        report = evaluate.evaluate_tool_retrieval(permutations=10)
        block = report["order_invariance"]
        self.assertEqual(block["shuffles"], evaluate.TOOL_RETRIEVAL_ORDER_SHUFFLES)
        self.assertEqual(block["seed"], evaluate.TOOL_RETRIEVAL_ORDER_SEED)
        self.assertTrue(block["content_key_order_on"]["invariant"])
        self.assertEqual(block["content_key_order_on"]["mismatches"], 0)

    def test_tool_retrieval_order_stable_with_content_key_order_under_shuffle(self):
        section = json.loads(evaluate.DEFAULT_DATASET.read_text(encoding="utf-8"))["tool_retrieval"]
        records, examples = catalog.entries_with_examples({"catalog": section["catalog"]})
        cases = section["hybrid_cases"]
        reference = [evaluate._tool_retrieval_order(records, examples, case, fusion="rrf",
                                                    content_key_order=True) for case in cases]
        rng = random.Random(11)
        for _ in range(10):
            names = list(records)
            rng.shuffle(names)
            shuffled = {name: records[name] for name in names}
            ex = {name: examples[name] for name in names if name in examples}
            got = [evaluate._tool_retrieval_order(shuffled, ex, case, fusion="rrf",
                                                  content_key_order=True) for case in cases]
            self.assertEqual(got, reference)


# --------------------------------------------------------------------------- 2-4 truncation


class TruncationMonotonicityTests(_Isolated):
    def test_report_block_is_prefix_preserving_and_reproducible(self):
        first = evaluate.evaluate_tool_retrieval(permutations=10)
        second = evaluate.evaluate_tool_retrieval(permutations=10)
        self.assertEqual(first, second)
        block = first["truncation_monotonicity"]
        self.assertEqual(block["k_values"], [25, 20, 10, 5])
        self.assertEqual(block["m_values"], [1, 5])
        self.assertEqual(block["prefix_mismatches"], [])
        self.assertTrue(block["prefix_preserving"])
        self.assertEqual(block["nonmonotone_count"], len(block["nonmonotone_cases"]))
        self.assertEqual(block["adjust_nonmonotone_count"], len(block["adjust_nonmonotone_cases"]))

    def test_plain_top1_and_prefix_and_min_score_cut_order(self):
        section = json.loads(evaluate.DEFAULT_DATASET.read_text(encoding="utf-8"))["tool_retrieval"]
        records, examples = catalog.entries_with_examples({"catalog": section["catalog"]})
        for case in section["hybrid_cases"]:
            full = evaluate._tool_retrieval_order(records, examples, case, fusion="rrf")
            self.assertEqual(evaluate._tool_retrieval_order(records, examples, case, fusion="rrf",
                                                            limit_k=5)[:1], full[:1])
            self.assertEqual(evaluate._tool_retrieval_order(records, examples, case, fusion="rrf",
                                                            limit_k=5)[:5], full[:5])
        # Raising min_score only removes rows below the cut; it never reorders survivors.
        names = list(records)
        scored = [(idx, 0.9 - 0.1 * idx) for idx in range(len(names))]
        kept_low, _ = catalog.filter_reranked(names, scored, min_score=0.0, max_results=10)
        kept_high, _ = catalog.filter_reranked(names, scored, min_score=0.5, max_results=10)
        self.assertEqual([name for name, _ in kept_high],
                         [name for name, _ in kept_low if _ >= 0.5])
        self.assertEqual(kept_low[:1], kept_high[:1])


# --------------------------------------------------------------------------- evaluate --bandit-reward


class BanditRewardReportTests(_Isolated):
    def test_report_and_cli(self):
        report = evaluate.evaluate_bandit_reward()
        self.assertEqual(report["schema"], "avdr.bandit-reward/1")
        self.assertTrue(report["all_pass"])
        self.assertEqual(report["group_example"]["ratios"], [0.5, 1.5])
        self.assertTrue(report["legacy_equivalence"]["equivalent"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = evaluate.main(["--bandit-reward"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["schema"], "avdr.bandit-reward/1")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                evaluate.main(["--bandit-reward", "--alphas", "0.5", "--compare-fusion", "x.json"])


# --------------------------------------------------------------------------- router bandit flow


class RouterBanditRewardFlowTests(_RouterHarness):
    def test_relative_receipts_are_completed_and_redeemed_end_to_end(self):
        self.settings = {
            "bandit": {"enabled": True, "reward_model": "relative_usd_latency", "min_group": 2,
                       "lambda_cost": 0.1, "lambda_latency": 0.1},
            "cost_prices": {model: {"input": 1.0, "output": 0.0} for model in (JEV, GEMINI, EMBED, RERANK)},
            "catalog": [{"name": "orders.lookup", "description": "Check purchase orders and stock."}],
        }
        receipts = []
        for _ in range(2):
            outcome = self.submit("회의 안내문을 작성해 줘", ("write", 0.95))
            self.assertFalse(outcome.failed)
            token = outcome.message.split("[feedback: ", 1)[1].split("]", 1)[0]
            receipts.append(token)
        with closing(sqlite3.connect(self.state / "bandit.sqlite3")) as db:
            rows = db.execute("SELECT group_digest, cost_usd, tool_cost_usd, latency_ms, stage_ms"
                              " FROM reward_groups").fetchall()
            completed = db.execute("SELECT completed FROM pending_feedback").fetchall()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][0], rows[1][0])
        for row in rows:
            self.assertGreater(row[1], 0.0)
            self.assertEqual(row[2], 0.0)
            # Windows' timer granularity can round a very short stage to 0.0 ms.
            self.assertIsInstance(row[3], float)
            self.assertGreaterEqual(row[3], 0.0)
            self.assertIsInstance(json.loads(row[4]), dict)
            self.assertTrue(json.loads(row[4]))
        self.assertEqual([row[0] for row in completed], [1, 1])
        self.assertNotIn("회의".encode("utf-8"), (self.state / "bandit.sqlite3").read_bytes())
        selector = Bandit(bandit.load_config(self.settings))
        for receipt in receipts:
            self.assertTrue(selector.submit_feedback(receipt, correct=True))
            self.assertEqual(selector.last_feedback["reward_shaping"], "applied")

    def test_legacy_bandit_flow_is_unchanged(self):
        self.settings = {
            "bandit": {"enabled": True},
            "catalog": [{"name": "orders.lookup", "description": "Check purchase orders and stock."}],
        }
        outcome = self.submit("회의 안내문을 작성해 줘", ("write", 0.95))
        receipt = outcome.message.split("[feedback: ", 1)[1].split("]", 1)[0]
        with closing(sqlite3.connect(self.state / "bandit.sqlite3")) as db:
            tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertEqual(tables, {"arm_feedback", "pending_feedback"})
        self.assertTrue(Bandit().submit_feedback(receipt, correct=True))
        self.assertEqual(Bandit().stats()[JEV]["pulls"] + Bandit().stats()[GEMINI]["pulls"], 1)


if __name__ == "__main__":
    unittest.main()

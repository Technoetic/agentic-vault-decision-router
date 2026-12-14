"""v0.12.0 measurement additions: profile fitting, shadow OPE and confidence sequences.

Everything here is opt-in or report-only. The default routing path must not
write a shadow log, explore, or change its host-visible message.
"""

import contextlib
import io
import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from decision_router import calibration, evaluate, fit_profile, monitor, router, shadow
from decision_router.calibration import SettingError
from decision_router.providers import GEMINI, JEV


def _overconfident_rows(count=300, seed=1):
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        score = 0.55 + 0.44 * rng.random()
        true_p = 1.0 / (1.0 + math.exp(-math.log(score / (1.0 - score)) / 2.0))
        rows.append([score, int(rng.random() < true_p)])
    return rows


class FitProfileTests(unittest.TestCase):
    def test_selects_a_candidate_and_emits_a_valid_profile(self):
        rows = _overconfident_rows()
        result = fit_profile.fit_profile(rows)
        self.assertTrue(result["accepted"], result["reason"])
        self.assertEqual([c["method"] for c in result["candidates"]],
                         ["beta", "platt", "temperature", "isotonic"])
        selected = result["selected"]
        self.assertLess(selected["validation"]["log_loss"],
                        result["identity_validation"]["log_loss"])
        self.assertLessEqual(selected["validation"]["brier"],
                             result["identity_validation"]["brier"])
        bins = result["apply"]["calibration"]["models"][JEV]
        loaded = calibration.load_config(result["apply"])
        self.assertEqual(loaded.profiles[JEV], bins)
        self.assertLessEqual(len(bins), calibration.MAX_BINS)
        self.assertEqual(result["profile"]["data_sha256"], result["data_sha256"])
        self.assertEqual(result["split"]["train"] + result["split"]["validation"], len(rows))
        # The hash binds the exact chronological rows.
        changed = [list(row) for row in rows]
        changed[0][1] = 1 - changed[0][1]
        self.assertNotEqual(fit_profile.data_sha256(fit_profile.validate_pairs(changed)),
                            result["data_sha256"])

    def test_brier_decomposition_identity_and_net_benefit(self):
        predictions = [0.9, 0.9, 0.6, 0.6, 0.6]
        labels = [1, 0, 1, 1, 0]
        decomposition = fit_profile.brier_decomposition(predictions, labels)
        self.assertAlmostEqual(
            decomposition["brier"],
            decomposition["reliability"] - decomposition["resolution"]
            + decomposition["uncertainty"], places=7)
        benefit = fit_profile.net_benefit(predictions, labels, 0.8)
        self.assertEqual((benefit["accepted"], benefit["accepted_correct"],
                          benefit["accepted_wrong"]), (2, 1, 1))
        self.assertAlmostEqual(benefit["net_benefit"], 1 / 5 - 1 / 5 * 4)
        self.assertAlmostEqual(benefit["accepted_error_rate"], 0.5)

    def test_guards_and_identity_rejection(self):
        self.assertEqual(fit_profile.fit_profile([[0.9, 1]] * 10)["reason"], "too_few_rows")
        rare = [[0.9, 1]] * 97 + [[0.6, 0]] * 3
        self.assertEqual(fit_profile.fit_profile(rare)["reason"], "too_few_rows_in_a_class")
        # A constant score whose label rate equals the score is already
        # calibrated; no candidate may beat identity on both proper scores.
        calibrated = [[0.8, 1], [0.8, 1], [0.8, 1], [0.8, 1], [0.8, 0]] * 20
        result = fit_profile.fit_profile(calibrated)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "no_candidate_beats_identity_on_validation")
        self.assertIsNone(result["apply"])

    def test_cli_and_invalid_input_do_not_echo_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pairs.json"
            path.write_text(json.dumps(_overconfident_rows()), encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = fit_profile.main([str(path)])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(output.getvalue())["accepted"])
            path.write_text('[["secret-marker", true]]', encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = fit_profile.main([str(path)])
            self.assertEqual(code, 2)
            self.assertNotIn("secret-marker", output.getvalue())


class ShadowDecisionTests(unittest.TestCase):
    def test_config_validation(self):
        self.assertIsNone(shadow.load_config({}))
        self.assertIsNone(shadow.load_config({"shadow_policy": {"enabled": False, "epsilon": 9}}))
        config = shadow.load_config({"shadow_policy": {"enabled": True, "threshold": 0.7,
                                                       "epsilon": 0.1, "band": 0.1}})
        self.assertEqual((config.threshold, config.epsilon, config.band), (0.7, 0.1, 0.1))
        for bad in ({"enabled": True, "threshold": 0}, {"enabled": True, "epsilon": 0.6},
                    {"enabled": True, "band": -0.1}, {"enabled": True, "extra": 1},
                    {"enabled": "yes"}):
            with self.subTest(bad=bad), self.assertRaises(SettingError):
                shadow.load_config({"shadow_policy": bad})

    def test_pure_shadow_and_boundary_exploration_propensities(self):
        pure = shadow.decide(strength=0.75, current_threshold=0.8, candidate_threshold=0.7,
                             epsilon=0.0, band=0.1)
        self.assertEqual((pure["logging_action"], pure["candidate_action"],
                          pure["propensity"], pure["explored"]),
                         ("escalate", "accept", 1.0, False))
        explored = shadow.decide(strength=0.75, current_threshold=0.8, candidate_threshold=0.7,
                                 epsilon=0.1, band=0.1, draw=0.05)
        self.assertEqual((explored["logging_action"], explored["propensity"],
                          explored["explored"]), ("accept", 0.1, True))
        kept = shadow.decide(strength=0.75, current_threshold=0.8, candidate_threshold=0.7,
                             epsilon=0.1, band=0.1, draw=0.5)
        self.assertEqual((kept["logging_action"], kept["propensity"]), ("escalate", 0.9))
        outside = shadow.decide(strength=0.55, current_threshold=0.8, candidate_threshold=0.5,
                                epsilon=0.1, band=0.1, draw=0.0)
        self.assertEqual((outside["logging_action"], outside["candidate_action"],
                          outside["propensity"], outside["eligible"]),
                         ("escalate", "accept", 1.0, False))
        margin = shadow.decide(strength=0.95, current_threshold=0.8, candidate_threshold=0.7,
                               margin_trigger=True, epsilon=0.1, band=0.1, draw=0.0)
        self.assertEqual((margin["logging_action"], margin["candidate_action"]),
                         ("escalate", "escalate"))

    def test_record_is_allowlisted_and_content_free(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {"AVDR_STATE_DIR": folder}):
                written = shadow.record_shadow({
                    "event_id": "a" * 32, "model": JEV, "strength": 0.75, "margin": 0.5,
                    "current_threshold": 0.8, "candidate_threshold": 0.7,
                    "logging_action": "escalate", "candidate_action": "accept",
                    "propensity": 0.9, "explored": False, "epsilon": 0.1, "band": 0.1,
                    "agreed": True, "meta_verified": True,
                    "prompt": "secret-marker", "answer": "secret-marker",
                })
                self.assertTrue(written)
                text = (Path(folder) / "shadow.jsonl").read_text(encoding="utf-8")
                self.assertNotIn("secret-marker", text)
                row = json.loads(text)
                self.assertEqual(row["schema"], shadow.SCHEMA)
                self.assertNotIn("prompt", row)


class OffPolicyTests(unittest.TestCase):
    def test_ips_snips_and_doubly_robust_with_supplied_mu(self):
        rows = [
            {"logging_action": "escalate", "candidate_action": "accept", "propensity": 0.9,
             "reward": 0.0, "mu_candidate": 0.8, "mu_logging": 0.2},
            {"logging_action": "accept", "candidate_action": "accept", "propensity": 0.1,
             "reward": 1.0, "mu_candidate": 0.8, "mu_logging": 0.8},
            {"logging_action": "accept", "candidate_action": "accept", "propensity": 1.0,
             "reward": 1.0, "mu_candidate": 0.9, "mu_logging": 0.9},
        ]
        result = shadow.off_policy_evaluation(rows)
        self.assertEqual(result["reason"], "estimated")
        self.assertAlmostEqual(result["ips"], (10.0 + 1.0) / 3)
        self.assertAlmostEqual(result["snips"], 1.0)
        self.assertAlmostEqual(result["doubly_robust"],
                               (0.8 + (0.8 + 10 * 0.2) + (0.9 + 0.1)) / 3)
        self.assertEqual(result["reward_model"], "supplied")
        clipped = shadow.off_policy_evaluation(rows, clip_weight=2.0)
        self.assertAlmostEqual(clipped["ips"], 1.0)
        self.assertEqual(clipped["max_weight"], 2.0)

    def test_deterministic_counterfactual_is_unsupported_not_estimated(self):
        rows = [{"logging_action": "escalate", "candidate_action": "accept",
                 "propensity": 1.0, "reward": 1.0, "strength": 0.75}]
        result = shadow.off_policy_evaluation(rows)
        self.assertEqual(result["reason"], "unsupported_counterfactual_rows")
        self.assertIsNone(result["ips"])
        self.assertEqual(result["unsupported"], 1)

    def test_cross_fitted_reward_model(self):
        rows = []
        for index in range(40):
            accept = index % 2 == 0
            rows.append({
                "logging_action": "accept" if accept else "escalate",
                "candidate_action": "accept",
                "propensity": 0.5,
                "reward": 1.0 if accept else 0.0,
                "strength": 0.75,
            })
        result = shadow.off_policy_evaluation(rows)
        self.assertEqual(result["reward_model"], "cross_fitted_strength_bin_action")
        self.assertAlmostEqual(result["ips"], 1.0)
        self.assertAlmostEqual(result["doubly_robust"], 1.0)


class _StubClient:
    def __init__(self, confidence=0.75):
        self.calls = []
        self.confidence = confidence

    def decide(self, model, state, questions):
        self.calls.append(model)
        qid, question = next(iter(questions.items()))
        choice = next(iter(question["criteria"]))
        return {qid: {"type": "choice", "choice": choice, "confidence": self.confidence}}


class ShadowRouterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        self.config = self.state / "config.json"
        env = patch.dict(os.environ, {"AVDR_CONFIG": str(self.config),
                                      "AVDR_STATE_DIR": tmp.name,
                                      "BIZROUTER_API_KEY": "unit-test"})
        env.start()
        self.addCleanup(env.stop)
        self.client = _StubClient()

    def _route(self, settings):
        self.config.write_text(json.dumps(settings), encoding="utf-8")
        with patch.object(router, "Client", return_value=self.client):
            return router.route("회의 안내문을 작성해 줘")

    def _shadow_rows(self):
        path = self.state / "shadow.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_default_writes_no_shadow_log(self):
        outcome = self._route({})
        self.assertEqual(self.client.calls, [JEV, GEMINI])
        self.assertNotIn("[shadow:", outcome.message)
        self.assertEqual(self._shadow_rows(), [])

    def test_pure_shadow_logs_candidate_without_changing_routing(self):
        outcome = self._route({"shadow_policy": {"enabled": True, "threshold": 0.7,
                                                 "epsilon": 0.0, "band": 0.1}})
        self.assertEqual(self.client.calls, [JEV, GEMINI])
        rows = self._shadow_rows()
        self.assertEqual(len(rows), 1)
        self.assertIn("[shadow: " + rows[0]["event_id"] + "]", outcome.message)
        self.assertEqual((rows[0]["logging_action"], rows[0]["candidate_action"],
                          rows[0]["propensity"], rows[0]["explored"]),
                         ("escalate", "accept", 1.0, False))
        self.assertTrue(rows[0]["agreed"])

    def test_exploration_can_take_the_candidate_action(self):
        with patch.object(shadow.secrets, "randbelow", return_value=0):
            outcome = self._route({"shadow_policy": {"enabled": True, "threshold": 0.7,
                                                     "epsilon": 0.5, "band": 0.1}})
        self.assertEqual(self.client.calls, [JEV])
        self.assertIn("[shadow:", outcome.message)
        row = self._shadow_rows()[0]
        self.assertEqual((row["logging_action"], row["candidate_action"],
                          row["propensity"], row["explored"]),
                         ("accept", "accept", 0.5, True))


class MonitorTests(unittest.TestCase):
    def test_incremental_matches_batch_and_interval_shrinks(self):
        values = [0] * 100
        sequence = monitor.BettingConfidenceSequence(0.05)
        widths = []
        for index, value in enumerate(values):
            sequence.update(value)
            if index in (9, 99):
                lower, upper = sequence.interval()
                widths.append(upper - lower)
        self.assertLess(widths[1], widths[0])
        batch = monitor.summarize_sequence(values, alpha=0.05)
        self.assertAlmostEqual(batch["lower"], sequence.interval()[0])
        self.assertAlmostEqual(batch["upper"], sequence.interval()[1])
        self.assertEqual(batch["mean"], 0.0)
        self.assertLess(batch["upper"], 0.05)

    def test_alert_and_alpha_split(self):
        rows = ([[1, 1]] * 4 + [[0, 0]]) * 20
        result = monitor.summarize_rates(rows, alpha=0.05, error_target=0.5,
                                         escalation_target=0.9)
        self.assertEqual(result["per_sequence_alpha"], 0.025)
        self.assertTrue(result["error_rate"]["alert"])
        self.assertFalse(result["escalation_rate"]["alert"])

    def test_simultaneous_coverage_simulation(self):
        rng = random.Random(7)
        failures = 0
        trials = 100
        for _ in range(trials):
            sequence = monitor.BettingConfidenceSequence(0.05)
            covered = True
            for _ in range(60):
                sequence.update(int(rng.random() < 0.3))
                lower, upper = sequence.interval()
                if not lower <= 0.3 <= upper:
                    covered = False
                    break
            failures += not covered
        # Nominal simultaneous failure is at most 5%; allow simulation noise.
        self.assertLessEqual(failures, 12)

    def test_invalid_observations(self):
        with self.assertRaises(ValueError):
            monitor.summarize_sequence([0.5, 1.5])
        with self.assertRaises(ValueError):
            monitor.summarize_rates([[2, 0]])


class EvaluateCommandTests(unittest.TestCase):
    def _run(self, argv):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = evaluate.main(argv)
        return code, json.loads(output.getvalue())

    def test_ope_and_monitor_commands_read_json_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            ope_path = Path(folder) / "ope.jsonl"
            ope_path.write_text("\n".join(json.dumps(row) for row in [
                {"logging_action": "accept", "candidate_action": "accept",
                 "propensity": 1.0, "reward": 1.0, "strength": 0.9},
                {"logging_action": "escalate", "candidate_action": "accept",
                 "propensity": 0.9, "reward": 0.0, "strength": 0.75},
                {"logging_action": "accept", "candidate_action": "accept",
                 "propensity": 0.1, "reward": 1.0, "strength": 0.75},
            ]), encoding="utf-8")
            code, report = self._run(["--ope", str(ope_path)])
            self.assertEqual(code, 0)
            self.assertEqual(report["reason"], "estimated")

            monitor_path = Path(folder) / "monitor.json"
            monitor_path.write_text(json.dumps([[0, 1]] * 50), encoding="utf-8")
            code, report = self._run(["--monitor", str(monitor_path),
                                      "--error-target", "0.1"])
            self.assertEqual(code, 0)
            self.assertFalse(report["error_rate"]["alert"])
            self.assertEqual(report["escalation_rate"]["mean"], 1.0)

    def test_telemetry_confidence_sequences(self):
        events = ([{"threshold": 0.8, "escalated": True, "agreed": True}] * 30
                  + [{"threshold": 0.8, "escalated": False}] * 70
                  + [{"route": "tool_search", "escalated": True}] * 10)
        result = evaluate._telemetry_confidence_sequences(events)
        self.assertEqual(result["escalation_rate"]["n"], 100)
        self.assertEqual(result["escalation_rate"]["mean"], 0.3)
        self.assertEqual(result["review_disagreement_rate"]["n"], 30)
        self.assertEqual(result["review_disagreement_rate"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()

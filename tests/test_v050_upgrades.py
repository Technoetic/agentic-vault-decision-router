"""v0.5.0 upgrades: FrugalGPT cascade, MetaLLM bandit, LiteLLM fallback,
AutoMix meta-verification, and the Hybrid LLM quality dial."""

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from decision_router import bandit as bandit_mod
from decision_router import calibration, cache, evaluate, router
from decision_router.providers import GEMINI, JEV, WIZ, ProviderError, estimate_cost


def _choice_answer(choice="code", confidence=0.5, probs=None):
    return {"type": "choice", "choice": choice, "confidence": confidence,
            "probabilities": probs or {"code": 0.5, "write": 0.5}}


def _noul_answer(noul=0.9):
    return {"type": "noul", "noul": noul}


class FakeClient:
    """Decide stub with per-model failure injection and fake usage."""

    def __init__(self):
        self.calls = []
        self.confidence = 0.98
        self.fail_once = set()
        self.fail_always = set()
        self.last_usage = {"input_tokens": 1000, "output_tokens": 100}
        self.last_model = None

    def decide(self, model, state, questions):
        self.calls.append(model)
        if model in self.fail_always or model in self.fail_once:
            self.fail_once.discard(model)
            raise ProviderError("timeout")
        self.last_model = model
        qid, question = next(iter(questions.items()))
        if question["type"] == "score":
            return {qid: {"type": "score", "score": 1.8, "confidence": self.confidence}}
        if question["type"] == "noul":
            return {qid: {"type": "noul", "noul": 0.9}}
        return {qid: {"type": "choice", "choice": next(iter(question["criteria"])),
                      "confidence": self.confidence,
                      "probabilities": {k: (0.9 if i == 0 else 0.1)
                                        for i, k in enumerate(question["criteria"])}}}

    def embed(self, texts, *, query=False):
        return [[1.0, 0.0] for _ in texts]

    def rerank(self, query, documents):
        return list(reversed(range(len(documents))))


class CascadeTests(unittest.TestCase):
    def test_quality_dial_presets(self):
        self.assertEqual(calibration.load_config({}).quality_dial, "balanced")
        self.assertEqual(calibration.load_config({}).threshold, 0.8)
        self.assertEqual(calibration.load_config({}).max_escalations, 1)
        cost = calibration.load_config({"calibration": {"quality_dial": "cost"}})
        self.assertEqual((cost.threshold, cost.max_escalations), (0.6, 0))
        quality = calibration.load_config({"calibration": {"quality_dial": "quality"}})
        self.assertEqual((quality.threshold, quality.max_escalations), (0.9, 2))
        explicit = calibration.load_config(
            {"calibration": {"quality_dial": "cost", "threshold": 0.75, "max_escalations": 1}})
        self.assertEqual((explicit.threshold, explicit.max_escalations), (0.75, 1))
        with self.assertRaises(ValueError):
            calibration.load_config({"calibration": {"quality_dial": "fast"}})
        with self.assertRaises(ValueError):
            calibration.load_config({"calibration": {"max_escalations": 9}})

    def test_per_model_thresholds(self):
        cal = calibration.load_config(
            {"calibration": {"escalation_thresholds": {JEV: 0.9}}})
        weak = _choice_answer(confidence=0.85)
        self.assertTrue(calibration.should_escalate(weak, model=JEV, cal=cal))
        self.assertFalse(calibration.should_escalate(weak, model=GEMINI, cal=cal))

    def test_cost_budget_refuses_escalation(self):
        cal = calibration.load_config({"calibration": {"cost_budget": 1.0}})
        weak = _choice_answer(confidence=0.5)
        self.assertTrue(calibration.should_escalate(weak, model=JEV, cal=cal, spent=0.5))
        self.assertFalse(calibration.should_escalate(weak, model=JEV, cal=cal,
                                                     spent=0.9, next_cost=0.2))
        self.assertFalse(calibration.should_escalate(weak, model=JEV, cal=cal,
                                                     spent=1.0, next_cost=0.1))
        self.assertTrue(calibration.should_escalate(weak, model=JEV, cal=cal,
                                                    spent=1.0, next_cost=0.0))
        with self.assertRaises(ValueError):
            calibration.load_config({"calibration": {"cost_budget": -1.0}})

    def test_meta_score_prefers_certain_answer(self):
        cal = calibration.CalibrationConfig()
        diffuse = _choice_answer(confidence=0.6, probs={"code": 0.55, "write": 0.45})
        sharp = _choice_answer(confidence=0.6, probs={"code": 0.95, "write": 0.05})
        self.assertGreater(calibration.meta_score(sharp, JEV, cal),
                           calibration.meta_score(diffuse, JEV, cal))

    def test_arbitrate_keeps_agreement_contract(self):
        cal = calibration.CalibrationConfig()
        first = _noul_answer(0.9)
        second = _noul_answer(0.85)
        arb = calibration.arbitrate_cascade(first, second, first_model=JEV,
                                            second_model=GEMINI, cal=cal)
        self.assertTrue(arb["agreed"])
        self.assertTrue(arb["meta_verified"])
        self.assertEqual(arb["preferred"], GEMINI)

    def test_arbitrate_conflict_uses_meta_score(self):
        cal = calibration.CalibrationConfig()
        # First is sharp (high margin, low entropy); second is diffuse.
        first = _choice_answer(choice="code", confidence=0.6,
                               probs={"code": 0.95, "write": 0.05})
        second = _choice_answer(choice="write", confidence=0.6,
                                probs={"code": 0.45, "write": 0.55})
        arb = calibration.arbitrate_cascade(first, second, first_model=JEV,
                                            second_model=GEMINI, cal=cal)
        self.assertFalse(arb["agreed"])
        self.assertEqual(arb["preferred"], JEV)
        self.assertIn("first_meta_score", arb)
        self.assertIn("second_meta_score", arb)


class BanditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = patch.dict(os.environ, {"AVDR_STATE_DIR": self.tmp.name}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_disabled_by_default(self):
        self.assertIsNone(bandit_mod.load_config({}))
        self.assertIsNone(bandit_mod.load_config({"bandit": {"enabled": False}}))
        with self.assertRaises(ValueError):
            bandit_mod.load_config({"bandit": {"enabled": True, "cost_weight": 2.0}})

    def test_select_and_record_round_trip(self):
        cfg = bandit_mod.load_config({"bandit": {"enabled": True}})
        selector = bandit_mod.Bandit(cfg)
        arm = selector.select(rng=random.Random(0))
        self.assertIn(arm, (JEV, GEMINI))
        self.assertTrue(selector.record(arm, 1.0))
        self.assertFalse(selector.record("nope/model", 1.0))
        self.assertFalse(selector.record(arm, 1.5))
        stats = selector.stats()
        self.assertEqual(stats[arm]["pulls"], 1)
        # A fresh instance in the same state dir sees the persisted ledger.
        self.assertEqual(bandit_mod.Bandit(cfg).stats()[arm]["pulls"], 1)

    def test_reward_prefers_cheap_agreement(self):
        cfg = bandit_mod.BanditConfig(cost_weight=0.1)
        self.assertEqual(bandit_mod.bandit_reward(agreed=True, escalated=True,
                                                  first_model=JEV, cost_weight=cfg.cost_weight), 1.0)
        self.assertEqual(bandit_mod.bandit_reward(agreed=False, escalated=True,
                                                  first_model=JEV, cost_weight=cfg.cost_weight), 0.0)
        self.assertEqual(bandit_mod.bandit_reward(agreed=True, escalated=False,
                                                  first_model=GEMINI, cost_weight=cfg.cost_weight), 0.9)
        self.assertEqual(bandit_mod.bandit_reward(agreed=True, escalated=False,
                                                  first_model=JEV, cost_weight=cfg.cost_weight), 1.0)


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = patch.dict(os.environ, {"AVDR_STATE_DIR": self.tmp.name}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = FakeClient()

    def _policy(self, settings=None):
        return router._policy(settings or {})

    def test_transient_failure_falls_back_within_group(self):
        self.client.fail_once = {JEV}
        questions = {"task": {"type": "choice", "instructions": "x",
                              "criteria": {"code": "c", "write": "w"}}}
        answers, used, fell_back = router._decide_with_fallback(
            self.client, JEV, "state", questions, self._policy(), {})
        self.assertEqual(used, GEMINI)
        self.assertTrue(fell_back)
        self.assertEqual(self.client.calls, [JEV, GEMINI])
        self.assertEqual(answers["task"]["choice"], "code")

    def test_circuit_open_model_is_skipped(self):
        cache.circuit_record_failure("timeout", threshold=1, cooldown=300.0, name=GEMINI)
        self.assertTrue(cache.circuit_is_open(name=GEMINI))
        self.client.fail_once = {JEV}
        questions = {"task": {"type": "choice", "instructions": "x",
                              "criteria": {"code": "c", "write": "w"}}}
        with self.assertRaises(ProviderError):
            router._decide_with_fallback(self.client, JEV, "state", questions,
                                         self._policy(), {})
        self.assertEqual(self.client.calls, [JEV])

    def test_non_transient_error_does_not_fall_back(self):
        self.client.fail_always = {JEV}
        orig_decide = self.client.decide

        def _decide(model, state, questions):
            if model == JEV:
                raise ProviderError("authentication")
            return orig_decide(model, state, questions)

        self.client.decide = _decide
        questions = {"task": {"type": "choice", "instructions": "x",
                              "criteria": {"code": "c", "write": "w"}}}
        with self.assertRaises(ProviderError) as ctx:
            router._decide_with_fallback(self.client, JEV, "state", questions,
                                         self._policy(), {})
        self.assertEqual(ctx.exception.code, "authentication")

    def test_configured_fallback_order_and_allowed_fails(self):
        policy = self._policy({"fallback_models": [WIZ, GEMINI],
                               "circuit_allowed_fails": 2})
        self.assertEqual(policy.fallback_models, (WIZ, GEMINI))
        self.assertEqual(policy.circuit_allowed_fails, 2)
        with self.assertRaises(ValueError):
            self._policy({"fallback_models": ["nope/model"]})
        with self.assertRaises(ValueError):
            self._policy({"circuit_allowed_fails": 99})

    def test_estimate_cost(self):
        usage = {"input_tokens": 1_000_000, "output_tokens": 500_000}
        prices = {JEV: {"input": 2.0, "output": 4.0}}
        self.assertEqual(estimate_cost(JEV, usage, prices), 4.0)
        self.assertIsNone(estimate_cost(JEV, usage, {}))
        self.assertIsNone(estimate_cost(GEMINI, usage, prices))
        self.assertIsNone(estimate_cost(JEV, None, prices))


class RoutingV050Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = Path(self.tmp.name) / "config.json"
        self.env = patch.dict(os.environ, {"AVDR_CONFIG": str(self.config),
                                           "AVDR_STATE_DIR": self.tmp.name,
                                           "BIZROUTER_API_KEY": "unit-test"}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = FakeClient()

    def _write_config(self, settings):
        self.config.write_text(json.dumps(settings), encoding="utf-8")

    def _run(self, prompt):
        with patch.object(router, "Client", return_value=self.client):
            return router.route(prompt)

    def test_cost_dial_never_escalates(self):
        self._write_config({"calibration": {"quality_dial": "cost"}})
        self.client.confidence = 0.5
        result = self._run("write an announcement")
        self.assertFalse(result.failed)
        self.assertEqual(self.client.calls, [JEV])

    def test_first_call_fallback_keeps_routing(self):
        self.client.confidence = 0.98
        self.client.fail_once = {JEV}
        result = self._run("write an announcement")
        self.assertFalse(result.failed)
        self.assertEqual(self.client.calls, [JEV, GEMINI])

    def test_bandit_arm_is_recorded_in_telemetry(self):
        self._write_config({"telemetry": True, "bandit": {"enabled": True}})
        result = self._run("write an announcement")
        self.assertFalse(result.failed)
        lines = [json.loads(line) for line in
                 (Path(self.tmp.name) / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(line.get("bandit_arm") in (JEV, GEMINI) for line in lines))
        self.assertTrue(any(line.get("quality_dial") == "balanced" for line in lines))

    def test_cost_telemetry_with_configured_prices(self):
        self._write_config({
            "telemetry": True,
            "cost_prices": {JEV: {"input": 1000.0, "output": 2000.0},
                            GEMINI: {"input": 1000.0, "output": 2000.0}},
        })
        result = self._run("write an announcement")
        self.assertFalse(result.failed)
        lines = [json.loads(line) for line in
                 (Path(self.tmp.name) / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(isinstance(line.get("cost_usd"), float) and line["cost_usd"] > 0
                            for line in lines))


class QualityDialEvalTests(unittest.TestCase):
    def test_quality_dial_section_is_monotone(self):
        report = evaluate.run_evaluation()
        dial = report["quality_dial"]
        counts = [dial["dials"][name]["escalations"] for name in ("cost", "balanced", "quality")]
        self.assertEqual(counts[0], 0)
        self.assertTrue(counts[0] <= counts[1] <= counts[2])
        self.assertTrue(dial["escalations_monotone"])
        self.assertGreaterEqual(dial["dials"]["quality"]["accuracy"],
                                dial["dials"]["cost"]["accuracy"])


if __name__ == "__main__":
    unittest.main()

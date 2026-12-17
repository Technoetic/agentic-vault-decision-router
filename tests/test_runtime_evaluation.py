"""Real routing, synthetic transport. Even tests of --live cannot open a network connection."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from decision_router import calibration, evaluate, providers, router
from decision_router.providers import EMBED, GEMINI, JEV, RERANK, WIZ


class RuntimeEvaluationTests(unittest.TestCase):
    def setUp(self):
        exchange = patch.object(providers, "_exchange", side_effect=AssertionError("network disabled"))
        self.wire = exchange.start()
        self.addCleanup(exchange.stop)
        env = patch.dict(os.environ, {"BIZROUTER_API_KEY": "offline-unit-credential"})
        env.start()
        self.addCleanup(env.stop)

    @staticmethod
    def _reply(host, path, key, body, deadline):
        data = json.loads(body)
        return evaluate._simulate("mock-live", data["model"], data)

    def test_real_route_and_frozen_components_are_separate_gates(self):
        with patch.object(router, "route", wraps=router.route) as route:
            report = evaluate.run_evaluation()
        self.wire.assert_not_called()
        self.assertTrue(report["component_simulations"]["all_pass"])
        runtime = report["runtime"]
        self.assertEqual((runtime["total"], runtime["passed"]), (13, 13), runtime)
        self.assertEqual(route.call_count, 13 + 6)
        self.assertEqual(report["runtime_shortlist"]["ranks"], [1] * 6)
        self.assertTrue(report["runtime_shortlist"]["all_pass"])
        rows = {r["id"]: r for r in runtime["cases"]}
        for negated in ("no-tag-ko", "no-review-ko", "no-rerank-en"):
            self.assertEqual(rows[negated]["models"], [JEV])
        self.assertEqual(rows["tag-ko"]["models"], [WIZ])
        self.assertEqual(rows["review-en"]["models"], [GEMINI])
        self.assertEqual(rows["prefer-first"]["preferred"], JEV)
        self.assertEqual(rows["prefer-review"]["preferred"], GEMINI)
        self.assertEqual(rows["fallback"]["models"], [JEV, GEMINI])
        for search in ("calendar-ko", "orders-en"):
            self.assertEqual(rows[search]["candidate_rank"], 1)
            self.assertEqual(rows[search]["models"][0], EMBED)
            self.assertEqual(rows[search]["models"][-1], RERANK)
        self.assertEqual(rows["rerank-en"]["candidate_rank"], 3)
        self.assertEqual(rows["rerank-en"]["actual"], "calendar.list")

    def test_wrong_arbitration_is_detected_even_if_simulations_pass(self):
        arbitrate = calibration.arbitrate_cascade

        def always_strong(*args, **kwargs):
            return {**arbitrate(*args, **kwargs), "preferred": GEMINI}

        with patch.object(calibration, "arbitrate_cascade", always_strong):
            report = evaluate.run_evaluation()
        self.assertTrue(report["component_simulations"]["all_pass"])
        self.assertFalse(report["all_pass"])
        failed = [r for r in report["runtime"]["cases"] if not r["passed"]]
        self.assertEqual([(r["id"], r["actual"]) for r in failed], [("prefer-first", "write")])

    def test_lost_candidates_fail_the_gate_even_when_components_pass(self):
        with patch.object(router, "_tools", return_value=router.Outcome("no candidates")):
            report = evaluate.run_evaluation()
        self.assertTrue(report["component_simulations"]["all_pass"])
        self.assertEqual(report["runtime_shortlist"]["hits_at_3"], 0)
        self.assertFalse(report["runtime_shortlist"]["all_pass"])
        self.assertFalse(report["all_pass"])

    def test_frozen_rank_diagnostic_compares_raw_and_default_descriptors(self):
        fixture = json.loads(evaluate.DEFAULT_DATASET.read_text(encoding="utf-8"))["tool_retrieval"]
        with patch.object(router, "route", side_effect=AssertionError("component comparison only")):
            result = evaluate._eval_tool_retrieval(fixture)
        diagnostic = result["fixed_dense_query_diagnostic"]
        self.assertEqual((diagnostic["total"], diagnostic["queries_naming_expected"]), (6, 5))
        self.assertEqual(diagnostic["raw_query"], {"hits_at_3": 6, "recall_at_3": 1.0, "mrr_at_3": 0.75})
        # v0.8.0 scored the whole state and reported mrr_at_3 0.5: the search-marker word 'find'
        # gave vault-recall a BM25 score and pushed invoice.refund to rank 2.
        self.assertEqual(diagnostic["default_descriptors"],
                         {"hits_at_3": 4, "recall_at_3": 0.6667, "mrr_at_3": 0.5833})

    def test_default_does_not_send_and_live_requires_exact_flag_and_key(self):
        with redirect_stdout(StringIO()):
            self.assertEqual(evaluate.main([]), 0)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            evaluate.main(["--liv"])
        with patch.dict(os.environ, {"BIZROUTER_API_KEY": ""}), redirect_stdout(StringIO()) as stream:
            self.assertEqual(evaluate.main(["--live"]), 1)
            self.assertEqual(json.loads(stream.getvalue())["error"], "missing_api_key")
        self.wire.assert_not_called()

    def test_live_mode_uses_only_public_descriptors_and_isolated_state(self):
        self.wire.side_effect = self._reply
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / "private.json"
            private.write_text('{"catalog":[],"allow_selected_text":true}', encoding="utf-8")
            with patch.dict(os.environ, {"DR_CONFIG": str(private), "DR_STATE_DIR": tmp,
                                         "AVDR_CONFIG": str(private), "AVDR_STATE_DIR": tmp,
                                         "AVPR_CONFIG": str(private), "AVPR_STATE_DIR": tmp}):
                report = evaluate.run_runtime(live=True)
                self.assertEqual(os.environ["DR_CONFIG"], str(private))
                self.assertEqual(os.environ["DR_STATE_DIR"], tmp)
                self.assertEqual(os.environ["AVDR_CONFIG"], str(private))
                self.assertEqual(os.environ["AVDR_STATE_DIR"], tmp)
                self.assertEqual(os.environ["AVPR_CONFIG"], str(private))
                self.assertEqual(os.environ["AVPR_STATE_DIR"], tmp)
                self.assertEqual(list(Path(tmp).iterdir()), [private])
        self.assertTrue(report["all_pass"], report)
        self.assertEqual(report["total"], 8)
        self.assertEqual(report["requests"], self.wire.call_count)
        self.assertLessEqual(report["requests"], 20)
        self.assertNotIn("offline-unit-credential", json.dumps(report))
        states = {"Local intent descriptors: " + c.descriptors for c in evaluate._PUBLIC_CASES
                  if c.id != "tag-ko"}
        for call in self.wire.call_args_list:
            self.assertEqual(call.args[0], "api.bizrouter.ai")
            body = json.loads(call.args[3])
            if body["model"] == "bizrouter/wiz":
                self.assertEqual(body["state"], "The request concerns shipping or delivery.")
            elif body.get("input_type") == "query":
                self.assertIn(body["input"][0], states)
            elif "query" in body or "state" in body:
                self.assertIn(body.get("state", body.get("query")), states)

    def test_live_request_limit_applies_inside_a_multicall_route(self):
        self.wire.side_effect = self._reply
        with patch.object(evaluate, "MAX_LIVE_REQUESTS", 7):
            result = evaluate.run_runtime(live=True)
        self.assertFalse(result["completed"])
        self.assertEqual(self.wire.call_count, 7)
        self.assertEqual(result["cases"][-1]["error"], "request_limit")

    def test_live_label_miss_is_reported_separately_from_provider_failure(self):
        def wrong(*args):
            reply = self._reply(*args)
            if reply["model"] == WIZ:
                label = reply["answers"]["label"]
                label["choice"] = "billing"
                probs = label["probabilities"]
                probs["billing"], probs["shipping"] = probs["shipping"], probs["billing"]
            return reply

        self.wire.side_effect = wrong
        with redirect_stdout(StringIO()) as stream:
            self.assertEqual(evaluate.main(["--live"]), 0)
        report = json.loads(stream.getvalue())
        self.assertTrue(report["completed"])
        self.assertFalse(report["all_pass"])
        self.assertEqual(report["passed"], 7)
        self.assertEqual([r["actual"] for r in report["cases"] if not r["passed"]], ["billing"])

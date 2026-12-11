import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from decision_router import providers, router


class SingleKeyRoutingTests(unittest.TestCase):
    def setUp(self):
        self.jev_confidence = 1.0
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Path(directory.name) / "config.json"
        config.write_text(json.dumps({
            "labels": {"shipping": "Shipping question", "other": "Other question"},
            "catalog": [{"name": "calendar.list", "description": "List meetings"},
                        {"name": "orders.list", "description": "List orders"}],
        }), encoding="utf-8")
        self.env = {"AVDR_CONFIG": str(config), "AVDR_STATE_DIR": directory.name,
                    "BIZROUTER_API_KEY": "fixture-bizrouter-token"}
        environment = patch.object(os, "environ", self.env)
        environment.start()
        self.addCleanup(environment.stop)
        exchange = patch.object(providers, "_exchange", side_effect=self.reply)
        self.exchange = exchange.start()
        self.addCleanup(exchange.stop)

    def reply(self, host, path, key, body, deadline):
        payload = json.loads(body)
        self.assertEqual(host, "api.bizrouter.ai")
        self.assertEqual(key, "fixture-bizrouter-token")
        self.assertNotIn(key.encode(), body)
        self.assertTrue(payload["model"])
        if path == "/v1/decisions":
            answers = {}
            for name, question in payload["questions"].items():
                self.assertEqual(question["type"], "choice")
                choices = question["criteria"]
                choice = next(iter(choices))
                confidence = self.jev_confidence if payload["model"] == "typesafe/jev-latest" else 1.0
                remainder = (1.0 - confidence) / (len(choices) - 1)
                probabilities = {label: confidence if label == choice else remainder for label in choices}
                answers[name] = {"type": "choice", "choice": choice, "confidence": confidence,
                                 "probabilities": probabilities}
            return {"model": payload["model"], "answers": answers,
                    "usage": {"input_tokens": 8, "output_tokens": 4}}
        if path == "/v1/embeddings":
            rows = [{"index": i, "embedding": [0.25] * 1024} for i in range(len(payload["input"]))]
        elif path == "/v1/rerank":
            rows = [{"index": i, "relevance_score": 0.5} for i in range(len(payload["documents"]))]
        else:
            self.fail(f"Unexpected API path {path}")
        return {"model": payload["model"], "object": "list", "data": rows,
                "usage": {"prompt_tokens": 8, "total_tokens": 8}}

    def test_decision_routes_use_the_bizrouter_credential(self):
        for prompt, model, question in [
            ("write a greeting", "typesafe/jev-latest", "task"),
            ("precision review", "google/gemini-decision-1", "task"),
            ("budget tagging", "bizrouter/wiz", "label"),
        ]:
            with self.subTest(prompt=prompt):
                self.exchange.reset_mock()
                outcome = router.route(prompt)
                self.assertFalse(outcome.failed, outcome.message)
                self.exchange.assert_called_once()
                _, path, _, body, _ = self.exchange.call_args.args
                self.assertEqual(path, "/v1/decisions")
                payload = json.loads(body)
                self.assertTrue(payload["state"])
                self.assertEqual(payload["model"], model)
                self.assertEqual(set(payload["questions"]), {question})

    def test_uncertain_jev_answer_repeats_the_same_question_with_gemini(self):
        self.jev_confidence = 0.65
        outcome = router.route("write a greeting")
        self.assertFalse(outcome.failed, outcome.message)
        requests = [json.loads(call.args[3]) for call in self.exchange.call_args_list]
        self.assertEqual([request["model"] for request in requests],
                         ["typesafe/jev-latest", "google/gemini-decision-1"])
        self.assertEqual(requests[0]["state"], requests[1]["state"])
        self.assertEqual(requests[0]["questions"], requests[1]["questions"])

    def test_retrieval_and_reranking_use_the_bizrouter_credential(self):
        outcome = router.route("Find a tool to search orders")
        self.assertFalse(outcome.failed, outcome.message)
        requests = [(call.args[1], json.loads(call.args[3])) for call in self.exchange.call_args_list]
        self.assertCountEqual([path for path, _ in requests], ["/v1/embeddings"] * 2 + ["/v1/rerank"])
        self.assertCountEqual([body["input_type"] for path, body in requests if path == "/v1/embeddings"],
                              ["query", "document"])
        for path, body in requests:
            expected = ("bizrouter/opentoolsearch-embed-0.6b" if path == "/v1/embeddings"
                        else "bizrouter/opentoolsearch-rerank-0.6b")
            self.assertEqual(body["model"], expected)
        self.assertIn("orders.list", outcome.message)
        self.assertIn("calendar.list", outcome.message)

    def test_legacy_credential_cannot_override_the_bizrouter_credential(self):
        self.env["TYPESAFE_API_KEY"] = "fixture-unused-token"
        outcome = router.route("write a greeting")
        self.assertFalse(outcome.failed, outcome.message)
        self.exchange.assert_called_once()

    def test_legacy_credential_alone_fails_before_any_exchange(self):
        del self.env["BIZROUTER_API_KEY"]
        self.env["TYPESAFE_API_KEY"] = "fixture-unused-token"
        self.exchange.side_effect = providers.ProviderError("transport")
        for prompt in ("write a greeting", "precision review", "budget tagging",
                       "Find a tool to search orders", "rerank calendar.list orders.list"):
            with self.subTest(prompt=prompt):
                self.exchange.reset_mock()
                outcome = router.route(prompt)
                self.assertTrue(outcome.failed)
                self.exchange.assert_not_called()
                self.assertIn("missing_api_key", outcome.message)

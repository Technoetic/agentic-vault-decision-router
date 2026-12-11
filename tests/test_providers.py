import copy
import io
import json
import os
import threading
import time
import unittest
from unittest.mock import patch

from decision_router.providers import Client, ProviderError


JEV = "typesafe/jev-latest"
WIZ = "bizrouter/wiz"
GEMINI = "google/gemini-decision-1"
EMBED = "bizrouter/opentoolsearch-embed-0.6b"
RERANK = "bizrouter/opentoolsearch-rerank-0.6b"
QUESTIONS = {
    "q": {"type": "choice", "instructions": "Pick the task.",
          "criteria": {"write": "Write text", "code": "Write code"}},
    "n": {"type": "noul", "instructions": "Does it need files?"},
    "s": {"type": "score", "instructions": "Rate clarity.", "criteria": ["low", "high"]},
}
ANSWERS = {
    "q": {"type": "choice", "choice": "code", "probabilities": {"code": 0.8, "write": 0.2},
          "confidence": 0.7},
    "n": {"type": "noul", "noul": 0.4},
    "s": {"type": "score", "score": 0.85, "legend": {"0": "low", "1": "high"},
          "probabilities": {"0": 0.15, "1": 0.85}, "confidence": 0.71},
}


def decision_reply(model):
    return {"model": model, "answers": copy.deepcopy(ANSWERS),
            "usage": {"input_tokens": 50, "output_tokens": 30}}


def list_reply(model, rows):
    return {"object": "list", "model": model, "data": rows,
            "usage": {"prompt_tokens": 8, "total_tokens": 8}}


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.client = Client(time.monotonic() + 5)
        env = patch.dict(os.environ, {"BIZROUTER_API_KEY": "fake-bizrouter-value"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        https = patch("http.client.HTTPSConnection", autospec=True)
        self.https = https.start()
        self.addCleanup(https.stop)
        self.conn = self.https.return_value
        self.conn.sock = None
        self.response = self.conn.getresponse.return_value
        self.response.status = 200

    def reply(self, value):
        raw = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.response.read1.side_effect = io.BytesIO(raw).read

    def wire(self):
        args, kwargs = self.conn.request.call_args
        self.assertEqual(args[0], "POST")
        self.assertEqual(kwargs["headers"]["Content-Type"], "application/json")
        return (self.https.call_args.args[0], args[1], kwargs["headers"]["Authorization"],
                json.loads(kwargs["body"]))

    def assert_failure(self, code, stage, function, *args):
        with self.assertRaises(ProviderError) as caught:
            function(*args)
        self.assertEqual((caught.exception.code, caught.exception.stage), (code, stage))
        self.assertEqual(str(caught.exception), code)

    def test_decision_families_fixed_origin_auth_payload_and_answers(self):
        for model in (JEV, WIZ, GEMINI):
            with self.subTest(model=model):
                self.reply(decision_reply(model))
                self.assertEqual(self.client.decide(model, "Write this.", QUESTIONS), ANSWERS)
                self.assertEqual(self.client.last_model, model)
                self.assertEqual(self.wire(), (
                    "api.bizrouter.ai", "/v1/decisions", "Bearer fake-bizrouter-value",
                    {"model": model, "state": "Write this.", "questions": QUESTIONS}))

    def test_rounded_wiz_distribution_from_four_decimal_outputs(self):
        native = decision_reply(WIZ)
        native["answers"]["q"]["probabilities"]["write"] = 0.2001
        self.reply(native)
        self.assertEqual(self.client.decide(WIZ, "task", QUESTIONS), native["answers"])

    def test_wrong_model_mismatched_ids_invalid_probability_and_score_are_failures(self):
        for path, value in [
            (["model"], WIZ), (["model"], "typesafe/jev-preview"),
            (["model"], "typesafe/jev-1.13.0"), (["model"], "jev-1.14.0"),
            (["model"], "jev-latest"), (["model"], None),
            (["usage", "output_tokens"], True), (["answers"], {}),
            (["answers", "q", "confidence"], float("nan")),
            (["answers", "q", "choice"], "write"), (["answers", "q", "choice"], {}),
            (["answers", "q", "probabilities"], {"code": 1.1, "write": -0.1}),
            (["answers", "q", "probabilities"], {"code": 0.9}),
            (["answers", "q", "probabilities"], {"code": 0.8, "write": 0.3}),
            (["answers", "n", "noul"], True), (["answers", "s", "type"], "choice"),
            (["answers", "s", "legend"], {"0": "low", "1": "extra"}),
            (["answers", "s", "score"], 0.5),
        ]:
            with self.subTest(path=path, value=value):
                native = decision_reply(JEV)
                parent = native
                for name in path[:-1]:
                    parent = parent[name]
                parent[path[-1]] = value
                self.reply(native)
                self.assert_failure("malformed_response", "after_send", self.client.decide,
                                    JEV, "task", QUESTIONS)
                self.assertIsNone(self.client.last_model)

    def test_duplicates_and_unexpected_answer_text_cannot_be_returned(self):
        native = decision_reply(JEV)
        native["answers"]["n"]["notes"] = "Untrusted marketing text"
        for raw in [native, json.dumps(decision_reply(JEV)).replace(
                '"noul": 0.4', '"noul": 0.9, "noul": 0.4').encode()]:
            self.reply(raw)
            self.assert_failure("malformed_response", "after_send", self.client.decide,
                                JEV, "task", QUESTIONS)

    def test_document_and_query_embeddings_are_sorted_back_to_the_input_order(self):
        first = [0.5] * 1024
        second = [-0.25] * 1024
        for query in (True, False):
            self.reply(list_reply(EMBED, [{"object": "embedding", "index": 1, "embedding": second},
                                         {"object": "embedding", "index": 0, "embedding": first}]))
            self.assertEqual(self.client.embed(["a", "b"], query=query), [first, second])
            host, path, key, body = self.wire()
            self.assertEqual((host, path, key), ("api.bizrouter.ai", "/v1/embeddings",
                                                 "Bearer fake-bizrouter-value"))
            self.assertEqual(body["model"], EMBED)
            self.assertEqual(body["input"], ["a", "b"])
            self.assertEqual(body["input_type"], "query" if query else "document")

    def test_missing_duplicate_or_corrupt_embedding_vectors_are_rejected(self):
        vector = [0.1] * 1024
        row = {"index": 0, "embedding": vector}
        for rows in [[row], [row, row], [row, {"index": True, "embedding": vector}],
                     [row, {"index": 1, "embedding": [1.0]}],
                     [row, {"index": 1, "embedding": [False] * 1024}],
                     [row, {"index": 1, "embedding": [float("inf")] * 1024}],
                     [row, {"index": 1, "embedding": [0.0] * 1024}]]:
            self.reply(list_reply(EMBED, rows))
            self.assert_failure("malformed_response", "after_send", self.client.embed, ["a", "b"])

    def test_rerank_native_data_preserves_original_indices_sorted_by_score(self):
        self.reply(list_reply(RERANK, [{"index": 1, "relevance_score": 0.94},
                                      {"index": 0, "relevance_score": 0.12}]))
        self.assertEqual(self.client.rerank("find B", ["A", "B"]), [1, 0])
        self.assertEqual(self.wire(), ("api.bizrouter.ai", "/v1/rerank", "Bearer fake-bizrouter-value",
                         {"model": RERANK, "query": "find B", "documents": ["A", "B"],
                          "return_documents": False}))

    def test_rerank_requires_one_finite_score_per_distinct_input_index(self):
        for rows in [[{"index": 0, "relevance_score": True}], [{"index": 1, "relevance_score": 0.1}],
                     [{"index": 0, "relevance_score": 0.1}] * 2, []]:
            self.reply(list_reply(RERANK, rows))
            self.assert_failure("malformed_response", "after_send", self.client.rerank, "A", ["A"])

    def test_unsupported_models_and_invalid_inputs_never_open_a_connection(self):
        self.assert_failure("unsupported_model", "before_send", self.client.decide,
                            "jev-latest", "task", QUESTIONS)
        self.assert_failure("sensitive_input", "before_send", self.client.embed, ["fake-bizrouter-value"])
        self.assert_failure("invalid_input", "before_send", self.client.rerank, "", ["A"])
        self.assert_failure("invalid_input", "before_send", self.client.decide, WIZ, "task", {"x": {}})
        self.https.assert_not_called()

    def test_only_bizrouter_key_can_authorize_any_of_the_five_models(self):
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "fixture-unused-token"}, clear=True):
            for model in (JEV, WIZ, GEMINI):
                self.assert_failure("missing_api_key", "before_send", self.client.decide,
                                    model, "task", QUESTIONS)
            self.assert_failure("missing_api_key", "before_send", self.client.embed, ["A"])
            self.assert_failure("missing_api_key", "before_send", self.client.rerank, "A", ["B"])
        self.https.assert_not_called()

    def test_http_errors_never_read_retry_or_redirect(self):
        for status, code in [(302, "http_error"), (401, "authentication"), (403, "authentication"),
                             (429, "rate_limit"), (500, "http_error")]:
            self.https.reset_mock()
            self.response.status = status
            self.assert_failure(code, "after_send", self.client.decide, JEV, "task", QUESTIONS)
            self.assertEqual(self.conn.request.call_count, 1)
            self.response.read1.assert_not_called()

    def test_unknown_transport_failure_is_content_free(self):
        self.conn.request.side_effect = OSError("Sensitive backend message")
        self.assert_failure("transport", "send_unknown", self.client.embed, ["A"])

    def test_unreadable_tls_settings_fail_before_connecting_without_exception_text(self):
        self.https.side_effect = OSError("Sensitive file path")
        self.assert_failure("transport", "before_send", self.client.embed, ["A"])

    def test_response_cleanup_failure_does_not_print_exception_in_worker(self):
        self.reply(decision_reply(WIZ))
        self.response.close.side_effect = OSError("Sensitive file path")
        with patch("threading.excepthook") as hook:
            self.assert_failure("transport", "after_send", self.client.decide, WIZ, "task", QUESTIONS)
            hook.assert_not_called()

    def test_rejects_oversize_and_truncated_responses(self):
        self.reply(b"x" * 4194305)
        self.assert_failure("malformed_response", "after_send", self.client.embed, ["A"])
        self.reply(decision_reply(WIZ))
        self.response.length = 1
        self.assert_failure("malformed_response", "after_send", self.client.decide, WIZ, "task", QUESTIONS)

    def test_unrepresentable_relevance_scores_are_rejected(self):
        self.reply(list_reply(RERANK, [{"index": 0, "relevance_score": 10 ** 500}]))
        self.assert_failure("malformed_response", "after_send", self.client.rerank, "task", ["tool"])

    def test_malformed_bizrouter_credential_fails_before_connecting(self):
        with patch("os.environ", {"BIZROUTER_API_KEY": chr(0xd800)}):
            self.assert_failure("invalid_input", "before_send", self.client.decide,
                                JEV, "task", QUESTIONS)
        self.https.assert_not_called()

    def test_payload_screening_only_reads_the_configured_bizrouter_key(self):
        def key_lookup(name):
            self.assertEqual(name, "BIZROUTER_API_KEY")
            return 'fixture-"escaped"-key'

        with patch.object(os.environ, "get", side_effect=key_lookup):
            self.assert_failure("sensitive_input", "before_send", self.client.decide,
                                WIZ, 'Here is fixture-"escaped"-key', QUESTIONS)
        self.https.assert_not_called()

    def test_expired_budget_prevents_entire_second_stage(self):
        client = Client(time.monotonic() - 1)
        self.assert_failure("timeout", "before_send", client.rerank, "A", ["A"])
        self.https.assert_not_called()

    def test_deadline_bounds_blocked_response_headers(self):
        client = Client(time.monotonic() + 0.12)
        hung = threading.Event()
        self.addCleanup(hung.set)
        self.conn.getresponse.side_effect = lambda: hung.wait(1.5)
        start = time.monotonic()
        self.assert_failure("timeout", "after_send", client.embed, ["A"])
        self.assertLess(time.monotonic() - start, 0.8)

    def test_slow_connection_cannot_send_after_a_timed_out_hook_has_resumed(self):
        stalled, closed = threading.Event(), threading.Event()
        self.conn.connect.side_effect = lambda: stalled.wait(1.5)
        self.conn.close.side_effect = closed.set
        try:
            client = Client(time.monotonic() + 0.12)
            self.assert_failure("timeout", "before_send", client.embed, ["A"])
        finally:
            stalled.set()
        self.assertTrue(closed.wait(0.8))
        self.conn.request.assert_not_called()

    def test_worker_start_failure_is_content_free(self):
        with patch("threading.Thread.start", side_effect=RuntimeError("Private system detail")):
            self.assert_failure("transport", "before_send", self.client.embed, ["A"])

    def test_parent_timeout_cancels_unadmitted_send_even_if_worker_clock_has_time_left(self):
        stalled, closed = threading.Event(), threading.Event()
        self.reply(b'{}')
        self.conn.connect.side_effect = lambda: stalled.wait(2)
        self.conn.close.side_effect = closed.set
        # Reproduce the Windows case in which the parent's timed wait expires
        # before the worker's next monotonic reading observes the deadline.
        with patch('decision_router.providers.time.monotonic', return_value=100.0):
            client = Client(100.05)
            try:
                self.assert_failure('timeout', 'before_send', client.embed, ['A'])
            finally:
                stalled.set()
            self.assertTrue(closed.wait(1))
            self.conn.request.assert_not_called()

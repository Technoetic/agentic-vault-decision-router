"""v0.10.0: the BM25 query of a default-mode tool search (defect H1).

In v0.8.0 the whole default-mode state ("Local intent descriptors: " plus the
sorted marker names) was scored by BM25. Any tool whose text contained a prefix
word, the words of the search marker or the connector "or" got a lexical score,
an RRF bonus and the `dense+bm25` label for every request. BM25 now scores only
the content words of the markers that describe the subject. The embedded and
reranked state, the selected-text path and catalogs without those words are
unchanged.
"""

import hashlib
import json
import os
import re
import tempfile
import unittest
from unittest.mock import patch

from decision_router import catalog, inputs, providers, router
from decision_router.providers import EMBED, JEV, RERANK, ProviderError


SEARCH = "find tools or information"
PREFIX = "Local intent descriptors: "
# Every word v0.8.0 scored that no longer reaches BM25 in default mode.
REMOVED = frozenset(("local", "intent", "descriptors", "unspecified", "user", "request",
                     "find", "tools", "information", "or"))
CONTENT_WORDS = {
    "find tools or information": "find tools information",
    "compare or rank candidates": "compare rank candidates",
    "calendar or meetings": "calendar meetings",
    "tomorrow": "tomorrow",
    "morning": "morning",
    "orders or stock": "orders stock",
    "shipping or delivery": "shipping delivery",
    "billing or payment": "billing payment",
    "vault notes or inbox": "vault notes inbox",
    "source or evidence": "source evidence",
    "draft or rewrite": "draft rewrite",
    "code or tests": "code tests",
    "explain or summarize": "explain summarize",
    "classification or tagging": "classification tagging",
    "binary judgment": "binary judgment",
    "rubric score": "rubric score",
    "greeting or conversation": "greeting conversation",
}
# One English prompt per marker; each adds that marker to the search marker.
SEARCH_PROMPTS = {
    "compare or rank candidates": "find a tool to compare prices",
    "calendar or meetings": "find a tool for meetings",
    "tomorrow": "find a tool for tomorrow",
    "morning": "find a tool for the morning",
    "orders or stock": "find a tool for stock",
    "shipping or delivery": "find a tool for delivery",
    "billing or payment": "find a tool for payment",
    "vault notes or inbox": "find a tool for the inbox",
    "source or evidence": "find a tool for evidence",
    "draft or rewrite": "find a tool to draft",
    "code or tests": "find a tool for code",
    "explain or summarize": "find a tool to summarize",
    "classification or tagging": "find a tool for tagging",
    "binary judgment": "find a tool for yes/no questions",
    "rubric score": "find a tool for scoring",
    "greeting or conversation": "find a tool to say hello",
}
# Tools whose text holds only words of the prefix, the search marker or "or".
SCAFFOLD_ONLY = [
    {"name": "files.find", "description": "Find files on this computer."},
    {"name": "files.copy", "description": "Copy or move files between folders."},
    {"name": "info.desk", "description": "Local user information tools for an unspecified request about intent descriptors."},
]
SMALL_CATALOG = SCAFFOLD_ONLY + [
    {"name": "calendar.list", "description": "List calendar meetings by date."},
    {"name": "orders.lookup", "description": "Look up purchase orders or stock levels."},
    {"name": "shipping.track", "description": "Track shipping and delivery status."},
    {"name": "billing.refund", "description": "Refund a billing charge or payment."},
    {"name": "vault.recall", "description": "Search vault notes and source evidence."},
    {"name": "draft.writer", "description": "Draft or rewrite an announcement."},
    {"name": "code.runner", "description": "Run code and unit tests."},
    {"name": "summary.bot", "description": "Explain or summarize a document."},
    {"name": "chat.greeter", "description": "Greeting and small conversation."},
    {"name": "rubric.grader", "description": "Score an essay against a rubric."},
    {"name": "tagger.auto", "description": "Classification and tagging of documents."},
    {"name": "judge.binary", "description": "Binary judgment of a claim."},
    {"name": "rank.compare", "description": "Compare and rank candidates."},
    {"name": "alarm.clock", "description": "Set a morning alarm for tomorrow."},
]


def _item(*markers, selected_text=None):
    if selected_text is not None:
        return inputs.Input("", selected_text, frozenset(markers), True, True)
    state = PREFIX + (", ".join(sorted(markers)) or "unspecified user request")
    return inputs.Input("", state, frozenset(markers), False, True)


def _v080_text(item):
    """The BM25 input of v0.8.0: the state itself."""
    return item.state


def _positive(scores):
    return {name for name, score in scores.items() if score > 0.0}


class DescriptorQueryTests(unittest.TestCase):
    def test_each_marker_maps_to_its_content_words(self):
        self.assertEqual(set(CONTENT_WORDS), set(inputs.SIGNALS))
        for marker, words in CONTENT_WORDS.items():
            self.assertEqual(catalog.descriptor_query({marker}), words, marker)
        self.assertEqual(catalog.descriptor_query({"tomorrow", "calendar or meetings", "morning"}),
                         "calendar meetings morning tomorrow")
        self.assertEqual(catalog.descriptor_query(()), "")

    def test_no_connector_survives_tokenization(self):
        self.assertIn("or", catalog._QUERY_STOPWORDS)
        for markers in [{marker} for marker in inputs.SIGNALS] + [set(inputs.SIGNALS)]:
            query = catalog.descriptor_query(markers)
            # BM25 tokenizes the query again; a plain word list comes back unchanged.
            self.assertEqual(catalog._tokenize(query), query.split())
            self.assertFalse(set(query.split()) & catalog._QUERY_STOPWORDS, markers)

    def test_router_text_drops_prefix_search_marker_and_connectors(self):
        item = inputs.prepare("내일 오전 회의 일정을 찾아 줘")
        self.assertEqual(item.state, PREFIX + "calendar or meetings, find tools or information, morning, tomorrow")
        self.assertEqual(router._lexical_query(item), "calendar meetings morning tomorrow")
        only_search = inputs.prepare("find a tool")
        self.assertEqual(only_search.state, PREFIX + SEARCH)
        self.assertEqual(router._lexical_query(only_search), "")
        nothing = inputs.prepare("hmm")
        self.assertEqual(nothing.state, PREFIX + "unspecified user request")
        self.assertEqual(router._lexical_query(nothing), "")
        for marker in CONTENT_WORDS:
            text = router._lexical_query(_item(SEARCH, marker))
            self.assertFalse(set(text.split()) & REMOVED, marker)
            if marker != SEARCH:
                self.assertEqual(text, CONTENT_WORDS[marker])

    def test_search_prompts_reach_the_intended_state(self):
        for marker, prompt in SEARCH_PROMPTS.items():
            self.assertEqual(inputs.prepare(prompt).signals, {SEARCH, marker}, prompt)

    def test_selected_text_is_scored_as_written(self):
        item = inputs.prepare("find a tool <route-input>refund or credit an order</route-input>", allow_excerpt=True)
        self.assertTrue(item.selected)
        self.assertEqual(router._lexical_query(item), "refund or credit an order")
        self.assertEqual(router._lexical_query(_item(SEARCH, selected_text="find local tools")), "find local tools")

    def test_rejected_selection_falls_back_to_marker_words(self):
        item = inputs.prepare("find a tool for payment <route-input>mail ops@example.com</route-input>",
                              allow_excerpt=True)
        self.assertFalse(item.selected)
        self.assertEqual(router._lexical_query(item), "billing payment")


class ScaffoldScoreTests(unittest.TestCase):
    def setUp(self):
        self.records = catalog.entries({"catalog": SMALL_CATALOG})
        self.meetings = _item(SEARCH, "calendar or meetings")

    def scores(self, item, text=router._lexical_query):
        return catalog.bm25_scores(text(item), self.records)

    def test_find_and_prefix_words_score_nothing_for_an_unrelated_state(self):
        before = self.scores(self.meetings, _v080_text)
        after = self.scores(self.meetings)
        for name in ("files.find", "info.desk"):
            self.assertGreater(before[name], 0.0, name)
            self.assertEqual(after[name], 0.0, name)
        self.assertEqual(_positive(after), {"calendar.list"})

    def test_or_in_a_description_scores_nothing_by_itself(self):
        before = self.scores(self.meetings, _v080_text)
        after = self.scores(self.meetings)
        for name in ("files.copy", "orders.lookup", "billing.refund", "draft.writer", "summary.bot"):
            self.assertGreater(before[name], 0.0, name)
            self.assertEqual(after[name], 0.0, name)
        # A description with "or" and a real subject word keeps the real part only.
        stock = _item(SEARCH, "orders or stock")
        genuine = catalog.bm25_scores("orders stock", self.records)["orders.lookup"]
        self.assertEqual(self.scores(stock)["orders.lookup"], genuine)
        self.assertGreater(self.scores(stock, _v080_text)["orders.lookup"], genuine)

    def test_genuine_matches_keep_their_exact_score(self):
        before = self.scores(self.meetings, _v080_text)
        after = self.scores(self.meetings)
        self.assertGreater(after["calendar.list"], 0.0)
        self.assertEqual(after["calendar.list"], before["calendar.list"])

    def test_no_marker_state_scores_a_scaffold_only_tool(self):
        names = {entry["name"] for entry in SCAFFOLD_ONLY}
        for marker in CONTENT_WORDS:
            scores = self.scores(_item(SEARCH, marker))
            self.assertFalse(_positive(scores) & names, marker)
        self.assertEqual(_positive(self.scores(_item(SEARCH))), set())
        self.assertEqual(_positive(self.scores(_item())), set())

    def test_builtin_catalog_scores_are_unchanged(self):
        records = catalog.entries({})
        items = [_item(), _item(SEARCH)] + [_item(SEARCH, marker) for marker in CONTENT_WORDS]
        items += [_item(marker) for marker in CONTENT_WORDS]
        for item in items:
            self.assertEqual(catalog.bm25_scores(router._lexical_query(item), records),
                             catalog.bm25_scores(item.state, records), item.state)

    def test_eval_catalog_loses_only_the_find_match(self):
        from decision_router import evaluate
        section = json.loads(evaluate.DEFAULT_DATASET.read_text(encoding="utf-8"))["tool_retrieval"]
        records, examples = catalog.entries_with_examples({"catalog": section["catalog"]})
        # The host's check: 'find' alone gave vault-recall 1.711 on every tool search.
        for item, kept in ((_item(SEARCH), set()), (_item(SEARCH, "calendar or meetings"), {"calendar.list"})):
            before = catalog.bm25_scores(item.state, records, examples=examples)
            after = catalog.bm25_scores(router._lexical_query(item), records, examples=examples)
            self.assertAlmostEqual(before["vault-recall"], 1.711, places=3)
            self.assertEqual(_positive(after), kept)
            self.assertEqual(after["calendar.list"], before["calendar.list"])
        self.assertAlmostEqual(after["calendar.list"], 4.351, places=3)


class _Flat:
    def embed(self, texts, *, query=False):
        return [[1.0, 0.0] for _ in texts]


class FoundByTests(unittest.TestCase):
    def setUp(self):
        self.records = catalog.entries({"catalog": SMALL_CATALOG})
        flat = patch.object(catalog, "document_vectors",
                            side_effect=lambda client, records, size, examples=None: [[1.0, 0.0]] * len(records))
        flat.start()
        self.addCleanup(flat.stop)
        self.item = _item(SEARCH, "calendar or meetings")

    def test_found_by_marks_only_real_term_matches(self):
        names, found_by = catalog.ranked_candidates(
            _Flat(), self.item.state, self.records, lexical_query=router._lexical_query(self.item))
        self.assertEqual(names[0], "calendar.list")
        self.assertEqual({name for name, kind in found_by.items() if kind == "dense+bm25"}, {"calendar.list"})
        self.assertEqual(set(found_by), set(self.records))
        _, old = catalog.ranked_candidates(_Flat(), self.item.state, self.records)
        self.assertEqual(old["files.find"], "dense+bm25")
        self.assertEqual(found_by["files.find"], "dense")

    def test_convex_fusion_reads_the_same_lexical_text(self):
        names, found_by = catalog.ranked_candidates(
            _Flat(), self.item.state, self.records, fusion="convex", fusion_alpha=0.5,
            lexical_query=router._lexical_query(self.item))
        self.assertEqual(names[0], "calendar.list")
        self.assertEqual({name for name, kind in found_by.items() if kind == "dense+bm25"}, {"calendar.list"})

    def test_empty_lexical_text_keeps_the_dense_order(self):
        names, found_by = catalog.ranked_candidates(_Flat(), PREFIX + SEARCH, self.records, lexical_query="")
        self.assertEqual(names, list(self.records))
        self.assertEqual(set(found_by.values()), {"dense"})
        self.assertEqual(catalog.candidates(_Flat(), PREFIX + SEARCH, self.records, lexical_query="stock"),
                         ["orders.lookup"] + [name for name in self.records if name != "orders.lookup"])


def _relevance(query, document):
    """Position-independent reranker stand-in: word overlap plus a per-document tie-break."""
    words = set(re.findall(r"[a-z]+", query.casefold()))
    entry = json.loads(document)
    overlap = len(words & set(re.findall(r"[a-z]+", (entry["name"] + " " + entry["description"]).casefold())))
    return overlap + int(hashlib.sha256(document.encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32 / 100


class RouterPathTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {"AVDR_STATE_DIR": tmp.name, "BIZROUTER_API_KEY": "unit-only-credential"})
        env.start()
        self.addCleanup(env.stop)
        self.settings = {"catalog": SMALL_CATALOG}
        self.calls, self.wire, self.answers = [], [], []
        self.rerank_error = None
        for mock in (patch.object(router.catalog, "config", return_value=self.settings),
                     patch.object(providers, "_exchange", side_effect=self.exchange)):
            mock.start()
            self.addCleanup(mock.stop)

    def exchange(self, origin, path, key, body, deadline):
        payload = json.loads(body)
        model = payload["model"]
        self.calls.append(model)
        self.wire.append(payload)
        if model == EMBED:
            rows = [{"index": i, "embedding": [1.0] * 1024} for i in range(len(payload["input"]))]
        elif model == RERANK:
            if self.rerank_error:
                raise ProviderError(self.rerank_error, "after_send")
            rows = [{"index": i, "relevance_score": _relevance(payload["query"], doc)}
                    for i, doc in enumerate(payload["documents"])]
        else:
            choice, conf = self.answers.pop(0)
            qid, question = next(iter(payload["questions"].items()))
            labels = question["criteria"]
            probs = {k: conf if k == choice else (1 - conf) / (len(labels) - 1) for k in labels}
            return {"model": model, "answers": {qid: {"type": "choice", "choice": choice, "confidence": conf,
                                                      "probabilities": probs}},
                    "usage": {"input_tokens": 10, "output_tokens": 1}}
        return {"object": "list", "data": rows, "model": model, "usage": {"prompt_tokens": 10, "total_tokens": 10}}

    def submit(self, text, *answers):
        self.answers = list(answers)
        self.calls.clear()
        self.wire.clear()
        return router.route(text)

    def rerank_names(self):
        request = next(p for p in self.wire if p["model"] == RERANK)
        return [json.loads(doc)["name"] for doc in request["documents"]]

    @staticmethod
    def rows(message):
        rows, _ = json.JSONDecoder().raw_decode(message.split("as data: ", 1)[1])
        return rows

    def test_tool_search_scores_marker_words_only(self):
        with patch.object(catalog, "bm25_scores", wraps=catalog.bm25_scores) as spy:
            result = self.submit("find a tool for meetings")
        self.assertFalse(result.failed)
        # One query embedding, document embeddings in batches of 16, then the reranker.
        self.assertEqual(self.calls, [EMBED, EMBED, EMBED, RERANK])
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(spy.call_args.args[0], "calendar meetings")
        self.assertEqual(self.rerank_names()[0], "calendar.list")

    def test_embedded_and_reranked_state_is_unchanged(self):
        self.submit("find a tool for meetings")
        state = PREFIX + "calendar or meetings, " + SEARCH
        query = next(p for p in self.wire if p["model"] == EMBED and p["input_type"] == "query")
        self.assertEqual(query["input"], [state])
        self.assertEqual(next(p for p in self.wire if p["model"] == RERANK)["query"], state)

    def test_decision_to_tool_scores_marker_words_only(self):
        with patch.object(catalog, "bm25_scores", wraps=catalog.bm25_scores) as spy:
            result = self.submit("내일 회의", ("needs_tool", 0.98))
        self.assertFalse(result.failed)
        self.assertEqual(self.calls, [JEV, EMBED, EMBED, EMBED, RERANK])
        self.assertEqual(spy.call_args.args[0], "calendar meetings tomorrow")

    def test_selected_text_path_keeps_its_text(self):
        self.settings["allow_selected_text"] = True
        with patch.object(catalog, "bm25_scores", wraps=catalog.bm25_scores) as spy:
            self.submit("find a tool <route-input>refund or credit an order</route-input>")
        self.assertEqual(spy.call_args.args[0], "refund or credit an order")
        query = next(p for p in self.wire if p["model"] == EMBED and p["input_type"] == "query")
        self.assertEqual(query["input"], ["refund or credit an order"])

    def test_hybrid_off_never_scores(self):
        self.settings["hybrid_search"] = False
        with patch.object(catalog, "bm25_scores", wraps=catalog.bm25_scores) as spy:
            self.submit("find a tool for meetings")
        spy.assert_not_called()

    def test_provenance_labels_follow_real_matches(self):
        self.settings["tool_provenance"] = True
        rows = {row["name"]: row for row in self.rows(self.submit("find a tool for meetings").message)}
        self.assertEqual(rows["calendar.list"]["found_by"], "dense+bm25")
        # The stand-in reranker likes the prefix words, so this tool is shown. BM25 no longer matches it.
        self.assertEqual(rows["info.desk"]["found_by"], "dense")
        self.assertEqual({row["found_by"] for name, row in rows.items() if name != "calendar.list"}, {"dense"})
        with patch.object(router, "_lexical_query", _v080_text):
            old = {row["name"]: row for row in self.rows(self.submit("find a tool for meetings").message)}
        self.assertEqual(old["info.desk"]["found_by"], "dense+bm25")

    def test_small_catalog_output_matches_v080_when_rerank_succeeds(self):
        reordered = 0
        prompts = list(SEARCH_PROMPTS.values()) + ["find a tool", "find a tool for meetings tomorrow morning"]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                new = self.submit(prompt)
                new_docs = self.rerank_names()
                scores = [_relevance(next(p for p in self.wire if p["model"] == RERANK)["query"], doc)
                          for doc in next(p for p in self.wire if p["model"] == RERANK)["documents"]]
                self.assertEqual(len(set(scores)), len(scores))
                with patch.object(router, "_lexical_query", _v080_text):
                    old = self.submit(prompt)
                old_docs = self.rerank_names()
                self.assertEqual((new.message, new.failed, new.notice), (old.message, old.failed, old.notice))
                self.assertEqual(sorted(new_docs), sorted(old_docs))
                reordered += new_docs != old_docs
        # The comparison is not vacuous: for every prompt BM25 reordered the shortlist sent to the reranker.
        self.assertEqual(reordered, len(prompts))

    def test_rerank_failure_shows_the_corrected_order(self):
        self.rerank_error = "timeout"
        new = self.submit("find a tool for meetings")
        self.assertTrue(new.failed)
        self.assertIn("Failed: " + RERANK + " (timeout", new.message)
        self.assertEqual(self.rows(new.message)[0]["name"], "calendar.list")
        with patch.object(router, "_lexical_query", _v080_text):
            old = self.submit("find a tool for meetings")
        self.assertNotEqual([r["name"] for r in self.rows(old.message)],
                            [r["name"] for r in self.rows(new.message)])

    def test_large_catalog_shortlist_drops_scaffold_only_tools(self):
        neutral = [{"name": f"sheet.helper_{chr(97 + i)}", "description": f"Spreadsheet helper {chr(65 + i)}."}
                   for i in range(25)]
        genuine = {"name": "calendar.archive", "description": "Archive past calendar meetings."}
        self.settings["catalog"] = neutral + SCAFFOLD_ONLY + [genuine]
        self.submit("find a tool for meetings")
        after = self.rerank_names()
        with patch.object(router, "_lexical_query", _v080_text):
            self.submit("find a tool for meetings")
        before = self.rerank_names()
        self.assertEqual(len(after), 25)
        self.assertEqual(after[0], "calendar.archive")
        self.assertEqual(after[1:], [entry["name"] for entry in neutral[:24]])
        scaffold = {entry["name"] for entry in SCAFFOLD_ONLY}
        self.assertEqual(set(before) & scaffold, scaffold)
        self.assertFalse(set(after) & scaffold)


if __name__ == "__main__":
    unittest.main()

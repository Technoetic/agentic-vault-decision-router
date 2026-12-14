"""Offline component simulations and route regressions. Only --live may contact BizRouter."""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
from unittest.mock import patch

from . import cache, calibration, catalog, certify, inputs, providers, router
from .providers import EMBED, GEMINI, JEV, RERANK, WIZ


DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "eval" / "dataset.json"
MAX_LIVE_REQUESTS = 20
# Fixed seeds keep every resampled figure identical from run to run.
BOOTSTRAP_SEED = 20261213
BOOTSTRAP_RESAMPLES = 1000


@dataclass(frozen=True)
class _Case:
    id: str
    prompt: str
    descriptors: str
    first: str
    expected: str
    preferred: str = ""


# Fixed public inputs. The live path has no user prompt, dataset or config argument.
_PUBLIC_CASES = (
    _Case("draft-ko", "회의 공지문을 써 줘", "calendar or meetings, draft or rewrite", JEV, "write"),
    _Case("code-en", "Implement a function and add tests", "code or tests", JEV, "code"),
    _Case("no-review-ko", "정밀 검토 말고 공지문 초안을 작성해 줘", "draft or rewrite", JEV, "write"),
    _Case("no-rerank-en", "Don't rerank the tools, just say hello", "greeting or conversation", JEV, "answer"),
    _Case("review-en", "Precision review: implement a function", "code or tests", GEMINI, "code"),
    _Case("tag-ko", "저비용 태깅 배송 요청", "shipping or delivery", WIZ, "shipping"),
    _Case("calendar-ko", "내일 오전 회의 일정을 찾아 줘",
          "calendar or meetings, find tools or information, morning, tomorrow", EMBED, "calendar.list"),
    _Case("orders-en", "Look up pending purchase orders",
          "find tools or information, orders or stock", EMBED, "orders.lookup"),
)
_OFFLINE_ONLY = (
    _Case("no-tag-ko", "저비용 태깅 말고 그냥 안내문을 작성해줘", "draft or rewrite", JEV, "write"),
    _Case("rerank-en", "Rerank calendar candidates for meetings",
          "calendar or meetings, compare or rank candidates", RERANK, "calendar.list"),
    _Case("prefer-first", "버그를 수정하고 테스트를 구현해 줘", "code or tests", JEV, "code", JEV),
    _Case("prefer-review", "Draft a notice", "draft or rewrite", JEV, "write", GEMINI),
    _Case("fallback", "Hello", "greeting or conversation", JEV, "answer"),
)
_SETTINGS = {
    "labels": {"shipping": "Delivery status", "billing": "Billing or payment", "other": "Other topic"},
    "catalog": [
        {"name": "invoice.refund", "description": "Review billing and refunds."},
        {"name": "orders.lookup", "description": "Check purchase orders and stock."},
        {"name": "calendar.list", "description": "List calendar meetings by date."},
        {"name": "vault-recall", "description": "Search vault notes and find evidence."},
    ],
}


def _features(text):
    # A small deterministic stand-in for embedding and reranking. Never use the gold label.
    words = set(re.findall("[a-z]+", text.casefold()))
    return [1] + [int(word in words) for word in
                  ("calendar", "meetings", "orders", "stock", "vault", "notes", "billing", "refunds")]


def _simulate(case_id, model, payload):
    """Return wire-shaped synthetic responses, leaving validation and arbitration to the plugin."""
    if model in (EMBED, RERANK):
        rows = []
        if model == EMBED:
            for idx, text in enumerate(payload["input"]):
                vector = _features(text)
                rows.append({"index": idx, "embedding": vector + [0] * (providers.DIMENSIONS - len(vector))})
        else:
            query = _features(payload["query"])
            for idx, doc in enumerate(payload["documents"]):
                overlap = sum(a * b for a, b in zip(query, _features(doc))) - 1
                rows.append({"index": idx, "relevance_score": min(1, overlap / 2)})
        return {"model": model, "object": "list", "data": rows,
                "usage": {"prompt_tokens": 10, "total_tokens": 10}}

    if case_id == "fallback" and model == JEV:
        raise providers.ProviderError("timeout")
    qid, question = next(iter(payload["questions"].items()))
    labels = question["criteria"]
    state = payload["state"]
    choice = next((name for hint, name in (("code or tests", "code"), ("draft or rewrite", "write"),
                                           ("shipping or delivery", "shipping")) if hint in state), "answer")
    confidence = 0.95
    if case_id == "prefer-first":
        choice, confidence = ("code", 0.79) if model == JEV else ("write", 0.51)
    elif case_id == "prefer-review":
        choice, confidence = ("code", 0.51) if model == JEV else ("write", 0.97)
    answer = {"type": "choice", "choice": choice, "confidence": confidence,
              "probabilities": {k: confidence if k == choice else (1 - confidence) / (len(labels) - 1)
                                for k in labels}}
    return {"model": model, "answers": {qid: answer}, "usage": {"input_tokens": 10, "output_tokens": 2}}


def _advisory(message):
    """Grade the host-visible recommendation, including conflicts favoring the first answer."""
    if "as data: " in message:
        rows, _ = json.JSONDecoder().raw_decode(message.split("as data: ", 1)[1])
        names = {r["name"] for r in _SETTINGS["catalog"]}
        return (rows[0]["name"] if rows and rows[0]["name"] in names else None), ""
    first = re.search(r"\| (?:task|label): ([\w.-]+)", message)
    conflict = re.search(r"\[conflict; prefer ([^\]]+)\]", message)
    preferred = conflict[1] if conflict and conflict[1] in (JEV, GEMINI) else ""
    if preferred == GEMINI:
        first = re.search(re.escape(GEMINI) + r" review: ([\w.-]+)", message)
    allowed = router.TASKS.keys() | _SETTINGS["labels"].keys()
    return (first[1] if first and first[1] in allowed else None), preferred


def _run_case(case, transport, remaining):
    calls = []
    errors = []
    states = []
    candidates = []
    public_docs = set(catalog.entries(_SETTINGS).values())

    def post(client, model, path, payload):
        if len(calls) >= remaining:
            errors.append("request_limit")
            raise providers.ProviderError("invalid_input")
        calls.append(model)
        if model == EMBED:
            if payload["input_type"] == "query":
                states.extend(payload["input"])
            elif not set(payload["input"]) <= public_docs:
                raise providers.ProviderError("sensitive_input")
        elif model == RERANK:
            if not set(payload["documents"]) <= public_docs:
                raise providers.ProviderError("sensitive_input")
            states.append(payload["query"])
            candidates.extend(json.loads(doc)["name"] for doc in payload["documents"])
        else:
            states.append(payload["state"])
        expected_state = ("The request concerns " + case.descriptors + "." if case.first == WIZ
                          else "Local intent descriptors: " + case.descriptors)
        if any(state != expected_state for state in states):
            errors.append("unexpected_input")
            raise providers.ProviderError("sensitive_input")
        try:
            return transport(client, model, path, payload) if transport else _simulate(case.id, model, payload)
        except providers.ProviderError as error:
            errors.append(error.code)
            raise

    with patch.object(providers.Client, "_post", post):
        outcome = router.route(case.prompt)
    actual, preferred = _advisory(outcome.message)
    correct_path = bool(states) and calls[:1] == [case.first]
    if case.first == EMBED:
        correct_path &= calls[-1:] == [RERANK] and case.expected in candidates
        if transport is None:
            correct_path &= candidates[:1] == [case.expected]
    elif transport is None and not case.preferred and case.id != "fallback":
        correct_path &= calls == [case.first]
    if case.preferred:
        correct_path &= calls == [JEV, GEMINI] and preferred == case.preferred
    if case.id == "fallback":
        correct_path &= (calls == [JEV, GEMINI] and outcome.message.startswith(GEMINI)
                         and bool(outcome.notice) and errors == ["timeout"])
    complete = not outcome.failed and actual is not None and "request_limit" not in errors
    return {"id": case.id, "expected": case.expected, "actual": actual, "models": calls,
            "candidate_rank": candidates.index(case.expected) + 1 if case.expected in candidates else None,
            "preferred": preferred or None, "path_ok": correct_path, "completed": complete,
            "error": errors[-1] if errors else ("route_failure" if not complete else None),
            "passed": complete and correct_path and actual == case.expected}


def run_runtime(*, live=False):
    """Run the real router in private temporary state. Only the explicit live CLI uses real transport."""
    if live and not os.environ.get("BIZROUTER_API_KEY"):
        return {"mode": "live", "completed": False, "all_pass": False, "requests": 0,
                "total": len(_PUBLIC_CASES), "passed": 0, "error": "missing_api_key", "cases": []}
    cases = _PUBLIC_CASES if live else _PUBLIC_CASES + _OFFLINE_ONLY
    results = []
    requests = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp).absolute()
        config = path / "public.json"
        config.write_text(json.dumps(_SETTINGS), encoding="utf-8")
        with patch.dict(os.environ, {"AVDR_CONFIG": str(config), "AVDR_STATE_DIR": str(path / "state")}):
            for case in cases:
                row = _run_case(case, providers.Client._post if live else None,
                                MAX_LIVE_REQUESTS - requests if live else 10)
                requests += len(row["models"])
                results.append(row)
                if live and (requests >= MAX_LIVE_REQUESTS or row["error"] in ("authentication", "rate_limit")):
                    break
    return {"mode": "live" if live else "offline_route_simulated_provider",
            "total": len(cases), "passed": sum(row["passed"] for row in results),
            "completed": len(results) == len(cases) and all(row["completed"] for row in results),
            "all_pass": len(results) == len(cases) and all(row["passed"] for row in results),
            "requests": requests, "cases": results}


def _eval_intent_negation(cases: list[dict]) -> dict:
    passed = 0
    negation_fp = 0
    failures = []
    for case in cases:
        item = inputs.prepare(case["prompt"])
        inc_ok = all(s in item.signals for s in case["must_include"])
        exc_ok = all(s not in item.signals for s in case["must_exclude"])
        if not exc_ok:
            negation_fp += 1
        if inc_ok and exc_ok:
            passed += 1
        else:
            failures.append({"id": case["id"], "got": sorted(item.signals)})
    return {
        "total": len(cases),
        "passed": passed,
        "accuracy": round(passed / max(1, len(cases)), 4),
        "negation_false_positives": negation_fp,
        "failures": failures,
    }


def _eval_privacy_unicode(cases: list[dict]) -> dict:
    passed = 0
    leaks = 0
    failures = []
    for case in cases:
        sanitize = case["mode"] == "minim"
        item = inputs.prepare(case["prompt"], allow_excerpt=True, sanitize_excerpt=sanitize)
        leaked = any(tok in item.state for tok in case["forbidden"])
        if leaked:
            leaks += 1
        sel_ok = (item.selected == case["expect_selected"])
        san_ok = ("expect_sanitized" not in case) or (item.sanitized == case["expect_sanitized"])
        inc_ok = all(tok in item.state for tok in case.get("must_contain", []))
        if not leaked and sel_ok and san_ok and inc_ok:
            passed += 1
        else:
            failures.append({"id": case["id"], "selected": item.selected, "sanitized": item.sanitized, "leaked": leaked})
    return {
        "total": len(cases),
        "passed": passed,
        "raw_leaks": leaks,
        "failures": failures,
    }


def _mrr_at_k(order: list[str], target: str, k: int = 3) -> float:
    for idx, name in enumerate(order[:k], start=1):
        if name == target:
            return 1.0 / idx
    return 0.0


def _eval_runtime_shortlist(section: dict) -> dict:
    """Replay the same dense order through the default router, before reranking."""
    settings = {"catalog": section["catalog"]}
    records = catalog.entries(settings)
    ranks = []
    for case in section["hybrid_cases"]:
        candidates = []
        # The query is [1, 0]. Increasing the second component decreases
        # cosine similarity, exactly reproducing the fixture's dense order.
        docs = [[1.0, case["dense_rank"].index(name)] for name in records]

        def post(client, model, path, payload):
            if model == RERANK:
                candidates.extend(json.loads(doc)["name"] for doc in payload["documents"])
            return _simulate("shortlist", model, payload)

        with patch.object(catalog, "config", return_value=settings), \
                patch.object(catalog, "document_vectors", return_value=docs), \
                patch.object(providers.Client, "embed", return_value=[[1.0, 0.0]]), \
                patch.object(providers.Client, "_post", post):
            result = router.route(case["query"])
        target = case["expected"]
        ranks.append(candidates.index(target) + 1 if not result.failed and target in candidates else None)
    hits = sum(rank is not None and rank <= 3 for rank in ranks)
    return {
        "scope": "Default routing with supplied dense ranks. Candidate positions before simulated reranking.",
        "total": len(ranks), "hits_at_3": hits, "ranks": ranks,
        "recall_at_3": round(hits / max(1, len(ranks)), 4),
        "mrr_at_3": round(sum(1 / r for r in ranks if r and r <= 3) / max(1, len(ranks)), 4),
        "all_pass": bool(ranks) and hits == len(ranks),
    }


def _eval_tool_retrieval(section: dict) -> dict:
    records, examples = catalog.entries_with_examples({"catalog": section["catalog"]})
    names = list(records.keys())
    dense_mrr = 0.0
    hybrid_mrr = 0.0
    descriptor_mrr = 0.0
    dense_r3 = 0
    hybrid_r3 = 0
    descriptor_r3 = 0
    for case in section["hybrid_cases"]:
        dense_order = case["dense_rank"]
        lex = catalog.bm25_scores(case["query"], records, examples=examples)
        hybrid_order = catalog.reciprocal_rank_fusion(dense_order, lex, rrf_k=60)
        # Hold the synthetic dense ranks constant to isolate the change in lexical input.
        # Score what the router scores: the content words of the intent markers.
        lexical = router._lexical_query(inputs.prepare(case["query"]))
        descriptors = catalog.bm25_scores(lexical, records, examples=examples)
        descriptor_order = catalog.reciprocal_rank_fusion(dense_order, descriptors, rrf_k=60)
        dense_mrr += _mrr_at_k(dense_order, case["expected"], 3)
        hybrid_mrr += _mrr_at_k(hybrid_order, case["expected"], 3)
        descriptor_mrr += _mrr_at_k(descriptor_order, case["expected"], 3)
        dense_r3 += int(case["expected"] in dense_order[:3])
        hybrid_r3 += int(case["expected"] in hybrid_order[:3])
        descriptor_r3 += int(case["expected"] in descriptor_order[:3])
    n_h = max(1, len(section["hybrid_cases"]))

    # Convex fusion needs dense scores, and the fixture supplies ranks only. Use
    # the cosine the runtime shortlist replay assigns to the same ranks.
    convex_mrr = 0.0
    convex_r3 = 0
    for case in section["hybrid_cases"]:
        dense_order = case["dense_rank"]
        cosine = {name: 1.0 / math.sqrt(1.0 + idx * idx) for idx, name in enumerate(dense_order)}
        lex = catalog.bm25_scores(case["query"], records, examples=examples)
        order = catalog.convex_fusion(dense_order, cosine, lex, alpha=0.5)
        convex_mrr += _mrr_at_k(order, case["expected"], 3)
        convex_r3 += int(case["expected"] in order[:3])

    tp_abs = fp_abs = fn_abs = tn_abs = 0
    for case in section["abstention_cases"]:
        scored = [(idx, sc) for idx, sc in case["scored"]]
        _, abstained = catalog.filter_reranked(
            names, scored,
            min_score=section["abstention_min_score"],
            min_gap_ratio=section["abstention_gap_ratio"],
            max_results=5,
        )
        should_abstain = not case["relevant"]
        if should_abstain and abstained:
            tp_abs += 1
        elif not should_abstain and abstained:
            fp_abs += 1
        elif should_abstain and not abstained:
            fn_abs += 1
        else:
            tn_abs += 1
    prec = tp_abs / max(1, tp_abs + fp_abs)
    rec = tp_abs / max(1, tp_abs + fn_abs)
    return {
        "dense_mrr_at_3": round(dense_mrr / n_h, 4),
        "hybrid_rrf_mrr_at_3": round(hybrid_mrr / n_h, 4),
        "dense_recall_at_3": round(dense_r3 / n_h, 4),
        "hybrid_rrf_recall_at_3": round(hybrid_r3 / n_h, 4),
        "fixed_dense_query_diagnostic": {
            "scope": "Same supplied dense ranks, only BM25 input varies. No routing, embedding or reranking.",
            "total": len(section["hybrid_cases"]),
            "queries_naming_expected": sum(c["expected"] in c["query"] for c in section["hybrid_cases"]),
            "raw_query": {"hits_at_3": hybrid_r3, "recall_at_3": round(hybrid_r3 / n_h, 4),
                          "mrr_at_3": round(hybrid_mrr / n_h, 4)},
            "default_descriptors": {"hits_at_3": descriptor_r3, "recall_at_3": round(descriptor_r3 / n_h, 4),
                                    "mrr_at_3": round(descriptor_mrr / n_h, 4)},
        },
        "convex_fusion_diagnostic": {
            "scope": "Same ranks with stand-in cosine scores, alpha 0.5. Not gated; six cases cannot rank the two fusions.",
            "hits_at_3": convex_r3, "recall_at_3": round(convex_r3 / n_h, 4),
            "mrr_at_3": round(convex_mrr / n_h, 4),
        },
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec, 4),
        "abstention_confusion": {"tp": tp_abs, "fp": fp_abs, "fn": fn_abs, "tn": tn_abs},
    }


def _eval_calibration_cascade(section: dict, threshold: float = 0.8) -> dict:
    val = section["validation"]
    test = section["test"]
    profile = calibration.fit_isotonic([(row["raw_conf"], row["weak_ok"]) for row in val])
    raw_pairs = [(row["raw_conf"], row["weak_ok"]) for row in test]
    cal_pairs = [(calibration.calibrate_score(row["raw_conf"], profile), row["weak_ok"]) for row in test]
    ece_before = calibration.expected_calibration_error(raw_pairs, bins=10)
    ece_after = calibration.expected_calibration_error(cal_pairs, bins=10)

    n = len(test)
    weak_acc = sum(r["weak_ok"] for r in test) / n
    strong_acc = sum(r["strong_ok"] for r in test) / n
    oracle_acc = sum(max(r["weak_ok"], r["strong_ok"]) for r in test) / n
    headroom = oracle_acc - weak_acc

    # Raw static threshold (v0.2.1 baseline): escalate if raw_conf < 0.8
    raw_esc = [i for i, r in enumerate(test) if r["raw_conf"] < threshold]
    raw_acc = sum(r["strong_ok"] if i in raw_esc else r["weak_ok"] for i, r in enumerate(test)) / n

    # Calibrated UCCI/CAUC cascade: escalate if calibrated score < threshold
    cal_esc = [i for i, (p, _) in enumerate(cal_pairs) if p < threshold]
    cal_acc = sum(r["strong_ok"] if i in cal_esc else r["weak_ok"] for i, r in enumerate(test)) / n
    k = len(cal_esc)

    # Surface-difficulty control baseline at exact same escalation budget k (arXiv:2610.07354)
    surf_rank = sorted(range(n), key=lambda i: test[i]["surface_difficulty"], reverse=True)
    surf_esc = set(surf_rank[:k])
    surf_acc = sum(r["strong_ok"] if i in surf_esc else r["weak_ok"] for i, r in enumerate(test)) / n

    # Expected accuracy of uniform random escalation at exact budget k
    rand_acc = weak_acc + (k / n) * (strong_acc - weak_acc)

    # Resample test rows to show how far 24 rows can move each figure. The
    # escalation rule and the fitted profile stay fixed; only the rows vary.
    cal_set = set(cal_esc)
    row_cal = [r["strong_ok"] if i in cal_set else r["weak_ok"] for i, r in enumerate(test)]
    row_surf = [r["strong_ok"] if i in surf_esc else r["weak_ok"] for i, r in enumerate(test)]
    row_rand = [r["weak_ok"] + (k / n) * (r["strong_ok"] - r["weak_ok"]) for r in test]
    rng = random.Random(BOOTSTRAP_SEED)
    acc_draws, surf_draws, rand_draws = [], [], []
    for _ in range(BOOTSTRAP_RESAMPLES):
        picks = [int(rng.random() * n) for _ in range(n)]
        acc = math.fsum(row_cal[i] for i in picks) / n
        acc_draws.append(acc)
        surf_draws.append(acc - math.fsum(row_surf[i] for i in picks) / n)
        rand_draws.append(acc - math.fsum(row_rand[i] for i in picks) / n)

    def interval(draws):
        ordered = sorted(draws)
        low = ordered[int(0.025 * (len(ordered) - 1))]
        high = ordered[int(math.ceil(0.975 * (len(ordered) - 1)))]
        return [round(low, 4), round(high, 4)]

    surf_ci, rand_ci = interval(surf_draws), interval(rand_draws)

    return {
        "validation_size": len(val),
        "test_size": n,
        "isotonic_bins": len(profile),
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "weak_only_acc": round(weak_acc, 4),
        "strong_only_acc": round(strong_acc, 4),
        "structural_headroom": round(headroom, 4),
        "raw_threshold_acc": round(raw_acc, 4),
        "raw_threshold_escalations": len(raw_esc),
        "calibrated_cascade_acc": round(cal_acc, 4),
        "calibrated_escalations": k,
        "strong_calls_saved_ratio": round(1.0 - (k / n), 4),
        "surface_control_acc_at_same_k": round(surf_acc, 4),
        "random_control_acc_at_same_k": round(rand_acc, 4),
        "beats_surface_control": cal_acc > surf_acc,
        "beats_random_control": cal_acc > rand_acc,
        "bootstrap": {
            "scope": "Percentile intervals over resampled test rows. Reported, not gated.",
            "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED,
            "calibrated_cascade_acc_ci95": interval(acc_draws),
            "gain_over_surface_control_ci95": surf_ci,
            "gain_over_random_control_ci95": rand_ci,
            "gain_over_surface_control_excludes_zero": surf_ci[0] > 0.0,
            "gain_over_random_control_excludes_zero": rand_ci[0] > 0.0,
        },
    }


def _eval_quality_dial(section: dict) -> dict:
    """Hybrid LLM quality dial (arXiv:2404.14618): one threshold per dial.

    For each dial, escalate the same calibrated scores and report accuracy,
    strong-call rate, and the share of the weak->strong quality gap captured.
    The dial is a runtime posture, not a learned router, so the check is that
    escalation counts rise monotonically from cost to quality.
    """
    test = section["test"]
    val = section["validation"]
    profile = calibration.fit_isotonic([(row["raw_conf"], row["weak_ok"]) for row in val])
    cal_pairs = [(calibration.calibrate_score(row["raw_conf"], profile), row["weak_ok"]) for row in test]
    n = len(test)
    weak_acc = sum(r["weak_ok"] for r in test) / n
    strong_acc = sum(r["strong_ok"] for r in test) / n
    gap = strong_acc - weak_acc
    dials = {}
    for name in ("cost", "balanced", "quality"):
        preset = calibration.QUALITY_DIALS[name]
        threshold = preset["threshold"]
        # max_escalations caps strong calls per submission; with a two-model
        # ladder at most one escalation can fire, so the cap binds only at 0.
        esc = [i for i, (p, _) in enumerate(cal_pairs) if p < threshold] \
            if preset["max_escalations"] > 0 else []
        acc = sum(r["strong_ok"] if i in esc else r["weak_ok"] for i, r in enumerate(test)) / n
        dials[name] = {
            "threshold": threshold,
            "max_escalations": preset["max_escalations"],
            "escalations": len(esc),
            "strong_call_rate": round(len(esc) / n, 4),
            "accuracy": round(acc, 4),
            "quality_gap_captured": round((acc - weak_acc) / gap, 4) if gap > 0 else 0.0,
        }
    counts = [dials[name]["escalations"] for name in ("cost", "balanced", "quality")]
    return {
        "weak_only_acc": round(weak_acc, 4),
        "strong_only_acc": round(strong_acc, 4),
        "quality_gap": round(gap, 4),
        "dials": dials,
        "escalations_monotone": counts[0] <= counts[1] <= counts[2],
    }


def _eval_verified_cache() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        with patch.dict(os.environ, {"AVDR_STATE_DIR": tmp}, clear=False):
            q = {"task": {"type": "choice", "instructions": "Select one", "criteria": {"code": "c", "write": "w"}}}
            ans = {"type": "choice", "choice": "code", "confidence": 0.95, "probabilities": {"code": 0.95, "write": 0.05}}
            cache.cache_put("typesafe/jev-latest", "Local intent descriptors: code or tests", q, ans, ttl=300.0, now=1000.0)
            hit = cache.cache_get("typesafe/jev-latest", "Local intent descriptors: code or tests", q, delta=0.05, now=1010.0)
            # Breaching error budget delta=0.05 (1 error out of 2 observations = 0.5 > 0.05) must evict entry.
            kept_after_error = cache.cache_record_feedback(
                "typesafe/jev-latest", "Local intent descriptors: code or tests", q, matched=False, delta=0.05, now=1015.0
            )
            after_evict = cache.cache_get("typesafe/jev-latest", "Local intent descriptors: code or tests", q, delta=0.05, now=1020.0)
            return {
                "cache_hit_ok": hit == ans,
                "evicted_on_budget_breach": (not kept_after_error) and (after_evict is None),
            }


def _eval_certified_threshold(params: dict, section: dict) -> dict:
    """Certified acceptance threshold: the fixture result and a coverage check of the procedure.

    The fixture is far too small for a bound, and the report says so instead of
    naming a threshold. The simulation draws labelled samples from a population
    whose true error rate at each threshold is known, and counts how often the
    procedure returns a threshold whose true error rate exceeds alpha. That
    share must stay within delta. The first invalid threshold sits just above
    alpha, which is the hardest case for the procedure.
    """
    alpha, delta = params["alpha"], params["delta"]
    profile = calibration.fit_isotonic([(row["raw_conf"], row["weak_ok"]) for row in section["validation"]])
    fixture_pairs = [(calibration.calibrate_score(row["raw_conf"], profile), bool(row["weak_ok"]))
                     for row in section["test"]]
    fixture = calibration.certify_threshold(fixture_pairs, alpha=alpha, delta=delta)

    levels = params["simulation"]["levels"]
    grid = tuple(level["score"] for level in levels)
    true_risk = {}
    for idx, level in enumerate(levels):
        accepted = levels[:idx + 1]
        true_risk[level["score"]] = math.fsum(1.0 - row["accuracy"] for row in accepted) / len(accepted)
    rng = random.Random(params["simulation"]["seed"])
    trials = params["simulation"]["trials"]
    size = params["simulation"]["sample_size"]
    violations = certified = searched = rejected = 0
    coverage = 0.0
    for _ in range(trials):
        pairs = []
        for _ in range(size):
            level = levels[int(rng.random() * len(levels))]
            pairs.append((level["score"], rng.random() < level["accuracy"]))
        result = calibration.certify_threshold(pairs, alpha=alpha, delta=delta, grid=grid)
        searched += result["certified"]
        # The search is not trusted. Only what the exact checker accepts counts as certified.
        result = certify.checked(result, pairs, grid)
        rejected += result["checker"]["verdict"] == "rejected"
        if result["certified"]:
            certified += 1
            coverage += result["coverage"]
            violations += true_risk[result["threshold"]] > alpha
    rate = violations / trials
    return {
        "alpha": alpha, "delta": delta,
        "fixture": {key: fixture[key] for key in
                    ("certified", "threshold", "samples", "stopped_at", "stopped_with", "reason")},
        "simulation": {
            "scope": "Synthetic population with known error rates. Checks the procedure, not any model.",
            "trials": trials, "sample_size": size,
            "valid_thresholds": [score for score in grid if true_risk[score] <= alpha],
            "true_error_rate_by_threshold": {str(score): round(true_risk[score], 4) for score in grid},
            "certified_trials": certified,
            "mean_coverage_when_certified": round(coverage / certified, 4) if certified else None,
            "violations": violations, "violation_rate": round(rate, 4),
            "within_delta": rate <= delta,
            "exact_checker": {
                "scope": "Every threshold the floating-point search certified was checked again against "
                         "the same rows with the integer arithmetic of decision_router/spec.py.",
                "search_certified": searched, "accepted": certified, "rejected": rejected,
            },
        },
    }


def _eval_description_lint(section: dict, catalogs: list) -> dict:
    """Regression fixtures for the description lint. Not a benchmark of real attacks."""
    benign = list(section["benign"])
    for entries in catalogs:
        benign.extend(item["description"] for item in entries)
    false_flags = [text for text in benign if catalog.lint_description(text)]
    missed = []
    for case in section["manipulated"]:
        kinds = catalog.lint_description(case["text"])
        if not set(case["expect"]) <= set(kinds):
            missed.append({"id": case["id"], "got": list(kinds)})
    return {
        "scope": "Hand-written wording in the style ToolTweak and ToolHijacker describe. "
                 "Optimized or paraphrased attacks are out of scope and can pass.",
        "benign_total": len(benign), "benign_flagged": len(false_flags),
        "manipulated_total": len(section["manipulated"]),
        "manipulated_flagged": len(section["manipulated"]) - len(missed),
        "missed": missed,
        "all_pass": not false_flags and not missed,
    }


def run_evaluation(dataset_path: Path = DEFAULT_DATASET) -> dict:
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    intent = _eval_intent_negation(data["intent_negation"])
    privacy = _eval_privacy_unicode(data["privacy_unicode"])
    tools = _eval_tool_retrieval(data["tool_retrieval"])
    cal = _eval_calibration_cascade(data["calibration_cascade"])
    dial = _eval_quality_dial(data["calibration_cascade"])
    vcache = _eval_verified_cache()
    certified = _eval_certified_threshold(data["certified_threshold"], data["calibration_cascade"])
    lint = _eval_description_lint(
        data["description_lint"], [catalog.BUILTIN, _SETTINGS["catalog"], data["tool_retrieval"]["catalog"]])
    runtime = run_runtime()
    shortlist = _eval_runtime_shortlist(data["tool_retrieval"])
    simulation_pass = (
        intent["passed"] == intent["total"]
        and intent["negation_false_positives"] == 0
        and privacy["passed"] == privacy["total"]
        and privacy["raw_leaks"] == 0
        and tools["hybrid_rrf_mrr_at_3"] > tools["dense_mrr_at_3"]
        and tools["abstention_precision"] == 1.0
        and tools["abstention_recall"] == 1.0
        and cal["ece_after"] < cal["ece_before"]
        and cal["beats_surface_control"]
        and cal["beats_random_control"]
        and dial["escalations_monotone"]
        and vcache["cache_hit_ok"]
        and vcache["evicted_on_budget_breach"]
        and certified["simulation"]["within_delta"]
        and certified["simulation"]["exact_checker"]["rejected"] == 0
        and lint["all_pass"]
    )
    return {
        "schema_version": data["schema_version"],
        "all_pass": simulation_pass and runtime["all_pass"] and shortlist["all_pass"],
        "runtime": runtime,
        "runtime_shortlist": shortlist,
        "component_simulations": {
            "all_pass": simulation_pass,
            "scope": "Frozen fixtures (v0.5.0 sets plus v0.7.0 lint and certification sets; v0.8.0 adds "
                     "the exact checker to the certification simulation). "
                     "No live model performance measurements.",
            "tool_retrieval": "Supplied dense ranks and abstention scores. The gate uses raw queries. "
                              "The descriptor comparison is diagnostic only.",
            "calibration_cascade": "Supplied correctness flags. Escalations use strong_ok without conflict arbitration.",
            "quality_dial": "Same synthetic calibration profile and flags. Runtime defaults omit the fitted profile.",
            "certified_threshold": "The fixture is too small to certify anything. The gate is the coverage "
                                   "simulation on a synthetic population, counted after the exact checker.",
            "description_lint": "Hand-written regression wording. No claim about real attack detection rates.",
        },
        "intent_negation": intent,
        "privacy_unicode": privacy,
        "tool_retrieval": tools,
        "calibration_cascade": cal,
        "quality_dial": dial,
        "verified_cache": vcache,
        "certified_threshold": certified,
        "description_lint": lint,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true",
                      help="Send only the fixed public cases to BizRouter (up to 20 paid provider requests).")
    mode.add_argument("--telemetry", choices=("script", "route", "model", "quality_dial", "threshold_source"),
                      help="Summarize this machine's opt-in telemetry by one field. Sends nothing.")
    args = parser.parse_args(argv)
    if args.telemetry:
        print(json.dumps(cache.telemetry_summary(args.telemetry), ensure_ascii=False, indent=2))
        return 0
    report = run_runtime(live=True) if args.live else run_evaluation()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    # Live label misses are observations. An incomplete measurement is an execution failure.
    return 0 if report["completed" if args.live else "all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

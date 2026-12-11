"""Offline evaluation harness for intent/negation, privacy/Unicode, hybrid RRF, abstention, and UCCI/CAUC calibration."""

import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from . import cache, calibration, catalog, inputs


DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "eval" / "dataset.json"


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


def _eval_tool_retrieval(section: dict) -> dict:
    records, examples = catalog.entries_with_examples({"catalog": section["catalog"]})
    names = list(records.keys())
    dense_mrr = 0.0
    hybrid_mrr = 0.0
    dense_r3 = 0
    hybrid_r3 = 0
    for case in section["hybrid_cases"]:
        dense_order = case["dense_rank"]
        lex = catalog.bm25_scores(case["query"], records, examples=examples)
        hybrid_order = catalog.reciprocal_rank_fusion(dense_order, lex, rrf_k=60)
        dense_mrr += _mrr_at_k(dense_order, case["expected"], 3)
        hybrid_mrr += _mrr_at_k(hybrid_order, case["expected"], 3)
        dense_r3 += int(case["expected"] in dense_order[:3])
        hybrid_r3 += int(case["expected"] in hybrid_order[:3])
    n_h = max(1, len(section["hybrid_cases"]))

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


def run_evaluation(dataset_path: Path = DEFAULT_DATASET) -> dict:
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    intent = _eval_intent_negation(data["intent_negation"])
    privacy = _eval_privacy_unicode(data["privacy_unicode"])
    tools = _eval_tool_retrieval(data["tool_retrieval"])
    cal = _eval_calibration_cascade(data["calibration_cascade"])
    dial = _eval_quality_dial(data["calibration_cascade"])
    vcache = _eval_verified_cache()
    all_pass = (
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
    )
    return {
        "schema_version": data["schema_version"],
        "all_pass": all_pass,
        "intent_negation": intent,
        "privacy_unicode": privacy,
        "tool_retrieval": tools,
        "calibration_cascade": cal,
        "quality_dial": dial,
        "verified_cache": vcache,
    }


def main() -> int:
    report = run_evaluation()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

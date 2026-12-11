"""Post-hoc isotonic calibration (UCCI), unified cascade reliability (CAUC), and agreement arbitration."""

from dataclasses import dataclass, field
import math


DEFAULT_THRESHOLD = 0.8
MAX_BINS = 64


@dataclass(frozen=True)
class CalibrationConfig:
    threshold: float = DEFAULT_THRESHOLD
    min_margin: float | None = None
    profiles: dict = field(default_factory=dict)


def strength(answer: dict) -> float:
    """Scalar confidence strength: max(p, 1-p) for noul, confidence for choice/score."""
    if answer["type"] == "noul":
        return max(answer["noul"], 1.0 - answer["noul"])
    return float(answer.get("confidence", 1.0))


def margin(answer: dict) -> float | None:
    """Top-1 minus top-2 probability margin; None when no distribution is present."""
    if answer["type"] == "noul":
        return abs(2.0 * float(answer["noul"]) - 1.0)
    probs = answer.get("probabilities")
    if not isinstance(probs, dict) or len(probs) < 2:
        return None
    ranked = sorted((float(v) for v in probs.values()), reverse=True)
    return max(0.0, min(1.0, ranked[0] - ranked[1]))


def normalized_entropy(answer: dict) -> float | None:
    """Normalized Shannon entropy in [0, 1]; 0 = certain, 1 = uniform."""
    if answer["type"] == "noul":
        p = float(answer["noul"])
        values = [p, 1.0 - p]
    else:
        probs = answer.get("probabilities")
        if not isinstance(probs, dict) or len(probs) < 2:
            return None
        values = [float(v) for v in probs.values()]
    k = len(values)
    entropy = -math.fsum(p * math.log(p) for p in values if p > 0.0)
    denom = math.log(k)
    return max(0.0, min(1.0, entropy / denom)) if denom > 0 else 0.0


def fit_isotonic(pairs: list[tuple[float, float]]) -> list[dict]:
    """Pool-Adjacent-Violators (PAVA) isotonic calibration with tied-x pre-pooling and full-range bin compression."""
    if not pairs:
        return []
    grouped: dict[float, list[float]] = {}
    for raw_x, raw_y in pairs:
        if type(raw_x) not in (int, float) or type(raw_y) not in (int, float):
            raise ValueError("calibration pairs must be numeric")
        x = float(raw_x)
        y = float(raw_y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("calibration pairs must be finite")
        x = round(max(0.0, min(1.0, x)), 6)
        y = max(0.0, min(1.0, y))
        entry = grouped.get(x)
        if entry is None:
            grouped[x] = [y, 1.0, x]
        else:
            entry[0] += y
            entry[1] += 1.0

    # Pool adjacent violators over strictly increasing x values.
    blocks: list[list[float]] = []
    for x in sorted(grouped):
        blocks.append(grouped[x])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) >= (blocks[-1][0] / blocks[-1][1]):
            right = blocks.pop()
            left = blocks[-1]
            left[0] += right[0]
            left[1] += right[1]
            left[2] = right[2]

    # Compress to MAX_BINS by merging the adjacent pair with smallest probability jump (preserving full range).
    while len(blocks) > MAX_BINS:
        best_idx = 0
        best_gap = float("inf")
        for i in range(len(blocks) - 1):
            p_left = blocks[i][0] / blocks[i][1]
            p_right = blocks[i + 1][0] / blocks[i + 1][1]
            gap = abs(p_right - p_left)
            if gap < best_gap:
                best_gap = gap
                best_idx = i
        right = blocks.pop(best_idx + 1)
        left = blocks[best_idx]
        left[0] += right[0]
        left[1] += right[1]
        left[2] = right[2]
        # Re-enforce monotonicity after compression merge.
        while best_idx > 0 and (blocks[best_idx - 1][0] / blocks[best_idx - 1][1]) >= (blocks[best_idx][0] / blocks[best_idx][1]):
            merged = blocks.pop(best_idx)
            blocks[best_idx - 1][0] += merged[0]
            blocks[best_idx - 1][1] += merged[1]
            blocks[best_idx - 1][2] = merged[2]
            best_idx -= 1

    result = []
    for sum_y, count, max_x in blocks:
        p = max(0.0, min(1.0, sum_y / count))
        result.append({"max_x": round(max_x, 6), "p": round(p, 6)})
    return result


def calibrate_score(raw: float, profile: list[dict] | None) -> float:
    """Map raw score onto calibrated reliability using a monotone isotonic bin profile."""
    clamped = max(0.0, min(1.0, float(raw)))
    if not profile:
        return clamped
    for entry in profile:
        if clamped <= entry["max_x"]:
            return entry["p"]
    return profile[-1]["p"]


def expected_calibration_error(pairs: list[tuple[float, float]], bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over (predicted_prob, is_correct) pairs."""
    if not pairs or bins <= 0:
        return 0.0
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for pred, label in pairs:
        p = max(0.0, min(1.0, float(pred)))
        idx = min(bins - 1, int(p * bins))
        buckets[idx].append((p, float(label)))
    n = len(pairs)
    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        avg_conf = math.fsum(p for p, _ in bucket) / len(bucket)
        avg_acc = math.fsum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return ece


def _valid_prob(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and 0.0 <= float(value) <= 1.0


def load_config(settings: dict) -> CalibrationConfig:
    """Validate optional calibration settings; defaults preserve v0.2.1 threshold=0.8."""
    raw = settings.get("calibration")
    if raw is None:
        return CalibrationConfig()
    if not isinstance(raw, dict):
        raise ValueError("invalid calibration")
    allowed_keys = {"threshold", "min_margin", "models"}
    if set(raw) - allowed_keys:
        raise ValueError("invalid calibration keys")
    threshold = raw.get("threshold", DEFAULT_THRESHOLD)
    if not _valid_prob(threshold) or float(threshold) <= 0.0:
        raise ValueError("invalid calibration threshold")
    min_margin = raw.get("min_margin")
    if min_margin is not None and not _valid_prob(min_margin):
        raise ValueError("invalid calibration min_margin")
    models_raw = raw.get("models", {})
    if not isinstance(models_raw, dict) or len(models_raw) > 8:
        raise ValueError("invalid calibration models")
    profiles = {}
    for model_name, bins_raw in models_raw.items():
        if not isinstance(model_name, str) or not isinstance(bins_raw, list) or not 1 <= len(bins_raw) <= MAX_BINS:
            raise ValueError("invalid calibration profile")
        parsed = []
        prev_x = -1.0
        prev_p = -1.0
        for row in bins_raw:
            if not isinstance(row, dict) or set(row) != {"max_x", "p"}:
                raise ValueError("invalid calibration bin")
            if not _valid_prob(row["max_x"]) or not _valid_prob(row["p"]):
                raise ValueError("invalid calibration bin values")
            x_val, p_val = float(row["max_x"]), float(row["p"])
            if x_val <= prev_x or p_val < prev_p:
                raise ValueError("non-monotone calibration profile")
            prev_x, prev_p = x_val, p_val
            parsed.append({"max_x": x_val, "p": p_val})
        profiles[model_name] = parsed
    return CalibrationConfig(
        threshold=float(threshold),
        min_margin=float(min_margin) if min_margin is not None else None,
        profiles=profiles,
    )


def reliability(answer: dict, model: str, cal: CalibrationConfig) -> float:
    """Compute unified reliability score (CAUC): calibrated via model profile if configured."""
    raw = strength(answer)
    return calibrate_score(raw, cal.profiles.get(model))


def should_escalate(answer: dict, *, model: str, cal: CalibrationConfig) -> bool:
    """Return True when reliability falls below threshold or margin falls below min_margin."""
    if reliability(answer, model, cal) < cal.threshold:
        return True
    if cal.min_margin is not None:
        m = margin(answer)
        if m is not None and m < cal.min_margin:
            return True
    return False


def answers_agree(first: dict, second: dict) -> bool:
    """True when two cascade answers concur on label, binary polarity, or rubric band."""
    if first.get("type") != second.get("type"):
        return False
    kind = first["type"]
    if kind == "choice":
        return first.get("choice") == second.get("choice")
    if kind == "noul":
        return (float(first["noul"]) >= 0.5) == (float(second["noul"]) >= 0.5)
    return abs(float(first["score"]) - float(second["score"])) <= 0.5


def arbitrate_cascade(first: dict, second: dict, *, first_model: str, second_model: str,
                      cal: CalibrationConfig) -> dict:
    """Compare escalated cascade outputs on a shared reliability scale (CAUC + agreement)."""
    agreed = answers_agree(first, second)
    r1 = reliability(first, first_model, cal)
    r2 = reliability(second, second_model, cal)
    preferred = second_model if (not agreed and r2 >= r1) else (first_model if not agreed else second_model)
    return {
        "agreed": agreed,
        "first_reliability": round(r1, 4),
        "second_reliability": round(r2, 4),
        "preferred": preferred,
    }

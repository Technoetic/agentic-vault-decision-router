"""Opt-in shadow policy logging, boundary exploration and off-policy evaluation.

A candidate escalation threshold is evaluated beside the live threshold. With
``epsilon = 0`` this is pure shadow logging: the candidate decision is recorded
and routing is unchanged. With ``epsilon > 0``, when the candidate disagrees
with the live policy inside a band around the live threshold, the candidate
action is taken with probability ``epsilon`` and the live action otherwise.
The propensity of the action actually taken is recorded either way, which is
what later off-policy evaluation needs. Outside the band, or when the two
policies agree, the action is deterministic and its propensity is 1.

The log holds no prompt text, answer text, label names or catalog entries: a
random event id, the model name, numeric strength/margin, thresholds, actions
and the propensity only. Rewards are never invented here; a user who labels an
event adds a numeric ``reward`` to a copy of the row before running the OPE
estimators (IPS, SNIPS and doubly robust, following the Open Bandit Pipeline
pattern, Apache-2.0; no code or dependency is taken from it).
"""

from dataclasses import dataclass
import json
import math
import re
import secrets
import time

from .calibration import SettingError
from .host import state_db_path
from .providers import JEV


SCHEMA = "avdr.shadow/1"
MAX_SHADOW_BYTES = 256 * 1024
MAX_OPE_ROWS = 20000
ACTIONS = ("accept", "escalate")
_OVERRIDES = frozenset({"cost_budget", "daily_cap"})
_EVENT_ID = re.compile(r"^[0-9a-f]{32}$")
_SHADOW_KEYS = ("enabled", "threshold", "epsilon", "band")
_RANGE = ('an object with only enabled, threshold, epsilon and band; threshold above 0 '
          'and at most 1, epsilon from 0 to 0.5, band from 0 to 0.5')


@dataclass(frozen=True)
class ShadowConfig:
    threshold: float = 0.7
    epsilon: float = 0.0
    band: float = 0.1


def _valid_number(value, low, high, *, inclusive_low=True):
    if type(value) not in (int, float):
        return False
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        return False
    return (low <= value if inclusive_low else low < value) and value <= high


def load_config(settings: dict) -> ShadowConfig | None:
    """Validate optional shadow-policy settings; None when disabled (the default)."""
    raw = settings.get("shadow_policy")
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - set(_SHADOW_KEYS):
        raise SettingError("shadow_policy", _RANGE)
    if type(raw.get("enabled", False)) is not bool:
        raise SettingError("shadow_policy.enabled", "true or false")
    if not raw.get("enabled", False):
        return None
    threshold = raw.get("threshold", 0.7)
    if not _valid_number(threshold, 0.0, 1.0, inclusive_low=False):
        raise SettingError("shadow_policy.threshold", "a number above 0 and at most 1")
    epsilon = raw.get("epsilon", 0.0)
    if not _valid_number(epsilon, 0.0, 0.5):
        raise SettingError("shadow_policy.epsilon", "a number from 0 to 0.5")
    band = raw.get("band", 0.1)
    if not _valid_number(band, 0.0, 0.5):
        raise SettingError("shadow_policy.band", "a number from 0 to 0.5")
    return ShadowConfig(threshold=float(threshold), epsilon=float(epsilon), band=float(band))


def decide(*, strength: float, current_threshold: float, candidate_threshold: float,
           margin_trigger: bool = False, epsilon: float = 0.0, band: float = 0.1,
           draw: float | None = None) -> dict:
    """Choose the live action, exploring the candidate action with prob. epsilon.

    Exploration is eligible only where the policies disagree and the strength
    is within ``band`` of the live threshold. To give every disagreement
    support, set ``band`` at least as large as the gap between the thresholds.
    ``draw`` is injectable for tests; by default a fresh uniform draw is used.
    """
    for name, value, low, high in (
            ("strength", strength, 0.0, 1.0),
            ("current_threshold", current_threshold, 0.0, 1.0),
            ("candidate_threshold", candidate_threshold, 0.0, 1.0),
            ("epsilon", epsilon, 0.0, 0.5),
            ("band", band, 0.0, 0.5)):
        if not _valid_number(value, low, high, inclusive_low=name not in
                             ("current_threshold", "candidate_threshold")):
            raise ValueError(f"invalid {name}")
    if type(margin_trigger) is not bool:
        raise ValueError("invalid margin_trigger")
    current = strength < current_threshold or margin_trigger
    candidate = strength < candidate_threshold or margin_trigger
    eligible = current != candidate and abs(strength - current_threshold) <= band and epsilon > 0
    explored = False
    if eligible:
        if draw is None:
            draw = secrets.randbelow(1_000_000) / 1_000_000
        if not _valid_number(draw, 0.0, 1.0) or draw >= 1.0:
            raise ValueError("invalid draw")
        explored = draw < epsilon
    action = candidate if explored else current
    if explored:
        propensity = float(epsilon)
    elif eligible:
        propensity = 1.0 - float(epsilon)
    else:
        propensity = 1.0
    return {
        "current_action": "escalate" if current else "accept",
        "candidate_action": "escalate" if candidate else "accept",
        "logging_action": "escalate" if action else "accept",
        "escalate": action,
        "eligible": eligible,
        "explored": explored,
        "propensity": propensity,
    }


def _clean_record(event: dict) -> dict | None:
    """Rebuild a shadow row from fixed fields and numbers only, or return None."""
    if not isinstance(event, dict):
        return None
    event_id = event.get("event_id")
    if not isinstance(event_id, str) or not _EVENT_ID.fullmatch(event_id):
        return None
    if event.get("model") != JEV:
        return None
    numbers = {}
    for key, low, high in (("strength", 0.0, 1.0), ("current_threshold", 0.0, 1.0),
                           ("candidate_threshold", 0.0, 1.0), ("epsilon", 0.0, 0.5),
                           ("band", 0.0, 0.5)):
        value = event.get(key)
        if not _valid_number(value, low, high, inclusive_low=key == "strength"
                             or key in ("epsilon", "band")):
            return None
        numbers[key] = round(float(value), 6)
    margin = event.get("margin")
    if margin is not None:
        if not _valid_number(margin, 0.0, 1.0):
            return None
        margin = round(float(margin), 6)
    propensity = event.get("propensity")
    if propensity is not None:
        if not _valid_number(propensity, 0.0, 1.0, inclusive_low=False):
            return None
        propensity = round(float(propensity), 6)
    if event.get("logging_action") not in ACTIONS or event.get("candidate_action") not in ACTIONS:
        return None
    if type(event.get("explored")) is not bool:
        return None
    agreed = event.get("agreed")
    meta_verified = event.get("meta_verified")
    if agreed is not None and type(agreed) is not bool:
        return None
    if meta_verified is not None and type(meta_verified) is not bool:
        return None
    override = event.get("override")
    if override is not None and override not in _OVERRIDES:
        return None
    ts = event.get("ts")
    if ts is not None and not _valid_number(ts, 0.0, 1e12):
        return None
    return {
        "schema": SCHEMA,
        "ts": round(float(ts), 3) if ts is not None else round(time.time(), 3),
        "event_id": event_id,
        "model": JEV,
        **numbers,
        "margin": margin,
        "logging_action": event["logging_action"],
        "candidate_action": event["candidate_action"],
        "propensity": propensity,
        "explored": event["explored"],
        "agreed": agreed,
        "meta_verified": meta_verified,
        "override": override,
    }


def record_shadow(event: dict) -> bool:
    """Append one allowlisted shadow row to size-bounded local shadow.jsonl."""
    clean = _clean_record(event)
    if clean is None:
        return False
    try:
        path = state_db_path("shadow.jsonl")
        line = json.dumps(clean, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
        if path.is_file() and path.stat().st_size >= MAX_SHADOW_BYTES:
            existing = path.read_bytes()
            tail = existing[-(MAX_SHADOW_BYTES // 2):]
            newline = tail.find(b"\n")
            kept = tail[newline + 1:] if newline >= 0 else b""
            path.write_bytes(kept + line.encode("utf-8"))
        else:
            with path.open("a", encoding="utf-8") as fp:
                fp.write(line)
    except (OSError, ValueError, TypeError):
        return False
    return True


def _action_value(value) -> bool | None:
    if type(value) is bool:
        return value
    if value in ACTIONS:
        return value == "escalate"
    return None


def _validate_ope_rows(rows) -> list[dict]:
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a JSON list")
    if len(rows) > MAX_OPE_ROWS:
        raise ValueError("too many rows")
    parsed = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be an object")
        logging_action = _action_value(row.get("logging_action", row.get("action")))
        candidate_action = _action_value(row.get("candidate_action"))
        if logging_action is None or candidate_action is None:
            raise ValueError("actions must be accept/escalate or true/false")
        reward = row.get("reward")
        if not _valid_number(reward, -10.0, 10.0):
            raise ValueError("reward must be a finite number from -10 to 10")
        propensity = row.get("propensity")
        if propensity is not None and not _valid_number(propensity, 0.0, 1.0, inclusive_low=False):
            raise ValueError("propensity must be above 0 and at most 1, or null")
        strength = row.get("strength")
        if strength is not None and not _valid_number(strength, 0.0, 1.0):
            raise ValueError("strength must be a number from 0 to 1")
        mu_candidate = row.get("mu_candidate")
        mu_logging = row.get("mu_logging")
        if (mu_candidate is None) != (mu_logging is None):
            raise ValueError("mu_candidate and mu_logging must be given together")
        if mu_candidate is not None and not (_valid_number(mu_candidate, -10.0, 10.0)
                                             and _valid_number(mu_logging, -10.0, 10.0)):
            raise ValueError("mu values must be finite numbers from -10 to 10")
        override = row.get("override")
        if override is not None and override not in _OVERRIDES:
            raise ValueError("unknown override")
        parsed.append({
            "logging_action": logging_action,
            "candidate_action": candidate_action,
            "reward": float(reward),
            "propensity": float(propensity) if propensity is not None else None,
            "strength": float(strength) if strength is not None else None,
            "mu_candidate": float(mu_candidate) if mu_candidate is not None else None,
            "mu_logging": float(mu_logging) if mu_logging is not None else None,
            "override": override,
        })
    return parsed


_STRENGTH_BINS = (0.5, 0.6, 0.7, 0.8, 0.9)


def _strength_bin(strength: float | None) -> int:
    if strength is None:
        return len(_STRENGTH_BINS)
    for index, edge in enumerate(_STRENGTH_BINS):
        if strength < edge:
            return index
    return len(_STRENGTH_BINS)


def _cross_fitted_mu(rows: list[dict]) -> tuple[list[float], list[float]]:
    """Out-of-fold binned reward model by strength bin and action.

    Five deterministic folds by row order. Each bin/action mean is shrunk
    toward that action's out-of-fold global mean with five pseudo-rows, so a
    sparse bin cannot produce an extreme doubly-robust correction.
    """
    mu_candidate = [0.0] * len(rows)
    mu_logging = [0.0] * len(rows)
    folds = 5 if len(rows) >= 10 else 2
    for fold in range(folds):
        train = [row for index, row in enumerate(rows) if index % folds != fold]
        action_totals = {False: [0.0, 0], True: [0.0, 0]}
        bin_totals = {}
        for row in train:
            action = row["logging_action"]
            action_totals[action][0] += row["reward"]
            action_totals[action][1] += 1
            key = (_strength_bin(row["strength"]), action)
            total, count = bin_totals.get(key, (0.0, 0))
            bin_totals[key] = (total + row["reward"], count + 1)
        overall = math.fsum(row["reward"] for row in train) / len(train) if train else 0.0

        def predict(strength, action):
            total, count = action_totals[action]
            action_mean = total / count if count else overall
            bin_total, bin_count = bin_totals.get((_strength_bin(strength), action), (0.0, 0))
            return (bin_total + 5.0 * action_mean) / (bin_count + 5.0)

        for index, row in enumerate(rows):
            if index % folds != fold:
                continue
            mu_candidate[index] = predict(row["strength"], row["candidate_action"])
            mu_logging[index] = predict(row["strength"], row["logging_action"])
    return mu_candidate, mu_logging


def off_policy_evaluation(rows, *, clip_weight: float | None = None) -> dict:
    """Estimate a candidate policy's mean reward from logged actions.

    Rows whose candidate action differs from the logged action need a
    propensity below 1: a deterministic log gives that counterfactual no
    support, so the estimators return null instead of a biased number.
    ``clip_weight`` optionally caps importance weights, trading bias for
    variance; the cap is reported when used.
    """
    parsed = _validate_ope_rows(rows)
    if clip_weight is not None and not _valid_number(clip_weight, 0.0, 1e6, inclusive_low=False):
        raise ValueError("clip_weight must be a positive finite number")
    result = {
        "schema": "avdr.ope/1",
        "rows": len(parsed),
        "matched": 0,
        "differing": 0,
        "unsupported": 0,
        "logging_policy_value": None,
        "candidate_escalation_rate": None,
        "ips": None,
        "snips": None,
        "doubly_robust": None,
        "reward_model": None,
        "effective_sample_size": None,
        "max_weight": None,
        "clip_weight": float(clip_weight) if clip_weight is not None else None,
        "reason": None,
        "note": ("Rewards are user-supplied. IPS/SNIPS need the recorded propensity to be "
                 "the true logging probability; doubly robust also uses a reward model. "
                 "None of these repairs unlogged confounding or missing support."),
    }
    if not parsed:
        result["reason"] = "no_rows"
        return result
    result["logging_policy_value"] = round(
        math.fsum(row["reward"] for row in parsed) / len(parsed), 8)
    result["candidate_escalation_rate"] = round(
        sum(row["candidate_action"] for row in parsed) / len(parsed), 8)
    weights = []
    for row in parsed:
        matched = row["logging_action"] == row["candidate_action"]
        result["matched"] += matched
        result["differing"] += not matched
        unsupported = (row["override"] is not None or row["propensity"] is None
                       or (not matched and row["propensity"] >= 1.0))
        result["unsupported"] += unsupported
        weight = 1.0 / row["propensity"] if matched and row["propensity"] else 0.0
        if clip_weight is not None:
            weight = min(weight, float(clip_weight))
        weights.append(weight)
    if result["unsupported"]:
        result["reason"] = "unsupported_counterfactual_rows"
        return result
    count = len(parsed)
    weight_sum = math.fsum(weights)
    result["ips"] = round(math.fsum(
        weight * row["reward"] for weight, row in zip(weights, parsed)) / count, 8)
    result["snips"] = round(math.fsum(
        weight * row["reward"] for weight, row in zip(weights, parsed)) / weight_sum, 8) \
        if weight_sum > 0 else None
    if all(row["mu_candidate"] is not None for row in parsed):
        mu_candidate = [row["mu_candidate"] for row in parsed]
        mu_logging = [row["mu_logging"] for row in parsed]
        result["reward_model"] = "supplied"
    else:
        mu_candidate, mu_logging = _cross_fitted_mu(parsed)
        result["reward_model"] = "cross_fitted_strength_bin_action"
    result["doubly_robust"] = round(math.fsum(
        mu_c + weight * (row["reward"] - mu_l)
        for weight, row, mu_c, mu_l in zip(weights, parsed, mu_candidate, mu_logging)
    ) / count, 8)
    result["effective_sample_size"] = round(
        weight_sum * weight_sum / math.fsum(weight * weight for weight in weights), 4) \
        if weight_sum > 0 else 0.0
    result["max_weight"] = round(max(weights), 8) if weights else None
    result["reason"] = "estimated"
    return result

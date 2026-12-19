"""Anytime-valid monitoring of bounded rates, sequential E-detectors, alert triage,
and label-free feature-drift summaries.

For each candidate mean ``mu`` on a fixed grid, the confidence sequence
maintains the log-wealth of a test martingale

    W_t(mu) = prod_i (1 + lambda_i(mu) * (x_i - mu)),

where ``lambda_i`` is predictable: it is chosen from the observations before
``x_i`` only, and bounded so every factor stays positive for ``x_i`` in
[0, 1]. The lower side bets only with ``lambda_i >= 0`` and the upper side
only with ``lambda_i <= 0``, each at ``alpha/2``. By Ville's inequality, the
resulting interval contains a constant conditional mean simultaneously at
every time with probability at least ``1 - alpha``; the one-sided lower
bound also stays valid when every conditional mean is at most the candidate.
Looking at the interval repeatedly therefore does not spend the error budget
again.

This is the betting formulation of Howard et al. (Operations Research, 2021)
and Ramdas et al.'s safe anytime-valid inference (Statistical Science, 2023),
in the spirit of the confseq package (MIT). Sequential changepoint detection
uses a discrete-mixture betting E-detector (Shiryaev-Roberts and CUSUM
recursions) following Shin, Ramdas and Rinaldo (arXiv:2203.03532), with alert
triage modeled on AstroQ's revisit/needs_confirmation contract and BioQ's
independent-run guard, and label-free input drift modeled on arXiv:2105.01714.
No code is copied and no dependency is added.
"""

import math

from .shadow import FAILURE_KINDS


SCHEMA = "avdr.confidence-sequence/1"
EDETECTOR_SCHEMA = "avdr.e-detector/1"
DRIFT_SCHEMA = "avdr.feature-drift/1"
DEFAULT_ALPHA = 0.05
DEFAULT_E_GAMMA = 0.01
# Fixed vocabulary of audit flags for evaluation and rate rows (v0.17.0).
# Every flag is derived from local rules or supplied fields; no extra model call.
AUDIT_FLAGS = ("query_names_answer", "exact_name_shortcut", "catalog_lint",
               "delimiter_spoof", "pii_or_secret_leak", "user_flagged")
GRID_POINTS = 201
MIN_DRIFT_ROWS = 20
DRIFT_TVD_WARNING = 0.25
_MAX_ROWS = 20000
# Keep every wealth factor at or above 1 - _MAX_BET_FRACTION.
_MAX_BET_FRACTION = 0.9
# Fixed post-change upward shift targets for the discrete-mixture E-detector.
_EDETECTOR_SHIFTS = (0.05, 0.10, 0.20, 0.35, 0.50)
_STRENGTH_HIST_EDGES = (0.5, 0.7, 0.8, 0.9)


def _validate_alpha(alpha: float) -> float:
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0.0 < alpha < 0.5:
        raise ValueError("alpha must be above 0 and below 0.5")
    return float(alpha)


def _validate_value(value) -> float:
    if type(value) is bool:
        return float(value)
    if type(value) not in (int, float) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("observations must be numbers from 0 to 1")
    return float(value)


class BettingConfidenceSequence:
    """Incremental betting confidence sequence for a mean in [0, 1].

    State is the count, sum, sum of squares and two log-wealths per grid point.
    ``update`` is O(grid points); ``interval`` only reads that state, so a
    caller may inspect it after every observation.
    """

    def __init__(self, alpha: float = DEFAULT_ALPHA, *, grid_points: int = GRID_POINTS):
        self.alpha = _validate_alpha(alpha)
        if type(grid_points) is not int or not 11 <= grid_points <= 2001 or grid_points % 2 == 0:
            raise ValueError("grid_points must be an odd integer from 11 to 2001")
        self.grid_points = grid_points
        self._grid = [index / (grid_points - 1) for index in range(grid_points)]
        self._log_wealth_lower = [0.0] * grid_points
        self._log_wealth_upper = [0.0] * grid_points
        self._rejected_lower = [False] * grid_points
        self._rejected_upper = [False] * grid_points
        self.n = 0
        self._sum = 0.0
        self._sum_squares = 0.0

    @property
    def mean(self) -> float | None:
        return self._sum / self.n if self.n else None

    def _betting_fraction(self, mu: float) -> float:
        """Predictable approximate-Kelly fraction from past observations only."""
        if self.n == 0:
            previous_mean, previous_variance = 0.5, 0.25
        else:
            previous_mean = self._sum / self.n
            previous_variance = max(
                0.0, self._sum_squares / self.n - previous_mean * previous_mean)
        difference = previous_mean - mu
        denominator = previous_variance + difference * difference
        fraction = difference / denominator if denominator > 0 else 0.0
        # 1 + fraction*(x-mu) must stay positive for every x in [0, 1].
        lower = -_MAX_BET_FRACTION / (1.0 - mu) if mu < 1.0 else -math.inf
        upper = _MAX_BET_FRACTION / mu if mu > 0.0 else math.inf
        return max(lower, min(upper, fraction))

    def update(self, value) -> None:
        observation = _validate_value(value)
        threshold = -math.log(self.alpha / 2.0)
        for index, mu in enumerate(self._grid):
            if mu == 0.0:
                if observation > 0.0:
                    self._rejected_lower[index] = True
                    self._rejected_upper[index] = True
                    self._log_wealth_lower[index] = math.inf
                    self._log_wealth_upper[index] = math.inf
                continue
            if mu == 1.0:
                if observation < 1.0:
                    self._rejected_lower[index] = True
                    self._rejected_upper[index] = True
                    self._log_wealth_lower[index] = math.inf
                    self._log_wealth_upper[index] = math.inf
                continue
            fraction = self._betting_fraction(mu)
            # One-sided bets: the lower side only bets the mean is above mu,
            # the upper side only that it is below mu. The bound in
            # _betting_fraction keeps each factor >= 0.1 in exact arithmetic;
            # max() only guards floating-point rounding at the boundary.
            if not self._rejected_lower[index] and fraction > 0.0:
                factor = 1.0 + fraction * (observation - mu)
                self._log_wealth_lower[index] += math.log(max(factor, 1e-12))
                if self._log_wealth_lower[index] >= threshold:
                    self._rejected_lower[index] = True
            if not self._rejected_upper[index] and fraction < 0.0:
                factor = 1.0 + fraction * (observation - mu)
                self._log_wealth_upper[index] += math.log(max(factor, 1e-12))
                if self._log_wealth_upper[index] >= threshold:
                    self._rejected_upper[index] = True
        self.n += 1
        self._sum += observation
        self._sum_squares += observation * observation

    def interval(self) -> tuple[float, float]:
        """Current simultaneous interval, widened by one grid step."""
        if self.n == 0:
            return (0.0, 1.0)
        lower_accepted = [mu for mu, rejected in zip(self._grid, self._rejected_lower)
                          if not rejected]
        upper_accepted = [mu for mu, rejected in zip(self._grid, self._rejected_upper)
                          if not rejected]
        if not lower_accepted or not upper_accepted:
            # The grid can in principle reject every point on a side even
            # though the continuum sequence is non-empty. Report the whole
            # range rather than an empty interval.
            return (0.0, 1.0)
        step = 1.0 / (self.grid_points - 1)
        lower = max(0.0, min(lower_accepted) - step)
        upper = min(1.0, max(upper_accepted) + step)
        if lower > upper:
            return (0.0, 1.0)
        return (lower, upper)

    def summary(self, *, target: float | None = None) -> dict:
        if target is not None and (type(target) not in (int, float)
                                   or not math.isfinite(target) or not 0.0 <= target <= 1.0):
            raise ValueError("target must be a number from 0 to 1")
        lower, upper = self.interval()
        result = {
            "schema": SCHEMA,
            "n": self.n,
            "mean": round(self.mean, 8) if self.mean is not None else None,
            "alpha": self.alpha,
            "lower": round(lower, 8),
            "upper": round(upper, 8),
            "width": round(upper - lower, 8),
            "grid_points": self.grid_points,
        }
        if target is not None:
            result["target"] = float(target)
            # Lower bound above the target is an anytime-valid rejection of
            # "mean <= target" at this sequence's alpha. It is a report, not
            # an automatic recalibration or routing change.
            result["alert"] = lower > float(target)
        return result


def summarize_sequence(values, *, alpha: float = DEFAULT_ALPHA,
                       target: float | None = None) -> dict:
    """Replay a bounded sequence in order and summarise its confidence sequence."""
    if not isinstance(values, (list, tuple)):
        raise ValueError("sequence must be a list")
    if len(values) > _MAX_ROWS:
        raise ValueError("too many observations")
    sequence = BettingConfidenceSequence(alpha)
    for value in values:
        sequence.update(value)
    return sequence.summary(target=target)


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a == math.inf or b == math.inf:
        return math.inf
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _validate_target(target: float) -> float:
    if type(target) not in (int, float) or not math.isfinite(target) or not 0.0 <= target <= 1.0:
        raise ValueError("target must be a number from 0 to 1")
    return float(target)


def _validate_gamma(gamma: float) -> float:
    if type(gamma) not in (int, float) or not math.isfinite(gamma) or not 0.0 < gamma < 0.5:
        raise ValueError("gamma must be above 0 and below 0.5")
    return float(gamma)


class BettingEDetector:
    """Discrete-mixture betting E-detector for upward changepoints above ``target``.

    Maintains a uniform mixture of ``M`` fixed positive betting fractions
    ``lambda_m`` in ``(0, _MAX_BET_FRACTION / target]``. For each component,
    the Shiryaev-Roberts recursion ``R_t = e_t * (R_{t-1} + 1)`` and CUSUM
    recursion ``C_t = e_t * max(C_{t-1}, 1)`` are tracked in log space so long
    runs cannot overflow. Under any pre-change process with conditional mean at
    most ``target``, ``E[R_tau] <= E[tau]`` for every stopping time ``tau``, so
    stopping when ``R_t >= 1 / gamma`` gives ``ARL_0 >= 1 / gamma``
    (Shin, Ramdas & Rinaldo, arXiv:2203.03532).
    """

    def __init__(self, target: float, *, gamma: float = DEFAULT_E_GAMMA):
        self.target = _validate_target(target)
        self.gamma = _validate_gamma(gamma)
        self.arl_threshold = 1.0 / self.gamma
        self._log_threshold = -math.log(self.gamma)
        if 0.0 < self.target < 1.0:
            cap = _MAX_BET_FRACTION / self.target
            base_var = self.target * (1.0 - self.target)
            lambdas = []
            for shift in _EDETECTOR_SHIFTS:
                # Approximate-Kelly positive bet for a post-change shift of `shift`.
                lam = min(cap, shift / (base_var + shift * shift))
                if lam > 0.0 and lam not in lambdas:
                    lambdas.append(lam)
            self._lambdas = tuple(lambdas)
        else:
            self._lambdas = ()
        m = len(self._lambdas)
        self._log_sr = [-math.inf] * m
        self._log_cusum = [-math.inf] * m
        self.n = 0
        self._peak_log_sr = -math.inf
        self._peak_log_cusum = -math.inf
        self.first_alarm_index: int | None = None
        self._instant_alarm = False

    def _mixture_log(self, logs: list[float]) -> float:
        if not logs:
            return math.inf if self._instant_alarm else -math.inf
        acc = -math.inf
        for val in logs:
            acc = _logaddexp(acc, val)
        return acc - math.log(len(logs)) if math.isfinite(acc) else acc

    def update(self, value) -> None:
        observation = _validate_value(value)
        self.n += 1
        if self.target == 0.0:
            if observation > 0.0:
                self._instant_alarm = True
                self._peak_log_sr = math.inf
                self._peak_log_cusum = math.inf
                if self.first_alarm_index is None:
                    self.first_alarm_index = self.n - 1
            return
        if self.target == 1.0:
            return
        for idx, lam in enumerate(self._lambdas):
            log_e = math.log(max(1.0 + lam * (observation - self.target), 1e-12))
            self._log_sr[idx] = log_e + _logaddexp(self._log_sr[idx], 0.0)
            self._log_cusum[idx] = log_e + max(self._log_cusum[idx], 0.0)
        cur_sr = self._mixture_log(self._log_sr)
        cur_cusum = self._mixture_log(self._log_cusum)
        if cur_sr > self._peak_log_sr:
            self._peak_log_sr = cur_sr
        if cur_cusum > self._peak_log_cusum:
            self._peak_log_cusum = cur_cusum
        if cur_sr >= self._log_threshold and self.first_alarm_index is None:
            self.first_alarm_index = self.n - 1

    @staticmethod
    def _safe_exp(log_val: float) -> float:
        if log_val == -math.inf:
            return 0.0
        if log_val >= 300.0:
            return round(math.exp(300.0), 4)
        return round(math.exp(log_val), 6)

    def summary(self) -> dict:
        cur_sr = self._mixture_log(self._log_sr)
        cur_cusum = self._mixture_log(self._log_cusum)
        sr_alarm = self._instant_alarm or self._peak_log_sr >= self._log_threshold
        cusum_alarm = self._instant_alarm or self._peak_log_cusum >= self._log_threshold
        return {
            "schema": EDETECTOR_SCHEMA,
            "n": self.n,
            "target": self.target,
            "gamma": self.gamma,
            "arl_threshold": round(self.arl_threshold, 6),
            "sr_statistic": self._safe_exp(cur_sr),
            "cusum_statistic": self._safe_exp(cur_cusum),
            "peak_sr": self._safe_exp(self._peak_log_sr),
            "peak_cusum": self._safe_exp(self._peak_log_cusum),
            "change_detected": sr_alarm,
            "cusum_detected": cusum_alarm,
            "first_alarm_index": self.first_alarm_index,
        }


def detect_changepoint(values, *, target: float, gamma: float = DEFAULT_E_GAMMA) -> dict:
    """Replay bounded observations in order through a betting E-detector."""
    if not isinstance(values, (list, tuple)):
        raise ValueError("sequence must be a list")
    if len(values) > _MAX_ROWS:
        raise ValueError("too many observations")
    detector = BettingEDetector(target, gamma=gamma)
    for value in values:
        detector.update(value)
    return detector.summary()


def triage_alert(*, cs_alert: bool = False, changepoint_alert: bool = False,
                 calibrated: bool | None = None,
                 fallback_rate: float | None = None,
                 budget_override_rate: float | None = None,
                 model_alias_unpinned: bool = False,
                 independent_runs: int | None = None,
                 min_independent_runs: int = 3,
                 audit_flags: int | None = None) -> dict:
    """Classify a monitoring alert before escalating it to an unexplained failure.

    Follows the AstroQ revisit/needs_confirmation pattern and BioQ's
    independent-run guard: checks ordinary operational causes first and reports
    which checks ran. Report-only.
    """
    if type(min_independent_runs) is not int or min_independent_runs < 1:
        raise ValueError("min_independent_runs must be a positive integer")
    checks = []
    if calibrated is not None:
        checks.append({"check": "uncalibrated_raw", "matched": not bool(calibrated)})
    if fallback_rate is not None:
        if type(fallback_rate) not in (int, float) or not math.isfinite(fallback_rate) or not 0.0 <= fallback_rate <= 1.0:
            raise ValueError("fallback_rate must be from 0 to 1")
        checks.append({"check": "fallback_recovered", "matched": float(fallback_rate) > 0.1})
    if budget_override_rate is not None:
        if (type(budget_override_rate) not in (int, float) or not math.isfinite(budget_override_rate)
                or not 0.0 <= budget_override_rate <= 1.0):
            raise ValueError("budget_override_rate must be from 0 to 1")
        checks.append({"check": "budget_override", "matched": float(budget_override_rate) > 0.0})
    checks.append({"check": "alias_unpinned", "matched": bool(model_alias_unpinned)})
    if independent_runs is not None:
        if type(independent_runs) is not int or independent_runs < 0:
            raise ValueError("independent_runs must be a non-negative integer")
        checks.append({"check": "low_independent_runs", "matched": independent_runs < min_independent_runs})
    if audit_flags is not None:
        if type(audit_flags) is not int or audit_flags < 0:
            raise ValueError("audit_flags must be a non-negative integer")
        # An explanation candidate only: flagged rows can explain an alert
        # without changing how the alert itself is computed.
        checks.append({"check": "audit_flags", "matched": audit_flags > 0})
    triggered = bool(cs_alert or changepoint_alert)
    matched = [entry["check"] for entry in checks if entry["matched"]]
    if not triggered:
        status = "none"
    elif matched:
        status = "needs_confirmation"
    else:
        status = "unexplained"
    return {
        "alert_triggered": triggered,
        "alert_status": status,
        "needs_confirmation": status == "needs_confirmation",
        "unexplained_alert": status == "unexplained",
        "explanations_tried": checks,
        "matched_explanations": matched,
    }


def _strength_bin_label(value: float) -> str:
    for edge in _STRENGTH_HIST_EDGES:
        if value < edge:
            return f"<{edge}"
    return f">={_STRENGTH_HIST_EDGES[-1]}"


def _dist_divergence(first: list[str], second: list[str]) -> dict:
    if not first or not second:
        return {"compared": False, "first_n": len(first), "second_n": len(second),
                "tvd": None, "jsd": None}
    keys = sorted(set(first) | set(second))
    n1, n2 = len(first), len(second)
    c1: dict[str, int] = {}
    c2: dict[str, int] = {}
    for k in first:
        c1[k] = c1.get(k, 0) + 1
    for k in second:
        c2[k] = c2.get(k, 0) + 1
    tvd = 0.0
    jsd = 0.0
    p1_out = {}
    p2_out = {}
    for k in keys:
        p = c1.get(k, 0) / n1
        q = c2.get(k, 0) / n2
        p1_out[k] = round(p, 6)
        p2_out[k] = round(q, 6)
        tvd += 0.5 * abs(p - q)
        m = 0.5 * (p + q)
        if p > 0.0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            jsd += 0.5 * q * math.log2(q / m)
    return {
        "compared": True,
        "first_n": n1,
        "second_n": n2,
        "tvd": round(tvd, 6),
        "jsd": round(max(0.0, min(1.0, jsd)), 6),
        "first_half": p1_out,
        "second_half": p2_out,
    }


def feature_drift_summary(events: list[dict], *, tvd_warning: float = DRIFT_TVD_WARNING) -> dict:
    """Label-free early drift check splitting telemetry chronologically into halves.

    Compares script, route, and binned strength distributions between the first
    and second halves of local telemetry (arXiv:2105.01714). Report-only.
    """
    if not isinstance(events, (list, tuple)):
        raise ValueError("events must be a list")
    if type(tvd_warning) not in (int, float) or not math.isfinite(tvd_warning) or not 0.0 <= tvd_warning <= 1.0:
        raise ValueError("tvd_warning must be a number from 0 to 1")
    total = len(events)
    if total < MIN_DRIFT_ROWS:
        return {
            "schema": DRIFT_SCHEMA,
            "compared": False,
            "reason": "too_few_rows",
            "rows": total,
            "min_rows": MIN_DRIFT_ROWS,
            "drift_warning": False,
        }
    mid = total // 2
    first = events[:mid]
    second = events[mid:]

    def _cat(rows, key):
        return [r[key] if isinstance(r.get(key), str) and r[key] else "unknown" for r in rows]

    def _strengths(rows):
        out = []
        for r in rows:
            val = r.get("strength")
            if type(val) in (int, float) and math.isfinite(val) and 0.0 <= val <= 1.0:
                out.append(_strength_bin_label(float(val)))
        return out

    features = {
        "script": _dist_divergence(_cat(first, "script"), _cat(second, "script")),
        "route": _dist_divergence(_cat(first, "route"), _cat(second, "route")),
        "strength_bin": _dist_divergence(_strengths(first), _strengths(second)),
    }
    tvds = [entry["tvd"] for entry in features.values() if entry["compared"] and entry["tvd"] is not None]
    max_tvd = max(tvds) if tvds else 0.0
    return {
        "schema": DRIFT_SCHEMA,
        "compared": True,
        "rows": total,
        "split": {"first_half": len(first), "second_half": len(second)},
        "tvd_warning_threshold": float(tvd_warning),
        "max_tvd": round(max_tvd, 6),
        "drift_warning": max_tvd >= float(tvd_warning),
        "features": features,
        "note": ("Label-free comparison of the first and second halves of local telemetry. "
                 "Report-only: a warning prompts inspection, not automatic recalibration."),
    }


def summarize_rates(rows, *, alpha: float = DEFAULT_ALPHA,
                    error_target: float | None = None,
                    escalation_target: float | None = None,
                    e_gamma: float | None = None,
                    context: dict | None = None) -> dict:
    """Monitor labelled error and escalation indicators from local rows.

    Each row is ``[error, escalated]`` or ``{"error": ..., "escalated": ...}``
    with boolean/0/1 values. Alpha is split equally between the two sequences,
    so both intervals together hold simultaneously with probability at least
    ``1 - alpha`` under the usual conditional-mean assumptions. When targets
    are supplied, a betting E-detector checks for upward changepoints alongside
    the confidence sequence and triages alerts before marking them unexplained.

    Optional v0.17.0 fields on dict rows: ``failure_kind`` (none | infra |
    policy | not_an_outcome) adds ``failure_breakdown`` and an
    ``error_as_zero`` error-rate sequence that counts infra and policy rows as
    errors over the same denominator; ``flags`` (a list from ``AUDIT_FLAGS``)
    adds ``audit: {flagged_rows, flagged_rate, by_flag, clean_error_rate}``
    with flagged rows forced to error=1 and the denominator kept. Rows without
    either field give the unchanged v0.16.0 report.
    """
    alpha = _validate_alpha(alpha)
    if e_gamma is not None:
        e_gamma = _validate_gamma(e_gamma)
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a JSON list")
    if len(rows) > _MAX_ROWS:
        raise ValueError("too many rows")
    errors = []
    escalations = []
    failure_kinds = []
    flags_by_row = []
    for row in rows:
        if isinstance(row, dict):
            extra = set(row) - {"error", "escalated", "failure_kind", "flags"}
            if extra or "error" not in row or "escalated" not in row:
                raise ValueError("rows must be [error, escalated] pairs")
            failure_kind = row.get("failure_kind")
            if failure_kind is not None and failure_kind not in FAILURE_KINDS:
                raise ValueError("failure_kind must be none, infra, policy or not_an_outcome")
            row_flags = row.get("flags")
            if row_flags is None:
                row_flags = []
            if (not isinstance(row_flags, (list, tuple))
                    or any(not isinstance(flag, str) or flag not in AUDIT_FLAGS for flag in row_flags)):
                raise ValueError("flags must be a list of known audit flags")
            pair = (row["error"], row["escalated"])
            failure_kinds.append(failure_kind or "none")
            flags_by_row.append(tuple(dict.fromkeys(row_flags)))
        else:
            pair = row
            failure_kinds.append("none")
            flags_by_row.append(())
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("rows must be [error, escalated] pairs")
        for value in pair:
            if type(value) is not bool and (type(value) is not int or value not in (0, 1)):
                raise ValueError("error and escalated must be true/false or 1/0")
        errors.append(int(pair[0]))
        escalations.append(int(pair[1]))
    per_sequence_alpha = alpha / 2.0
    error_summary = summarize_sequence(errors, alpha=per_sequence_alpha, target=error_target)
    escalation_summary = summarize_sequence(
        escalations, alpha=per_sequence_alpha, target=escalation_target)
    result = {
        "schema": "avdr.rate-monitor/1",
        "rows": len(rows),
        "alpha": alpha,
        "per_sequence_alpha": per_sequence_alpha,
        "error_rate": error_summary,
        "escalation_rate": escalation_summary,
        "note": ("Report only. An alert means the anytime-valid lower bound is above the "
                 "target; it does not change routing or recalibrate anything."),
    }
    active_targets = int(error_target is not None) + int(escalation_target is not None)
    has_failure = any(kind != "none" for kind in failure_kinds)
    flagged_rows = sum(1 for row_flags in flags_by_row if row_flags)
    audit_info = None
    if has_failure:
        breakdown = {kind: 0 for kind in FAILURE_KINDS}
        for kind in failure_kinds:
            breakdown[kind] += 1
        result["failure_breakdown"] = breakdown
        # Error-as-zero: infra and policy failures count as errors over the same
        # denominator (Hydra section 7.1); rows are not dropped.
        forced = 0
        errors_eaz = []
        for error, kind in zip(errors, failure_kinds):
            extra_error = error == 0 and kind in ("infra", "policy")
            forced += int(extra_error)
            errors_eaz.append(int(error == 1 or extra_error))
        eaz = summarize_sequence(errors_eaz, alpha=per_sequence_alpha, target=error_target)
        eaz["forced_rows"] = forced
        result["error_as_zero"] = eaz
    if flagged_rows:
        by_flag = {flag: 0 for flag in AUDIT_FLAGS}
        for row_flags in flags_by_row:
            for flag in row_flags:
                by_flag[flag] += 1
        errors_clean = [int(error == 1 or bool(row_flags))
                        for error, row_flags in zip(errors, flags_by_row)]
        clean_summary = summarize_sequence(errors_clean, alpha=per_sequence_alpha, target=error_target)
        audit_info = {
            "flagged_rows": flagged_rows,
            "flagged_rate": round(flagged_rows / len(rows), 6),
            "by_flag": by_flag,
            "clean_error_rate": clean_summary,
        }
        result["audit"] = audit_info
    if active_targets:
        gamma_total = DEFAULT_E_GAMMA if e_gamma is None else e_gamma
        per_detector_gamma = gamma_total / active_targets
        changepoint = {"gamma": gamma_total, "per_detector_gamma": per_detector_gamma}
        cp_alarm = False
        if error_target is not None:
            cp_err = detect_changepoint(errors, target=error_target, gamma=per_detector_gamma)
            changepoint["error_rate"] = cp_err
            cp_alarm = cp_alarm or cp_err["change_detected"]
        if escalation_target is not None:
            cp_esc = detect_changepoint(escalations, target=escalation_target, gamma=per_detector_gamma)
            changepoint["escalation_rate"] = cp_esc
            cp_alarm = cp_alarm or cp_esc["change_detected"]
        result["changepoint"] = changepoint
        cs_alarm = bool(error_summary.get("alert") or escalation_summary.get("alert"))
        ctx = dict(context or {})
        result["triage"] = triage_alert(
            cs_alert=cs_alarm,
            changepoint_alert=cp_alarm,
            calibrated=ctx.get("calibrated"),
            fallback_rate=ctx.get("fallback_rate"),
            budget_override_rate=ctx.get("budget_override_rate"),
            model_alias_unpinned=bool(ctx.get("model_alias_unpinned", False)),
            independent_runs=ctx.get("independent_runs"),
            audit_flags=flagged_rows if flagged_rows else None,
        )
    return result

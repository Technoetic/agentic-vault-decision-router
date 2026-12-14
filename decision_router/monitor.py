"""Anytime-valid monitoring of bounded rates with a betting confidence sequence.

For each candidate mean ``mu`` on a fixed grid, the monitor maintains the
log-wealth of a test martingale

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
in the spirit of the confseq package (MIT). No code is copied and no
dependency is added. The plug-in betting fraction and the fixed grid are this
repository's choices; the reported interval is widened by one grid step.
"""

import math


SCHEMA = "avdr.confidence-sequence/1"
DEFAULT_ALPHA = 0.05
GRID_POINTS = 201
_MAX_ROWS = 20000
# Keep every wealth factor at or above 1 - _MAX_BET_FRACTION.
_MAX_BET_FRACTION = 0.9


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


def summarize_rates(rows, *, alpha: float = DEFAULT_ALPHA,
                    error_target: float | None = None,
                    escalation_target: float | None = None) -> dict:
    """Monitor labelled error and escalation indicators from local rows.

    Each row is ``[error, escalated]`` or ``{"error": ..., "escalated": ...}``
    with boolean/0/1 values. Alpha is split equally between the two sequences,
    so both intervals together hold simultaneously with probability at least
    ``1 - alpha`` under the usual conditional-mean assumptions.
    """
    alpha = _validate_alpha(alpha)
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a JSON list")
    if len(rows) > _MAX_ROWS:
        raise ValueError("too many rows")
    errors = []
    escalations = []
    for row in rows:
        if isinstance(row, dict) and set(row) == {"error", "escalated"}:
            row = (row["error"], row["escalated"])
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("rows must be [error, escalated] pairs")
        for value in row:
            if type(value) is not bool and (type(value) is not int or value not in (0, 1)):
                raise ValueError("error and escalated must be true/false or 1/0")
        errors.append(int(row[0]))
        escalations.append(int(row[1]))
    per_sequence_alpha = alpha / 2.0
    return {
        "schema": "avdr.rate-monitor/1",
        "rows": len(rows),
        "alpha": alpha,
        "per_sequence_alpha": per_sequence_alpha,
        "error_rate": summarize_sequence(errors, alpha=per_sequence_alpha, target=error_target),
        "escalation_rate": summarize_sequence(
            escalations, alpha=per_sequence_alpha, target=escalation_target),
        "note": ("Report only. An alert means the anytime-valid lower bound is above the "
                 "target; it does not change routing or recalibrate anything."),
    }

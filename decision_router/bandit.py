"""Online model selection as a multi-armed bandit (MetaLLM, arXiv:2407.10834).

The router's first decision model is an arm. Feedback the router already
records (cascade agreement as a proxy for correctness) is the reward signal:
an escalated review that agrees with the first answer, or a first answer
strong enough not to escalate, rewards the chosen arm; a conflict does not.
A cost term keeps the bandit from always pulling the strongest arm.

Only the standard library is used. State lives in a private SQLite ledger
next to the decision cache, so arm statistics survive restarts. The bandit is
opt-in (`"bandit": {"enabled": true}`); with it off, routing is exactly the
deterministic v0.4.0 policy.
"""

from contextlib import closing
import math
import random
import sqlite3
import time

from .host import state_db_path
from .providers import GEMINI, JEV

ARMS = (JEV, GEMINI)
DEFAULT_PRIOR_ALPHA = 1.0
DEFAULT_PRIOR_BETA = 1.0
DEFAULT_COST_WEIGHT = 0.1


def _valid_prob(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and 0.0 <= float(value) <= 1.0


def load_config(settings: dict):
    """Validate optional bandit settings; returns None when disabled (the default)."""
    raw = settings.get("bandit")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("invalid bandit")
    if set(raw) - {"enabled", "cost_weight", "prior_alpha", "prior_beta"}:
        raise ValueError("invalid bandit keys")
    if type(raw.get("enabled", False)) is not bool:
        raise ValueError("invalid bandit enabled")
    if not raw.get("enabled", False):
        return None
    cost_weight = raw.get("cost_weight", DEFAULT_COST_WEIGHT)
    if not _valid_prob(cost_weight):
        raise ValueError("invalid bandit cost_weight")
    prior_alpha = raw.get("prior_alpha", DEFAULT_PRIOR_ALPHA)
    prior_beta = raw.get("prior_beta", DEFAULT_PRIOR_BETA)
    if (type(prior_alpha) not in (int, float) or type(prior_beta) not in (int, float)
            or not math.isfinite(prior_alpha) or not math.isfinite(prior_beta)
            or float(prior_alpha) <= 0.0 or float(prior_beta) <= 0.0):
        raise ValueError("invalid bandit prior")
    return BanditConfig(cost_weight=float(cost_weight), prior_alpha=float(prior_alpha),
                        prior_beta=float(prior_beta))


class BanditConfig:
    """Validated bandit settings; the arms are the two decision models."""

    def __init__(self, *, cost_weight: float = DEFAULT_COST_WEIGHT,
                 prior_alpha: float = DEFAULT_PRIOR_ALPHA, prior_beta: float = DEFAULT_PRIOR_BETA):
        self.cost_weight = cost_weight
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.arms = ARMS


def bandit_reward(*, agreed: bool, escalated: bool, first_model: str, cost_weight: float) -> float:
    """Reward in [0, 1]: agreement proxy minus a cost term for the strong arm.

    No escalation means the first answer stood on its own (reward 1). After an
    escalation, agreement rewards the first arm and conflict does not. Pulling
    the strong model first always pays the cost term, so the bandit only prefers
    it when its agreement advantage outweighs the price.
    """
    base = 1.0 if (agreed or not escalated) else 0.0
    cost = cost_weight if first_model == GEMINI else 0.0
    return max(0.0, min(1.0, base - cost))


class Bandit:
    """Thompson sampling over Beta priors, persisted in a local SQLite ledger."""

    def __init__(self, config: BanditConfig | None = None):
        self.config = config or BanditConfig()
        self._state: dict[str, list[float]] | None = None

    def _open(self):
        db = sqlite3.connect(state_db_path("bandit.sqlite3"), timeout=0.15)
        try:
            db.execute(
                "CREATE TABLE IF NOT EXISTS bandit ("
                "arm TEXT PRIMARY KEY, alpha REAL NOT NULL, beta REAL NOT NULL,"
                " pulls INTEGER NOT NULL, updated REAL NOT NULL)"
            )
        except sqlite3.Error:
            db.close()
            raise
        return db

    def _load(self) -> dict[str, list[float]]:
        if self._state is not None:
            return self._state
        state = {arm: [self.config.prior_alpha, self.config.prior_beta, 0]
                 for arm in self.config.arms}
        try:
            with closing(self._open()) as db:
                for arm, alpha, beta, pulls in db.execute(
                        "SELECT arm, alpha, beta, pulls FROM bandit"):
                    if arm in state and alpha > 0.0 and beta > 0.0 and pulls >= 0:
                        state[arm] = [float(alpha), float(beta), int(pulls)]
        except (sqlite3.Error, OSError, ValueError, TypeError):
            pass
        self._state = state
        return state

    def select(self, rng: random.Random | None = None) -> str:
        """Thompson-sample one arm; ties break toward the cheaper (first) arm."""
        state = self._load()
        source = rng or random
        best_arm = self.config.arms[0]
        best_sample = -1.0
        for arm in self.config.arms:
            alpha, beta, _ = state[arm]
            sample = source.betavariate(alpha, beta)
            if sample > best_sample:
                best_sample = sample
                best_arm = arm
        return best_arm

    def record(self, arm: str, reward: float) -> bool:
        """Update the arm's Beta posterior with a reward in [0, 1]."""
        if arm not in self.config.arms or not _valid_prob(reward):
            return False
        state = self._load()
        entry = state[arm]
        entry[0] += float(reward)
        entry[1] += 1.0 - float(reward)
        entry[2] += 1
        try:
            with closing(self._open()) as db, db:
                db.execute(
                    "INSERT OR REPLACE INTO bandit(arm, alpha, beta, pulls, updated)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (arm, entry[0], entry[1], entry[2], time.time()),
                )
        except (sqlite3.Error, OSError, ValueError, TypeError):
            return False
        return True

    def stats(self) -> dict:
        """Per-arm posterior mean, pulls, and prior — safe to log (no prompt data)."""
        state = self._load()
        return {
            arm: {
                "mean": round(alpha / (alpha + beta), 4),
                "pulls": pulls,
            }
            for arm, (alpha, beta, pulls) in state.items()
        }

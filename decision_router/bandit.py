"""Online model selection as a multi-armed bandit (MetaLLM, arXiv:2407.10834).

An opt-in first decision can issue a single-use receipt. Only independently
checked feedback trains the router. The local SQLite ledger stores aggregate
rewards and pending receipt digests without prompts, answers or host IDs.
"""

from contextlib import closing
import hashlib
import math
import random
import re
import secrets
import sqlite3
import time

from .host import state_db_path
from .providers import GEMINI, JEV

ARMS = (JEV, GEMINI)
DEFAULT_PRIOR_ALPHA = 1.0
DEFAULT_PRIOR_BETA = 1.0
DEFAULT_COST_WEIGHT = 0.1
MAX_PENDING = 4096
RECEIPT_TTL = 30 * 24 * 60 * 60
_LEDGER_ERRORS = (sqlite3.Error, OSError, ValueError, TypeError, OverflowError)


def _valid_prob(value) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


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
    # Extremely large, finite shape parameters overflow the beta sampler's
    # intermediate products and can leave its rejection loop running forever.
    if any(type(p) not in (int, float) or not 0 < p <= 1e100 for p in (prior_alpha, prior_beta)):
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
    """Legacy v0.5 agreement metric for callers replaying earlier experiments."""
    base = 1.0 if (agreed or not escalated) else 0.0
    cost = cost_weight if first_model == GEMINI else 0.0
    return max(0.0, min(1.0, base - cost))


class Bandit:
    """Thompson sampling over Beta priors, persisted in a local SQLite ledger."""

    def __init__(self, config: BanditConfig | None = None):
        self.config = config or BanditConfig()

    def _open(self, *, timeout=0.15):
        db = sqlite3.connect(state_db_path("bandit.sqlite3"), timeout=timeout)
        try:
            # Preserve the v0.5 'bandit' table for rollback. Its agreement-based
            # rewards cannot be converted into independent correctness labels.
            db.execute(
                "CREATE TABLE IF NOT EXISTS arm_feedback ("
                "arm TEXT PRIMARY KEY, reward REAL NOT NULL, pulls INTEGER NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS pending_feedback ("
                "digest BLOB PRIMARY KEY, arm TEXT NOT NULL, cost_weight REAL NOT NULL,"
                "issued INTEGER NOT NULL)"
            )
        except sqlite3.Error:
            db.close()
            raise
        return db

    def _load(self) -> dict[str, list[float]]:
        state = {arm: [self.config.prior_alpha, self.config.prior_beta, 0]
                 for arm in self.config.arms}
        try:
            with closing(self._open()) as db:
                for arm, reward, pulls in db.execute("SELECT arm, reward, pulls FROM arm_feedback"):
                    if arm in state and type(pulls) is int and 0 <= reward <= pulls:
                        state[arm] = [self.config.prior_alpha + reward,
                                      self.config.prior_beta + (pulls - reward), pulls]
        except _LEDGER_ERRORS:
            pass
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

    @staticmethod
    def _increment(db, arm, reward):
        # Increment inside SQLite so stale snapshots cannot overwrite other turns.
        db.execute(
            "INSERT INTO arm_feedback(arm, reward, pulls) VALUES (?, ?, 1) "
            "ON CONFLICT(arm) DO UPDATE SET reward=reward+excluded.reward, pulls=pulls+1",
            (arm, reward),
        )

    def record(self, arm: str, reward: float) -> bool:
        """Compatibility API for direct, caller-supplied numeric rewards."""
        if arm not in self.config.arms or not _valid_prob(reward):
            return False
        try:
            with closing(self._open(timeout=3)) as db, db:
                self._increment(db, arm, float(reward))
        except _LEDGER_ERRORS:
            return False
        return True

    def issue_receipt(self, arm: str) -> str | None:
        """Issue after a fresh first-arm success. This does not count a pull."""
        if arm not in self.config.arms or not _valid_prob(self.config.cost_weight):
            return None
        try:
            receipt = secrets.token_hex(16)
            digest = hashlib.sha256(receipt.encode("ascii")).digest()
            with closing(self._open()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                now = int(time.time())
                db.execute("DELETE FROM pending_feedback WHERE issued <= ?", (now - RECEIPT_TTL,))
                db.execute(
                    "INSERT INTO pending_feedback(digest, arm, cost_weight, issued) VALUES (?, ?, ?, ?)",
                    (digest, arm, self.config.cost_weight, now),
                )
                db.execute(
                    "DELETE FROM pending_feedback WHERE rowid IN "
                    "(SELECT rowid FROM pending_feedback ORDER BY rowid DESC LIMIT -1 OFFSET ?)",
                    (MAX_PENDING,),
                )
        except _LEDGER_ERRORS:
            return None
        return receipt

    def submit_feedback(self, receipt: str, *, correct: bool) -> bool:
        """Consume an unexpired receipt and apply its independent label atomically."""
        if (type(correct) is not bool or not isinstance(receipt, str)
                or not re.fullmatch(r"[0-9a-f]{32}", receipt)):
            return False
        digest = hashlib.sha256(receipt.encode("ascii")).digest()
        try:
            with closing(self._open(timeout=3)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT arm, cost_weight FROM pending_feedback WHERE digest=? AND issued>?",
                    (digest, int(time.time()) - RECEIPT_TTL),
                ).fetchone()
                if row is None:
                    return False
                arm, weight = row
                if arm not in self.config.arms or not _valid_prob(weight):
                    return False
                db.execute("DELETE FROM pending_feedback WHERE digest=?", (digest,))
                reward = 1.0 - (weight if arm == GEMINI else 0.0) if correct else 0.0
                self._increment(db, arm, reward)
        except _LEDGER_ERRORS:
            return False
        return True

    def stats(self) -> dict:
        """Per-arm posterior means and counts of applied rewards."""
        state = self._load()
        return {
            arm: {
                "mean": round(alpha / (alpha + beta), 4),
                "pulls": pulls,
            }
            for arm, (alpha, beta, pulls) in state.items()
        }

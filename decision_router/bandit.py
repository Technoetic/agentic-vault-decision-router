"""Online model selection as a multi-armed bandit (MetaLLM, arXiv:2407.10834).

An opt-in first decision can issue a single-use receipt. Only independently
checked feedback trains the router. The local SQLite ledger stores aggregate
rewards and pending receipt digests without prompts, answers or host IDs.

An optional `discount` below 1 applies geometric forgetting to each arm's
sufficient statistics (the pattern ParetoBandit uses for drifting model
quality), so old feedback fades instead of outweighing recent feedback forever.
"""

from contextlib import closing
import hashlib
import math
import random
import re
import secrets
import sqlite3
import time

from .calibration import SettingError
from .host import state_db_path
from .providers import GEMINI, JEV, PPLX

ARMS = (JEV, GEMINI)
ALL_ARMS = (JEV, GEMINI, PPLX)
_BANDIT_KEYS = ("enabled", "cost_weight", "prior_alpha", "prior_beta", "discount", "arms")
_ARMS_RANGE = f"a list of 2 to 3 distinct models from {JEV}, {GEMINI}, {PPLX}"
DEFAULT_PRIOR_ALPHA = 1.0
DEFAULT_PRIOR_BETA = 1.0
DEFAULT_COST_WEIGHT = 0.1
DEFAULT_DISCOUNT = 1.0
MIN_DISCOUNT = 0.5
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
        raise SettingError("bandit", "an object")
    if set(raw) - set(_BANDIT_KEYS):
        raise SettingError("bandit", "an object with only " + ", ".join(_BANDIT_KEYS))
    if type(raw.get("enabled", False)) is not bool:
        raise SettingError("bandit.enabled", "true or false")
    if not raw.get("enabled", False):
        return None
    cost_weight = raw.get("cost_weight", DEFAULT_COST_WEIGHT)
    if not _valid_prob(cost_weight):
        raise SettingError("bandit.cost_weight", "a number from 0 to 1")
    prior_alpha = raw.get("prior_alpha", DEFAULT_PRIOR_ALPHA)
    prior_beta = raw.get("prior_beta", DEFAULT_PRIOR_BETA)
    # Extremely large, finite shape parameters overflow the beta sampler's
    # intermediate products and can leave its rejection loop running forever.
    for name, prior in (("bandit.prior_alpha", prior_alpha), ("bandit.prior_beta", prior_beta)):
        if type(prior) not in (int, float) or not 0 < prior <= 1e100:
            raise SettingError(name, "a number above 0 and at most 1e100")
    discount = raw.get("discount", DEFAULT_DISCOUNT)
    if type(discount) not in (int, float) or not MIN_DISCOUNT <= discount <= 1:
        raise SettingError("bandit.discount", f"a number from {MIN_DISCOUNT} to 1")
    arms_raw = raw.get("arms")
    if arms_raw is None:
        arms = ARMS
    else:
        if (not isinstance(arms_raw, list) or not 2 <= len(arms_raw) <= 3
                or any(not isinstance(arm, str) or arm not in ALL_ARMS for arm in arms_raw)
                or len(set(arms_raw)) != len(arms_raw)):
            raise SettingError("bandit.arms", _ARMS_RANGE)
        arms = tuple(arms_raw)
    return BanditConfig(cost_weight=float(cost_weight), prior_alpha=float(prior_alpha),
                        prior_beta=float(prior_beta), discount=float(discount), arms=arms)


def _arm_cost_penalty(arm: str, arms: tuple[str, ...], weight: float) -> float:
    """Cost penalty for one arm relative to the configured bandit arm set.

    Default 2-arm `(JEV, GEMINI)` preserves exact legacy behavior (`GEMINI` pays
    `weight`, `JEV` pays 0). When `PPLX` is in `arms`, `PPLX` is the cheapest
    arm (0), `GEMINI` pays `weight`, and `JEV` pays `0.5 * weight` alongside
    `GEMINI` (or `weight` in a 2-arm `(PPLX, JEV)` set).
    """
    if PPLX not in arms:
        return weight if arm == GEMINI else 0.0
    if arm == PPLX:
        return 0.0
    if arm == GEMINI:
        return weight
    return 0.5 * weight if GEMINI in arms else weight


class BanditConfig:
    """Validated bandit settings; arms default to (JEV, GEMINI) and optionally include PPLX."""

    def __init__(self, *, cost_weight: float = DEFAULT_COST_WEIGHT,
                 prior_alpha: float = DEFAULT_PRIOR_ALPHA, prior_beta: float = DEFAULT_PRIOR_BETA,
                 discount: float = DEFAULT_DISCOUNT, arms: tuple[str, ...] = ARMS):
        self.cost_weight = cost_weight
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        # 1.0 keeps every applied reward at full weight (the v0.6.0 behaviour).
        self.discount = discount
        self.arms = tuple(arms)


def bandit_reward(*, agreed: bool, escalated: bool, first_model: str, cost_weight: float) -> float:
    """Legacy v0.5 agreement metric for callers replaying earlier experiments."""
    base = 1.0 if (agreed or not escalated) else 0.0
    cost = cost_weight if first_model == GEMINI else 0.0
    return max(0.0, min(1.0, base - cost))


class Bandit:
    """Thompson sampling over Beta priors, persisted in a local SQLite ledger."""

    def __init__(self, config: BanditConfig | None = None):
        self.config = config or BanditConfig()

    @property
    def _forgetting(self) -> bool:
        return self.config.discount < 1.0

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
                "issued INTEGER NOT NULL, penalty REAL)"
            )
            cols = {row[1] for row in db.execute("PRAGMA table_info(pending_feedback)").fetchall()}
            if "penalty" not in cols:
                db.execute("ALTER TABLE pending_feedback ADD COLUMN penalty REAL")
            if self._forgetting:
                # Kept beside arm_feedback, which stays the undiscounted record.
                db.execute(
                    "CREATE TABLE IF NOT EXISTS arm_discounted ("
                    "arm TEXT PRIMARY KEY, reward REAL NOT NULL, weight REAL NOT NULL)"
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
                if self._forgetting:
                    # An arm without a discounted row yet keeps its full-weight
                    # history; the first applied reward seeds the row from it.
                    for arm, reward, weight in db.execute("SELECT arm, reward, weight FROM arm_discounted"):
                        if (arm in state and type(reward) is float and type(weight) is float
                                and math.isfinite(weight) and 0 <= reward <= weight):
                            state[arm] = [self.config.prior_alpha + reward,
                                          self.config.prior_beta + (weight - reward), state[arm][2]]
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

    def _apply(self, db, arm, reward):
        if self._forgetting:
            marks = ",".join("?" for _ in ALL_ARMS)
            db.execute(
                "INSERT OR IGNORE INTO arm_discounted(arm, reward, weight) "
                "SELECT arm, CAST(reward AS REAL), CAST(pulls AS REAL) FROM arm_feedback "
                f"WHERE arm IN ({marks}) AND typeof(pulls)='integer' AND reward>=0 AND reward<=pulls",
                ALL_ARMS,
            )
            # One applied reward is one time step: every arm's evidence fades.
            db.execute("UPDATE arm_discounted SET reward=reward*?, weight=weight*?",
                       (self.config.discount, self.config.discount))
            db.execute(
                "INSERT INTO arm_discounted(arm, reward, weight) VALUES (?, ?, 1.0) "
                "ON CONFLICT(arm) DO UPDATE SET reward=reward+excluded.reward, weight=weight+1.0",
                (arm, float(reward)),
            )
        elif db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='arm_discounted'").fetchone():
            # A reward applied with forgetting off is missing from the discounted
            # rows. Drop them so that turning forgetting on again reseeds from
            # arm_feedback instead of resuming from stale evidence.
            db.execute("DELETE FROM arm_discounted")
        self._increment(db, arm, reward)

    def record(self, arm: str, reward: float) -> bool:
        """Compatibility API for direct, caller-supplied numeric rewards."""
        if arm not in self.config.arms or not _valid_prob(reward):
            return False
        try:
            with closing(self._open(timeout=3)) as db, db:
                self._apply(db, arm, float(reward))
        except _LEDGER_ERRORS:
            return False
        return True

    def issue_receipt(self, arm: str) -> str | None:
        """Issue after a fresh first-arm success. This does not count a pull."""
        if arm not in self.config.arms or not _valid_prob(self.config.cost_weight):
            return None
        penalty = _arm_cost_penalty(arm, self.config.arms, self.config.cost_weight)
        try:
            receipt = secrets.token_hex(16)
            digest = hashlib.sha256(receipt.encode("ascii")).digest()
            with closing(self._open()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                now = int(time.time())
                db.execute("DELETE FROM pending_feedback WHERE issued <= ?", (now - RECEIPT_TTL,))
                db.execute(
                    "INSERT INTO pending_feedback(digest, arm, cost_weight, issued, penalty)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (digest, arm, self.config.cost_weight, now, penalty),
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
                    "SELECT arm, cost_weight, penalty FROM pending_feedback WHERE digest=? AND issued>?",
                    (digest, int(time.time()) - RECEIPT_TTL),
                ).fetchone()
                if row is None:
                    return False
                arm, weight, penalty = row
                if arm not in ALL_ARMS or not _valid_prob(weight):
                    return False
                if penalty is not None:
                    if not _valid_prob(penalty):
                        return False
                    effective_penalty = float(penalty)
                else:
                    # Legacy pre-v0.16 receipt rows lack a locked penalty column.
                    effective_penalty = float(weight) if arm == GEMINI else 0.0
                db.execute("DELETE FROM pending_feedback WHERE digest=?", (digest,))
                reward = max(0.0, min(1.0, 1.0 - effective_penalty)) if correct else 0.0
                self._apply(db, arm, reward)
        except _LEDGER_ERRORS:
            return False
        return True

    def stats(self) -> dict:
        """Per-arm posterior means and counts of applied rewards.

        With forgetting on, `mean` reflects the discounted evidence and
        `effective_pulls` is its remaining weight; `pulls` stays the plain count.
        """
        state = self._load()
        result = {}
        for arm, (alpha, beta, pulls) in state.items():
            result[arm] = {"mean": round(alpha / (alpha + beta), 4), "pulls": pulls}
            if self._forgetting:
                weight = (alpha - self.config.prior_alpha) + (beta - self.config.prior_beta)
                result[arm]["effective_pulls"] = round(max(0.0, weight), 4)
        return result

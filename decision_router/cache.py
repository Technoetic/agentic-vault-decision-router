"""Verified local decision cache (vCache/Surplus), fail-open circuit breaker, and privacy-safe telemetry."""

from contextlib import closing
import hashlib
import json
import math
import sqlite3
import time

from .host import state_db_path
from .providers import TRANSIENT_CODES, ProviderError, _answer as validate_answer


MAX_CACHE_ENTRIES = 512
MAX_TELEMETRY_BYTES = 256 * 1024
TELEMETRY_ALLOWLIST = frozenset({
    "ts", "route", "model", "latency_ms", "usage", "strength", "margin",
    "escalated", "agreed", "abstained", "cache_hit", "circuit_open", "failed", "error_code",
    "cost_usd", "bandit_arm", "fallback", "meta_verified", "quality_dial",
    "budget_stop", "cost_incomplete", "fallback_error", "requested_model",
    "threshold", "threshold_source", "script", "lint_flagged",
})


def _strict_float(value):
    num = float(value)
    if not math.isfinite(num):
        raise ValueError("non-finite float")
    return num


def _cache_key(model: str, state: str, questions: dict, cal_tag: str) -> str:
    # Older rows may contain fallback replies filed under the requested model.
    payload = json.dumps(["origin-v2", model, state, questions, cal_tag],
                         ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _open_decision_db():
    db = sqlite3.connect(state_db_path("decision_cache.sqlite3"), timeout=0.15)
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS decisions ("
            "key TEXT PRIMARY KEY, answer TEXT NOT NULL, hits INTEGER NOT NULL,"
            " verified INTEGER NOT NULL DEFAULT 0,"
            " errors INTEGER NOT NULL, expires_at REAL NOT NULL, touched REAL NOT NULL)"
        )
        cols = {row[1] for row in db.execute("PRAGMA table_info(decisions)").fetchall()}
        if "verified" not in cols:
            db.execute("ALTER TABLE decisions ADD COLUMN verified INTEGER NOT NULL DEFAULT 0")
    except sqlite3.Error:
        db.close()
        raise
    return db


def _validate_cached_answer(raw_answer: str, questions: dict) -> dict | None:
    if not isinstance(raw_answer, str) or len(raw_answer) > 65536 or len(questions) != 1:
        return None
    try:
        answer = json.loads(raw_answer, parse_float=_strict_float, parse_constant=_strict_float)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(answer, dict):
        return None
    question = next(iter(questions.values()))
    try:
        validate_answer(answer, question)
    except ProviderError:
        return None
    return answer


def cache_get(model: str, state: str, questions: dict, *, cal_tag: str = "",
              delta: float = 0.05, now: float | None = None) -> dict | None:
    """Return validated cached decision answer if unexpired and within error-rate budget delta."""
    ts = time.time() if now is None else now
    key = _cache_key(model, state, questions, cal_tag)
    try:
        with closing(_open_decision_db()) as db:
            row = db.execute(
                "SELECT answer, verified, errors, expires_at FROM decisions WHERE key=?", (key,)
            ).fetchone()
            if not row:
                return None
            raw_answer, verified, errors, expires_at = row
            if expires_at <= ts:
                return None
            # vCache / Surplus error-budget guard: only verified feedback counts in denominator.
            if verified > 0 and (errors / verified) > delta:
                return None
            if errors > 0 and verified == 0:
                return None
            answer = _validate_cached_answer(raw_answer, questions)
            if answer is None:
                return None
            with db:
                db.execute("UPDATE decisions SET hits=hits+1, touched=? WHERE key=?", (ts, key))
            return answer
    except (sqlite3.Error, OSError, ValueError, TypeError):
        return None


def cache_put(model: str, state: str, questions: dict, answer: dict, *, ttl: float,
              cal_tag: str = "", now: float | None = None) -> None:
    """Store a non-private local descriptor decision with bounded TTL and size."""
    if ttl <= 0:
        return
    ts = time.time() if now is None else now
    key = _cache_key(model, state, questions, cal_tag)
    try:
        encoded = json.dumps(answer, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with closing(_open_decision_db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM decisions WHERE expires_at <= ?", (ts,))
            db.execute(
                "INSERT OR REPLACE INTO decisions(key, answer, hits, verified, errors, expires_at, touched)"
                " VALUES (?, ?, 0, 0, 0, ?, ?)",
                (key, encoded, ts + ttl, ts),
            )
            count = db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
            if count > MAX_CACHE_ENTRIES:
                db.execute(
                    "DELETE FROM decisions WHERE key IN ("
                    "SELECT key FROM decisions ORDER BY touched ASC LIMIT ?)",
                    (count - MAX_CACHE_ENTRIES,),
                )
    except (sqlite3.Error, OSError, ValueError, TypeError):
        pass


def cache_record_feedback(model: str, state: str, questions: dict, *, matched: bool,
                          cal_tag: str = "", delta: float = 0.05, now: float | None = None) -> bool:
    """Update per-entry error-budget ledger atomically (Surplus/vCache); returns False if invalidated."""
    ts = time.time() if now is None else now
    key = _cache_key(model, state, questions, cal_tag)
    try:
        with closing(_open_decision_db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT verified, errors FROM decisions WHERE key=?", (key,)).fetchone()
            if not row:
                return False
            verified = row[0] + 1
            errors = row[1] + (0 if matched else 1)
            if (errors / verified) > delta:
                db.execute("DELETE FROM decisions WHERE key=?", (key,))
                return False
            db.execute(
                "UPDATE decisions SET verified=?, errors=?, touched=? WHERE key=?",
                (verified, errors, ts, key),
            )
            return True
    except (sqlite3.Error, OSError, ValueError, TypeError):
        return False


def _open_circuit_db():
    db = sqlite3.connect(state_db_path("circuit.sqlite3"), timeout=0.15)
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS circuit ("
            "name TEXT PRIMARY KEY, failures INTEGER NOT NULL, open_until REAL NOT NULL)"
        )
    except sqlite3.Error:
        db.close()
        raise
    return db


def circuit_is_open(name: str = "bizrouter", *, now: float | None = None) -> bool:
    """Return True if the fail-open cooldown window is active."""
    ts = time.time() if now is None else now
    try:
        with closing(_open_circuit_db()) as db:
            row = db.execute("SELECT open_until FROM circuit WHERE name=?", (name,)).fetchone()
            return bool(row and row[0] > ts)
    except (sqlite3.Error, OSError, ValueError):
        return False


def circuit_record_success(name: str = "bizrouter") -> None:
    """Reset consecutive transient failure counter after a healthy exchange."""
    try:
        with closing(_open_circuit_db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR REPLACE INTO circuit(name, failures, open_until) VALUES (?, 0, 0.0)", (name,))
    except (sqlite3.Error, OSError, ValueError):
        pass


def circuit_record_failure(code: str, *, threshold: int, cooldown: float,
                           name: str = "bizrouter", allowed_fails: int | None = None,
                           now: float | None = None) -> bool:
    """Record a transient provider failure; returns True if circuit transitioned to open.

    LiteLLM's `allowed_fails` maps onto the threshold: the circuit opens after
    `allowed_fails + 1` consecutive transient failures when given, otherwise
    after `threshold` failures.
    """
    effective_threshold = (allowed_fails + 1) if allowed_fails is not None else threshold
    if effective_threshold <= 0 or cooldown <= 0 or code not in TRANSIENT_CODES:
        return False
    ts = time.time() if now is None else now
    try:
        with closing(_open_circuit_db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT failures FROM circuit WHERE name=?", (name,)).fetchone()
            failures = (row[0] if row else 0) + 1
            open_until = (ts + cooldown) if failures >= effective_threshold else 0.0
            db.execute(
                "INSERT OR REPLACE INTO circuit(name, failures, open_until) VALUES (?, ?, ?)",
                (name, failures, open_until),
            )
            return open_until > ts
    except (sqlite3.Error, OSError, ValueError):
        return False


def record_telemetry(event: dict) -> None:
    """Append strictly allowlisted non-sensitive routing metrics to size-bounded local telemetry.jsonl."""
    clean = {}
    for key, value in event.items():
        if key not in TELEMETRY_ALLOWLIST:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        clean[key] = value
    if "ts" not in clean:
        clean["ts"] = round(time.time(), 3)
    try:
        path = state_db_path("telemetry.jsonl")
        line = json.dumps(clean, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
        if path.is_file() and path.stat().st_size >= MAX_TELEMETRY_BYTES:
            existing = path.read_bytes()
            tail = existing[-(MAX_TELEMETRY_BYTES // 2):]
            nl = tail.find(b"\n")
            kept = tail[nl + 1:] if nl >= 0 else b""
            path.write_bytes(kept + line.encode("utf-8"))
        else:
            with path.open("a", encoding="utf-8") as fp:
                fp.write(line)
    except (OSError, ValueError, TypeError):
        pass


def telemetry_summary(group_by: str = "script") -> dict:
    """Group local telemetry rows and report how often each group escalated, fell back or failed.

    Reads only the local telemetry.jsonl this plugin wrote. Meant for checking
    whether one confidence threshold escalates some groups (for example Hangul
    versus Latin prompts) much more often than others.
    """
    if group_by not in ("script", "route", "model", "quality_dial", "threshold_source"):
        raise ValueError("invalid group_by")
    groups: dict[str, dict[str, int]] = {}
    rows = 0
    try:
        path = state_db_path("telemetry.jsonl")
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
    except (OSError, ValueError):
        text = ""
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        rows += 1
        key = event.get(group_by)
        key = key if isinstance(key, str) and key else "unknown"
        bucket = groups.setdefault(key, {"total": 0, "decisions": 0, "escalated": 0,
                                         "fallback": 0, "abstained": 0, "failed": 0})
        bucket["total"] += 1
        bucket["decisions"] += event.get("route") in ("decision", "decision_to_tool")
        for field in ("escalated", "fallback", "abstained", "failed"):
            bucket[field] += event.get(field) is True
    for bucket in groups.values():
        bucket["escalation_rate"] = (round(bucket["escalated"] / bucket["decisions"], 4)
                                     if bucket["decisions"] else None)
    return {"group_by": group_by, "rows": rows, "groups": dict(sorted(groups.items()))}

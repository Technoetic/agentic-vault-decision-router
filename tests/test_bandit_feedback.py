"""Independent, single-use bandit feedback with isolated local state."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from decision_router import bandit
from decision_router.bandit import Bandit, BanditConfig
from decision_router.providers import GEMINI, JEV


ROOT = Path(__file__).resolve().parents[1]


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db_path = self.root / "bandit.sqlite3"
        env = patch.dict(os.environ, {"AVDR_STATE_DIR": str(self.root), "BIZROUTER_API_KEY": ""})
        env.start()
        self.addCleanup(env.stop)

    def test_invalid_prior_is_rejected_before_sampling(self):
        for field in ("prior_alpha", "prior_beta"):
            for value in (0, 1e308, 10**400, float("nan"), float("inf"), True):
                with self.assertRaises(ValueError):
                    bandit.load_config({"bandit": {"enabled": True, field: value}})

    def test_pending_receipts_have_no_reward_or_plaintext_id(self):
        selector = Bandit()
        receipt = selector.issue_receipt(JEV)
        self.assertRegex(receipt, r"^[0-9a-f]{32}$")
        self.assertNotIn(receipt.encode(), self.db_path.read_bytes())
        self.assertEqual(selector.stats()[JEV]["pulls"], 0)
        self.assertTrue(Bandit().submit_feedback(receipt, correct=False))
        self.assertFalse(selector.submit_feedback(receipt, correct=True))
        self.assertEqual(selector.stats()[JEV], {"mean": 0.3333, "pulls": 1})
        self.assertEqual(selector.stats()[GEMINI]["pulls"], 0)

    def test_receipt_locks_arm_and_cost_to_the_original_choice(self):
        selector = Bandit(BanditConfig(cost_weight=0.25, prior_alpha=2, prior_beta=3))
        receipt = selector.issue_receipt(GEMINI)
        self.assertTrue(Bandit().submit_feedback(receipt, correct=True))
        self.assertEqual(selector.stats()[GEMINI], {"mean": 0.4583, "pulls": 1})
        self.assertEqual(selector.stats()[JEV]["pulls"], 0)

    def test_invalid_or_unknown_feedback_cannot_train_a_model(self):
        selector = Bandit()
        self.assertIsNone(selector.issue_receipt("unknown"))
        for value in (None, 1, "a" * 31, "z" * 32, "a" * 32):
            self.assertFalse(selector.submit_feedback(value, correct=True))
        receipt = selector.issue_receipt(JEV)
        for value in (1, "correct", None):
            self.assertFalse(selector.submit_feedback(receipt, correct=value))
        self.assertTrue(selector.submit_feedback(receipt, correct=True))
        self.assertEqual(selector.stats()[JEV], {"mean": 0.6667, "pulls": 1})

    def test_old_proxy_rewards_do_not_bias_independent_feedback(self):
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute("CREATE TABLE bandit(arm TEXT PRIMARY KEY, alpha, beta, pulls, updated)")
            db.execute("INSERT INTO bandit VALUES (?, 501, 1, 500, 0)", (JEV,))
        self.assertEqual(Bandit().stats()[JEV], {"mean": 0.5, "pulls": 0})
        with closing(sqlite3.connect(self.db_path)) as db:
            self.assertEqual(db.execute("SELECT pulls FROM bandit").fetchone(), (500,))

    def test_limit_and_expiration_apply_to_pending_receipts(self):
        selector = Bandit()
        with patch.object(bandit, "MAX_PENDING", 2), patch.object(bandit.time, "time", return_value=100):
            first, second, third = [selector.issue_receipt(JEV) for _ in range(3)]
            self.assertFalse(selector.submit_feedback(first, correct=True))
            self.assertTrue(selector.submit_feedback(second, correct=True))
        with patch.object(bandit.time, "time", return_value=100 + bandit.RECEIPT_TTL):
            self.assertFalse(selector.submit_feedback(third, correct=True))
        self.assertEqual(selector.stats()[JEV]["pulls"], 1)

    def test_concurrent_duplicate_and_distinct_feedback(self):
        selector = Bandit()
        receipts = [selector.issue_receipt(arm) for arm in (JEV, GEMINI) * 8]
        self.assertEqual(len(set(receipts)), 16)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda r: Bandit().submit_feedback(r, correct=True), receipts * 2))
        for i in range(16):
            self.assertEqual(results[i] + results[i + 16], 1)
        self.assertEqual(selector.stats()[JEV]["pulls"], 8)
        self.assertEqual(selector.stats()[GEMINI]["pulls"], 8)

    def test_preloaded_instances_cannot_overwrite_each_others_counts(self):
        one, two = Bandit(), Bandit()
        one.select()
        two.select()
        self.assertTrue(one.record(JEV, 0))
        self.assertTrue(two.record(JEV, 1))
        for selector in (one, two, Bandit()):
            self.assertEqual(selector.stats()[JEV], {"mean": 0.5, "pulls": 2})

    def test_failed_transaction_keeps_the_receipt_redeemable(self):
        selector = Bandit()
        receipt = selector.issue_receipt(JEV)
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute("CREATE TRIGGER fail_update BEFORE INSERT ON arm_feedback "
                       "BEGIN SELECT RAISE(ABORT, 'test'); END")
        self.assertFalse(selector.submit_feedback(receipt, correct=True))
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute("DROP TRIGGER fail_update")
        self.assertTrue(selector.submit_feedback(receipt, correct=True))
        self.assertEqual(selector.stats()[JEV]["pulls"], 1)

    def test_cli_works_offline_and_does_not_echo_receipts(self):
        receipt = Bandit().issue_receipt(JEV)

        def run(*args, isolated=False):
            command = (["-I", str(ROOT / "decision_router" / "feedback.py")] if isolated
                       else ["-m", "decision_router.feedback"])
            return subprocess.run([sys.executable, "-B", *command, *args], cwd=ROOT,
                                  capture_output=True, text=True, timeout=15)

        self.assertIn("first", run("--help").stdout)
        for args in ((receipt, "maybe"), ("correct", receipt)):
            bad = run(*args)
            self.assertEqual(bad.returncode, 2)
            self.assertNotIn(receipt, bad.stderr)
        good = run(receipt, "incorrect", isolated=True)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertNotIn(receipt, good.stdout)
        repeated = run(receipt, "correct")
        self.assertEqual(repeated.returncode, 1)
        self.assertNotIn(receipt, repeated.stderr)
        self.assertEqual(Bandit().stats()[JEV], {"mean": 0.3333, "pulls": 1})

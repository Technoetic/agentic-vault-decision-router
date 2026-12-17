"""Backward-compatibility tests for DR_* primary and AVDR_* / AVPR_* / legacy home fallback."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from decision_router import catalog, host


class RenameCompatibilityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _clean_env(self, **extra):
        env = {k: v for k, v in os.environ.items()
               if k not in ("DR_CONFIG", "AVDR_CONFIG", "AVPR_CONFIG",
                            "DR_STATE_DIR", "AVDR_STATE_DIR", "AVPR_STATE_DIR")}
        env.update(extra)
        return patch.dict(os.environ, env, clear=True)

    def test_config_env_precedence_dr_over_avdr_over_avpr(self):
        dr = self.home / "dr.json"
        avdr = self.home / "avdr.json"
        avpr = self.home / "avpr.json"
        dr.write_text(json.dumps({"low_cost_tagging": True}), encoding="utf-8")
        avdr.write_text(json.dumps({"low_cost_tagging": False, "telemetry": True}), encoding="utf-8")
        avpr.write_text(json.dumps({"telemetry": False}), encoding="utf-8")
        with self._clean_env(DR_CONFIG=str(dr), AVDR_CONFIG=str(avdr), AVPR_CONFIG=str(avpr)):
            self.assertEqual(catalog.config(), {"low_cost_tagging": True})
        with self._clean_env(AVDR_CONFIG=str(avdr), AVPR_CONFIG=str(avpr)):
            self.assertEqual(catalog.config(), {"low_cost_tagging": False, "telemetry": True})
        with self._clean_env(AVPR_CONFIG=str(avpr)):
            self.assertEqual(catalog.config(), {"telemetry": False})

    def test_config_explicit_higher_env_missing_does_not_fallback(self):
        missing = self.home / "missing.json"
        avdr = self.home / "avdr.json"
        avpr = self.home / "avpr.json"
        avdr.write_text(json.dumps({"low_cost_tagging": True}), encoding="utf-8")
        avpr.write_text(json.dumps({"low_cost_tagging": True}), encoding="utf-8")
        with self._clean_env(DR_CONFIG=str(missing), AVDR_CONFIG=str(avdr), AVPR_CONFIG=str(avpr)):
            self.assertEqual(catalog.config(), {})
        with self._clean_env(AVDR_CONFIG=str(missing), AVPR_CONFIG=str(avpr)):
            self.assertEqual(catalog.config(), {})

    def test_config_three_tier_home_fallback_and_primary_precedence(self):
        avpr_dir = self.home / ".agentic-vault-prompt-router"
        avpr_dir.mkdir()
        (avpr_dir / "config.json").write_text(json.dumps({"telemetry": True}), encoding="utf-8")
        with self._clean_env(), patch("decision_router.catalog.Path.home", return_value=self.home):
            self.assertEqual(catalog.config(), {"telemetry": True})
            avdr_dir = self.home / ".agentic-vault-decision-router"
            avdr_dir.mkdir()
            (avdr_dir / "config.json").write_text(json.dumps({"low_cost_tagging": True}), encoding="utf-8")
            self.assertEqual(catalog.config(), {"low_cost_tagging": True})
            dr_dir = self.home / ".decision-router"
            dr_dir.mkdir()
            (dr_dir / "config.json").write_text(json.dumps({"telemetry": False}), encoding="utf-8")
            self.assertEqual(catalog.config(), {"telemetry": False})

    def test_config_unsafe_primary_parent_does_not_fallback_to_legacy(self):
        avdr_dir = self.home / ".agentic-vault-decision-router"
        avdr_dir.mkdir()
        (avdr_dir / "config.json").write_text(json.dumps({"telemetry": True}), encoding="utf-8")
        (self.home / ".decision-router").write_text("regular file", encoding="utf-8")
        with self._clean_env(), patch("decision_router.catalog.Path.home", return_value=self.home):
            self.assertEqual(catalog.config(), {})

    def test_state_dir_env_precedence_dr_over_avdr_over_avpr(self):
        dr_state = self.home / "dr-state"
        avdr_state = self.home / "avdr-state"
        avpr_state = self.home / "avpr-state"
        with self._clean_env(DR_STATE_DIR=str(dr_state), AVDR_STATE_DIR=str(avdr_state),
                             AVPR_STATE_DIR=str(avpr_state)):
            self.assertEqual(host.state_db_path("test.sqlite3"), dr_state / "test.sqlite3")
        with self._clean_env(AVDR_STATE_DIR=str(avdr_state), AVPR_STATE_DIR=str(avpr_state)):
            self.assertEqual(host.state_db_path("test.sqlite3"), avdr_state / "test.sqlite3")
        with self._clean_env(AVPR_STATE_DIR=str(avpr_state)):
            self.assertEqual(host.state_db_path("test.sqlite3"), avpr_state / "test.sqlite3")

    def test_state_dir_three_tier_home_fallback_and_primary_precedence(self):
        avpr_state = self.home / ".agentic-vault-prompt-router" / "state"
        avpr_state.mkdir(parents=True, mode=0o700)
        avpr_state.chmod(0o700)
        with self._clean_env(), patch("decision_router.host.Path.home", return_value=self.home):
            self.assertEqual(host.state_db_path("test.sqlite3"), avpr_state / "test.sqlite3")
            avdr_state = self.home / ".agentic-vault-decision-router" / "state"
            avdr_state.mkdir(parents=True, mode=0o700)
            avdr_state.chmod(0o700)
            self.assertEqual(host.state_db_path("test.sqlite3"), avdr_state / "test.sqlite3")
            dr_state = self.home / ".decision-router" / "state"
            dr_state.mkdir(parents=True, mode=0o700)
            dr_state.chmod(0o700)
            self.assertEqual(host.state_db_path("test.sqlite3"), dr_state / "test.sqlite3")

    def test_state_dir_fresh_default_uses_decision_router_home(self):
        with self._clean_env(), patch("decision_router.host.Path.home", return_value=self.home):
            db = host.state_db_path("test.sqlite3")
            self.assertEqual(db, self.home / ".decision-router" / "state" / "test.sqlite3")
            self.assertTrue(db.parent.is_dir())

    def test_state_dir_not_a_directory_on_legacy_probe_allows_fresh_primary(self):
        (self.home / ".agentic-vault-decision-router").write_text("regular file", encoding="utf-8")
        (self.home / ".agentic-vault-prompt-router").write_text("regular file", encoding="utf-8")
        with self._clean_env(), patch("decision_router.host.Path.home", return_value=self.home):
            db = host.state_db_path("test.sqlite3")
            self.assertEqual(db, self.home / ".decision-router" / "state" / "test.sqlite3")

        # Also simulate POSIX ENOTDIR explicitly when running on Windows.
        real_lstat = Path.lstat
        fresh_home = self.home / "posix-sim"
        fresh_home.mkdir()
        sim_avdr_state = fresh_home / ".agentic-vault-decision-router" / "state"
        sim_avpr_state = fresh_home / ".agentic-vault-prompt-router" / "state"
        triggered = 0

        def fake_lstat(path_self, *args, **kwargs):
            nonlocal triggered
            if path_self in (sim_avdr_state, sim_avpr_state):
                triggered += 1
                raise NotADirectoryError("Not a directory")
            return real_lstat(path_self, *args, **kwargs)

        with self._clean_env(), \
             patch("decision_router.host.Path.home", return_value=fresh_home), \
             patch.object(Path, "lstat", fake_lstat):
            db = host.state_db_path("test.sqlite3")
            self.assertEqual(db, fresh_home / ".decision-router" / "state" / "test.sqlite3")
        self.assertEqual(triggered, 2)

    def test_state_dir_unsafe_primary_parent_or_state_fails_closed_without_legacy_fallback(self):
        legacy_state = self.home / ".agentic-vault-decision-router" / "state"
        legacy_state.mkdir(parents=True)
        # Regular file at primary parent (~/.decision-router) must fail closed.
        (self.home / ".decision-router").write_text("file", encoding="utf-8")
        with self._clean_env(), patch("decision_router.host.Path.home", return_value=self.home):
            with self.assertRaises(OSError):
                host.state_db_path("test.sqlite3")

        # Regular file at primary state itself must fail closed.
        (self.home / ".decision-router").unlink()
        (self.home / ".decision-router").mkdir()
        (self.home / ".decision-router" / "state").write_text("file", encoding="utf-8")
        with self._clean_env(), patch("decision_router.host.Path.home", return_value=self.home):
            with self.assertRaises(OSError):
                host.state_db_path("test.sqlite3")

        # Regular file at legacy AVDR state when primary is absent must also fail closed.
        (self.home / ".decision-router" / "state").unlink()
        legacy_state.rmdir()
        legacy_state.write_text("file", encoding="utf-8")
        with self._clean_env(), patch("decision_router.host.Path.home", return_value=self.home):
            with self.assertRaises(OSError):
                host.state_db_path("test.sqlite3")

    def test_relative_env_vars_fail_closed_without_fallback(self):
        valid_cfg = self.home / "valid.json"
        valid_cfg.write_text(json.dumps({"low_cost_tagging": True}), encoding="utf-8")
        valid_state = self.home / "valid-state"
        with self._clean_env(DR_CONFIG="relative.json", AVDR_CONFIG=str(valid_cfg), AVPR_CONFIG=str(valid_cfg)):
            with self.assertRaises(ValueError) as ctx:
                catalog.config()
            self.assertIn("DR_CONFIG", str(ctx.exception))
        with self._clean_env(AVDR_CONFIG="relative.json", AVPR_CONFIG=str(valid_cfg)):
            with self.assertRaises(ValueError) as ctx:
                catalog.config()
            self.assertIn("AVDR_CONFIG", str(ctx.exception))
        with self._clean_env(AVPR_CONFIG="relative.json"):
            with self.assertRaises(ValueError) as ctx:
                catalog.config()
            self.assertIn("AVPR_CONFIG", str(ctx.exception))
        with self._clean_env(DR_STATE_DIR="relative-state", AVDR_STATE_DIR=str(valid_state)):
            with self.assertRaises(ValueError):
                host.state_db_path("test.sqlite3")
        with self._clean_env(AVDR_STATE_DIR="relative-state", AVPR_STATE_DIR=str(valid_state)):
            with self.assertRaises(ValueError):
                host.state_db_path("test.sqlite3")
        with self._clean_env(AVPR_STATE_DIR="relative-state"):
            with self.assertRaises(ValueError):
                host.state_db_path("test.sqlite3")


if __name__ == "__main__":
    unittest.main()

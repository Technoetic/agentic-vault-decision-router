"""Backward-compatibility tests for AVDR_* primary and AVPR_* / legacy home fallback."""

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
               if k not in ("AVDR_CONFIG", "AVPR_CONFIG", "AVDR_STATE_DIR", "AVPR_STATE_DIR")}
        env.update(extra)
        return patch.dict(os.environ, env, clear=True)

    def test_config_env_precedence_avdr_over_avpr(self):
        avdr = self.home / "avdr.json"
        avpr = self.home / "avpr.json"
        avdr.write_text(json.dumps({"low_cost_tagging": True}), encoding="utf-8")
        avpr.write_text(json.dumps({"low_cost_tagging": False}), encoding="utf-8")
        with self._clean_env(AVDR_CONFIG=str(avdr), AVPR_CONFIG=str(avpr)):
            self.assertEqual(catalog.config(), {"low_cost_tagging": True})

    def test_config_explicit_avdr_missing_does_not_fallback_to_avpr(self):
        missing = self.home / "missing.json"
        avpr = self.home / "avpr.json"
        avpr.write_text(json.dumps({"low_cost_tagging": True}), encoding="utf-8")
        with self._clean_env(AVDR_CONFIG=str(missing), AVPR_CONFIG=str(avpr)):
            self.assertEqual(catalog.config(), {})

    def test_config_legacy_avpr_env_fallback(self):
        avpr = self.home / "avpr.json"
        avpr.write_text(json.dumps({"low_cost_tagging": True}), encoding="utf-8")
        with self._clean_env(AVPR_CONFIG=str(avpr)):
            self.assertEqual(catalog.config(), {"low_cost_tagging": True})

    def test_config_legacy_home_fallback_and_primary_precedence(self):
        legacy_dir = self.home / ".agentic-vault-prompt-router"
        legacy_dir.mkdir()
        (legacy_dir / "config.json").write_text(json.dumps({"telemetry": True}), encoding="utf-8")
        with self._clean_env(), patch("decision_router.catalog.Path.home", return_value=self.home):
            self.assertEqual(catalog.config(), {"telemetry": True})
            primary_dir = self.home / ".agentic-vault-decision-router"
            primary_dir.mkdir()
            (primary_dir / "config.json").write_text(json.dumps({"telemetry": False}), encoding="utf-8")
            self.assertEqual(catalog.config(), {"telemetry": False})

    def test_state_dir_env_precedence_avdr_over_avpr(self):
        avdr_state = self.home / "avdr-state"
        avpr_state = self.home / "avpr-state"
        with self._clean_env(AVDR_STATE_DIR=str(avdr_state), AVPR_STATE_DIR=str(avpr_state)):
            db = host.state_db_path("test.sqlite3")
            self.assertEqual(db, avdr_state / "test.sqlite3")

    def test_state_dir_legacy_avpr_env_fallback(self):
        avpr_state = self.home / "avpr-state"
        with self._clean_env(AVPR_STATE_DIR=str(avpr_state)):
            db = host.state_db_path("test.sqlite3")
            self.assertEqual(db, avpr_state / "test.sqlite3")

    def test_state_dir_legacy_home_fallback_and_primary_precedence(self):
        legacy_state = self.home / ".agentic-vault-prompt-router" / "state"
        legacy_state.mkdir(parents=True)
        with self._clean_env(), patch("decision_router.host.Path.home", return_value=self.home):
            self.assertEqual(host.state_db_path("test.sqlite3"), legacy_state / "test.sqlite3")
            primary_state = self.home / ".agentic-vault-decision-router" / "state"
            primary_state.mkdir(parents=True)
            self.assertEqual(host.state_db_path("test.sqlite3"), primary_state / "test.sqlite3")

    def test_state_dir_fresh_default_uses_decision_router_home(self):
        with self._clean_env(), patch("decision_router.host.Path.home", return_value=self.home):
            db = host.state_db_path("test.sqlite3")
            self.assertEqual(db, self.home / ".agentic-vault-decision-router" / "state" / "test.sqlite3")
            self.assertTrue(db.parent.is_dir())


if __name__ == "__main__":
    unittest.main()

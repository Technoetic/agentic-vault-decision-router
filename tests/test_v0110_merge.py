"""v0.11.0: behaviour that depends on more than one change in this release.

- The profile digest that `report_detail` prints is the first 8 hex digits of
  the certificate's `calibration_profile_sha256` (D004 and C007).
- A daily cap still guards the real client when `report_egress` wraps it, and
  the refused call is reported as stopped before sending (D017 and D018).
- `evaluate` prints its JSON in ASCII, so the Hangul that the perturbation
  section (C024) and catalog names in `--compare-fusion` (C038) add cannot
  stop it on a console that has no Hangul (cp1252).
"""

import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from decision_router import cache, calibration, catalog, certify, evaluate, providers, router
from decision_router.providers import EMBED, JEV, RERANK

PROFILES = (
    [{"max_x": 0.7, "p": 0.6}, {"max_x": 1.0, "p": 0.9}],
    # Key order and an integer bound do not change either digest.
    [{"p": 0.6, "max_x": 0.7}, {"p": 0.9, "max_x": 1}],
)
WRITE = "회의 안내문을 작성해 줘"


class _Wire(unittest.TestCase):
    """The real router and client, with the HTTPS exchange replaced by scripted replies."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        env = patch.dict(os.environ, {"AVDR_STATE_DIR": tmp.name, "BIZROUTER_API_KEY": "unit-only-credential"})
        env.start()
        self.addCleanup(env.stop)
        self.settings = {}
        self.calls = []
        self.answers = []
        for mock in (patch.object(router.catalog, "config", side_effect=lambda: self.settings),
                     patch.object(providers, "_exchange", side_effect=self.exchange)):
            mock.start()
            self.addCleanup(mock.stop)

    def exchange(self, origin, path, key, body, deadline):
        payload = json.loads(body)
        model = payload["model"]
        self.calls.append(model)
        if model in (EMBED, RERANK):
            raise AssertionError("no tool search expected")
        confidence = self.answers.pop(0)
        qid, question = next(iter(payload["questions"].items()))
        labels = question["criteria"]
        probs = {k: confidence if k == "write" else (1 - confidence) / (len(labels) - 1) for k in labels}
        return {"model": model, "answers": {qid: {"type": "choice", "choice": "write",
                "confidence": confidence, "probabilities": probs}},
                "usage": {"input_tokens": 1000, "output_tokens": 0}}

    def submit(self, *answers):
        self.answers = list(answers)
        self.calls.clear()
        return router.route(WRITE)


class ProfileDigestTests(_Wire):
    def test_the_digest_beside_s_is_the_certificate_digest_prefix(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                # certify reads the settings through catalog.config, as the router does (patched in setUp).
                self.settings = {"report_detail": True, "calibration": {"models": {JEV: profile}}}
                full = certify.protocol_for()["calibration_profile_sha256"]
                profiles = calibration.load_config(catalog.config()).profiles
                self.assertRegex(full, r"\A[0-9a-f]{64}\Z")
                self.assertEqual(router._profile_digest(profiles[JEV]), full[:8])
                outcome = self.submit(0.95)
                self.assertFalse(outcome.failed)
                self.assertIn(f"basis: calibrated profile {full[:8]}, raw 0.95 -> 0.9;", outcome.message)
                self.assertEqual(self.calls, [JEV])


class CapThroughSendLogTests(_Wire):
    def test_a_cap_refusal_behind_the_send_log_is_counted_and_reported(self):
        self.settings = {"daily_call_cap": 1, "report_egress": True}
        # 0.51 is below the default threshold, so the router asks for a review; the cap refuses it.
        outcome = self.submit(0.51)
        self.assertEqual(self.calls, [JEV])
        self.assertFalse(outcome.failed)
        self.assertIn(" | Review skipped (local daily cap).", outcome.message)
        self.assertIn(" | Sent this submission: ", outcome.message)
        self.assertIn("1 request stopped before sending", outcome.message)
        self.assertTrue(outcome.message.endswith("."))
        self.assertIn("Local daily cap reached (1 call", outcome.notice)
        with contextlib.closing(sqlite3.connect(self.state / cache.DAILY_USAGE_DB)) as db:
            self.assertEqual(db.execute("SELECT calls FROM daily_usage").fetchall(), [(1,)])

    def test_a_blocked_first_call_still_ends_with_the_egress_line(self):
        self.settings = {"daily_call_cap": 1, "report_egress": True}
        self.submit(0.95)
        outcome = self.submit()
        self.assertEqual(self.calls, [])
        self.assertTrue(outcome.failed)
        self.assertTrue(outcome.message.startswith("Local daily cap reached (1 call"), outcome.message)
        self.assertTrue(outcome.message.endswith(" | Sent this submission: nothing (1 request stopped before sending)."),
                        outcome.message)


class EvaluateConsoleTests(unittest.TestCase):
    """`evaluate` output on a console whose code page cannot encode Hangul."""

    def setUp(self):
        exchange = patch.object(providers, "_exchange", side_effect=AssertionError("network disabled"))
        exchange.start()
        self.addCleanup(exchange.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "config.json"
        env = patch.dict(os.environ, {"AVDR_STATE_DIR": str(self.root / "state"), "AVDR_CONFIG": str(self.config)})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("BIZROUTER_API_KEY", None)

    def run_cp1252(self, argv):
        raw = io.BytesIO()
        console = io.TextIOWrapper(raw, encoding="cp1252", errors="strict", newline="\n")
        with contextlib.redirect_stdout(console):
            code = evaluate.main(argv)
        console.flush()
        text = raw.getvalue().decode("ascii")
        return code, text, json.loads(text)

    def test_default_report_with_hangul_variants(self):
        code, text, report = self.run_cp1252([])
        self.assertEqual(code, 0)
        self.assertTrue(report["all_pass"])
        self.assertIn("\\u", text)
        self.assertIn("\ubbf8\ud305", json.dumps(report["perturbation_robustness"], ensure_ascii=False))
        self.assertFalse((self.root / "state").exists())

    def test_compare_fusion_plan_with_hangul_catalog_names(self):
        names = ("\uc77c\uc815.\ucc3e\uae30", "\ud68c\uc758.\uc791\uc131")
        self.config.write_text(json.dumps({"catalog": [
            {"name": names[0], "description": "Find calendar events for a day."},
            {"name": names[1], "description": "Write meeting notes from an agenda."},
        ]}), encoding="utf-8")
        labels = self.root / "labels.json"
        labels.write_text(json.dumps([{"query": "Look up pending purchase orders", "gold": names[0]}]),
                          encoding="utf-8")
        code, _, report = self.run_cp1252(["--compare-fusion", str(labels)])
        self.assertEqual(code, 1)
        self.assertFalse(report["completed"])
        self.assertIn(names[0], json.dumps(report, ensure_ascii=False))
        self.assertFalse((self.root / "state").exists())


if __name__ == "__main__":
    unittest.main()

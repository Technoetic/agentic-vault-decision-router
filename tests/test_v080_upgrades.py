"""v0.8.0 upgrades: locked specification, exact certificate checker, gate, deviation record."""

import contextlib
import io
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from decision_router import calibration, certify, evaluate, gate, providers, spec
from decision_router.providers import JEV

ROOT = Path(__file__).resolve().parents[1]
ROWS = [[0.95, True]] * 146 + [{"score": 0.95, "correct": False}] * 4 + [[0.6, 0]] * 50


def _run(argv):
    out = io.StringIO()
    with patch.object(providers, "_exchange", side_effect=AssertionError("no network")), \
            contextlib.redirect_stdout(out):
        code = certify.main(argv)
    return code, json.loads(out.getvalue())


def _copy_gate_tree(target: Path) -> Path:
    for name in gate.LOCKED + (gate.LOCK_NAME, "decision_router/__init__.py"):
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target / name)
    return target


def _append(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as fp:
        fp.write(text)


class CheckedCertificateTests(unittest.TestCase):
    def test_cli_prints_a_certificate_the_checker_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.json"
            path.write_text(json.dumps(ROWS), encoding="utf-8")
            code, report = _run([str(path), "--top", "0.95", "--step", "0.05", "--model", JEV])
        self.assertEqual(code, 0)
        self.assertTrue(report["certified"])
        self.assertEqual(report["checker"]["verdict"], "accepted")
        self.assertEqual(report["checker"]["spec_sha256"], gate.file_sha256(ROOT / gate.SPEC_PATH))
        certificate = report["certificate"]
        self.assertEqual(tuple(certificate), certify.CERTIFICATE_KEYS)
        self.assertEqual((certificate["alpha"], certificate["delta"]), ("0.1", "0.1"))
        self.assertEqual(certificate["threshold"], report["threshold"])
        self.assertEqual(certificate["grid"][0], 0.95)
        # The earlier output keys keep their meaning.
        self.assertEqual(report["apply"], {"calibration": {"escalation_thresholds": {JEV: 0.65}}})
        self.assertEqual((report["accepted"], report["errors"], report["samples"]), (150, 4, 200))

    def test_nothing_is_checked_when_nothing_was_certified(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.json"
            path.write_text(json.dumps([[0.99, True]] * 10), encoding="utf-8")
            code, report = _run([str(path)])
        self.assertEqual(code, 0)
        self.assertFalse(report["certified"])
        self.assertEqual(report["checker"]["verdict"], "nothing_to_check")
        self.assertNotIn("certificate", report)
        self.assertNotIn("apply", report)

    def test_a_search_result_the_checker_rejects_is_not_certified(self):
        honest = calibration.certify_threshold
        rows = [row if isinstance(row, list) else [row["score"], row["correct"]] for row in ROWS]

        def overclaiming(pairs, **kwargs):
            # Claims the step the walk stopped at: 200 accepted with 54 wrong.
            result = honest(pairs, **kwargs)
            result.update(threshold=0.6, accepted=200, errors=54, coverage=1.0)
            return result

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            with patch.object(calibration, "certify_threshold", side_effect=overclaiming):
                code, report = _run([str(path), "--top", "0.95", "--step", "0.05", "--bottom", "0.6"])
        self.assertEqual(code, 0)
        self.assertFalse(report["certified"])
        self.assertIsNone(report["threshold"])
        self.assertEqual(report["reason"], "checker_rejected")
        self.assertEqual(report["checker"]["verdict"], "rejected")
        self.assertEqual((report["checker"]["reason"], report["checker"]["failed_step"]), ("step_fails", 0.6))
        self.assertEqual(report["search_claimed"]["threshold"], 0.6)
        self.assertNotIn("apply", report)
        self.assertNotIn("certificate", report)

    def test_check_mode_runs_the_checker_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs = Path(tmp) / "pairs.json"
            pairs.write_text(json.dumps(ROWS), encoding="utf-8")
            _, report = _run([str(pairs), "--top", "0.95", "--step", "0.05"])
            whole = Path(tmp) / "report.json"
            whole.write_text(json.dumps(report), encoding="utf-8")
            bare = Path(tmp) / "certificate.json"
            bare.write_text(json.dumps(report["certificate"]), encoding="utf-8")
            with patch.object(calibration, "certify_threshold", side_effect=AssertionError("search must not run")):
                for document in (whole, bare):
                    code, verdict = _run([str(pairs), "--check", str(document)])
                    self.assertEqual(code, 0)
                    self.assertTrue(verdict["holds"])
                    self.assertTrue(verdict["issued_under_this_spec"])
                    self.assertIn("cannot check", verdict["note"])

                lowered = dict(report["certificate"], threshold=0.6, accepted=200, errors=54)
                bare.write_text(json.dumps(lowered), encoding="utf-8")
                code, verdict = _run([str(pairs), "--check", str(bare)])
                self.assertEqual((code, verdict["holds"], verdict["reason"]), (1, False, "step_fails"))

                other_spec = dict(report["certificate"], spec_sha256="0" * 64)
                bare.write_text(json.dumps(other_spec), encoding="utf-8")
                code, verdict = _run([str(pairs), "--check", str(bare)])
                self.assertEqual((code, verdict["holds"], verdict["issued_under_this_spec"]), (0, True, False))

                # Other rows: the same certificate no longer holds.
                pairs.write_text(json.dumps([[0.95, False]] * 200), encoding="utf-8")
                bare.write_text(json.dumps(report["certificate"]), encoding="utf-8")
                code, verdict = _run([str(pairs), "--check", str(bare)])
                self.assertEqual((code, verdict["holds"]), (1, False))

                bare.write_text("[1, 2]", encoding="utf-8")
                code, verdict = _run([str(pairs), "--check", str(bare)])
                self.assertEqual((code, verdict["reason"]), (1, "unknown_spec_version"))
                for argv in ([str(pairs), "--check", str(bare), "--alpha", "0.1"],
                             [str(pairs), "--check", str(Path(tmp) / "missing.json")]):
                    code, verdict = _run(argv)
                    self.assertEqual(code, 2)
                    self.assertIn("error", verdict)

    def test_rates_are_written_as_plain_decimals(self):
        for value, text in ((0.1, "0.1"), (0.25, "0.25"), (1e-05, "0.00001"), (0.05, "0.05"),
                            (0.30000000000000004, "0.30000000000000004")):
            self.assertEqual(certify.plain_decimal(value), text)
            self.assertIsNotNone(spec.read_rate(text))

    def test_search_and_specification_share_their_limits(self):
        self.assertEqual(spec.MAX_ROWS, calibration.MAX_CERTIFY_PAIRS)
        self.assertEqual(spec.MAX_GRID, calibration.MAX_CERTIFY_GRID)
        result = calibration.certify_threshold([(0.995, True)] * 400, alpha=0.1, delta=0.1)
        self.assertEqual(certify.checked(result, [(0.995, True)] * 400)["checker"]["verdict"], "accepted")

    def test_search_and_checker_agree_on_seeded_samples(self):
        rng = random.Random(80)
        grid = (0.9, 0.8, 0.7, 0.6, 0.5)
        agreed = 0
        for _ in range(120):
            size = rng.randrange(20, 400)
            accuracy = rng.choice((0.8, 0.9, 0.95, 0.99))
            rows = [(rng.choice(grid), rng.random() < accuracy) for _ in range(size)]
            for alpha, delta in ((0.1, 0.1), (0.2, 0.05)):
                searched = calibration.certify_threshold(rows, alpha=alpha, delta=delta, grid=grid)
                # The same walk with the specification's exact test.
                exact = None
                for step in grid:
                    if not spec.step_passes(*spec.counts_at(rows, step), spec.read_rate(str(alpha)),
                                            spec.read_rate(str(delta))):
                        break
                    exact = step
                self.assertEqual(searched["threshold"], exact)
                result = certify.checked(searched, rows, grid)
                self.assertNotEqual(result["checker"]["verdict"], "rejected")
                agreed += result["certified"]
        self.assertGreater(agreed, 20)

    def test_evaluation_counts_only_checked_certificates(self):
        simulation = evaluate.run_evaluation()["certified_threshold"]["simulation"]
        checker = simulation["exact_checker"]
        self.assertEqual(checker["rejected"], 0)
        self.assertEqual(checker["accepted"], simulation["certified_trials"])
        self.assertEqual(checker["search_certified"], checker["accepted"] + checker["rejected"])
        self.assertTrue(simulation["within_delta"])


class GateTests(unittest.TestCase):
    def test_repository_gate_passes(self):
        report = gate.run()
        self.assertTrue(report["all_pass"], report)
        self.assertEqual([entry["path"] for entry in report["lock"]["entries"]], list(gate.LOCKED))
        self.assertEqual(report["loaded_modules"]["added"], ["decision_router", "decision_router.spec"])
        self.assertEqual(report["static_scan"]["violations"], [])

    def test_lock_file_is_in_the_format_sha256sum_reads(self):
        lines = (ROOT / gate.LOCK_NAME).read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), len(gate.LOCKED))
        for line, name in zip(lines, gate.LOCKED):
            self.assertRegex(line, r"^[0-9a-f]{64}  " + re.escape(name) + r"$")

    def test_a_changed_locked_file_fails_the_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _copy_gate_tree(Path(tmp))
            self.assertTrue(gate.run(root)["all_pass"])
            _append(root / gate.SPEC_PATH, "# a comment changes the bytes\n")
            report = gate.run(root)
            self.assertFalse(report["all_pass"])
            self.assertEqual({entry["path"]: entry["status"] for entry in report["lock"]["entries"]}[gate.SPEC_PATH],
                             "changed")
            # Only the lock noticed: the code is the same.
            self.assertTrue(report["static_scan"]["all_pass"])
            self.assertTrue(report["loaded_modules"]["all_pass"])
            (root / "tests" / "test_spec_sanity.py").unlink()
            statuses = {entry["path"]: entry["status"] for entry in gate.check_lock(root)["entries"]}
            self.assertEqual(statuses["tests/test_spec_sanity.py"], "missing")
            _append(root / gate.LOCK_NAME, "0" * 64 + "  decision_router/router.py\n")
            self.assertIn({"path": "decision_router/router.py", "status": "unexpected_entry"},
                          gate.check_lock(root)["entries"])
            (root / gate.LOCK_NAME).write_text("not a lock\n", encoding="utf-8")
            self.assertFalse(gate.check_lock(root)["all_pass"])
            (root / gate.LOCK_NAME).unlink()
            self.assertFalse(gate.run(root)["all_pass"])

    def test_static_scan_reads_code_and_not_text(self):
        quiet = ('"""eval(x), import os, 1/2 and 0.5 in a docstring."""\n'
                 "from fractions import Fraction\n"
                 "# exec('x'); open('f'); float(1)\n"
                 "TEXT = 'getattr(a, b) __import__ 3.14'\n"
                 "def is_number(value):\n"
                 "    return type(value) in (int, float) and 0 <= value <= 1\n"
                 "HALF = Fraction(1, 2)\n")
        self.assertEqual(gate.static_scan(quiet), [])
        loud = {
            "import os\n": "import", "from fractions import Decimal\n": "import",
            "from fractions import Fraction as F\n": "import", "from . import calibration\n": "import",
            "x = eval('1')\n": "name", "y = __import__('os')\n": "name", "z = getattr(1, 'real')\n": "name",
            "w = (1).__class__\n": "name", "f = open\n": "name",
            "a = float(1)\n": "call", "b = round(1)\n": "call",
            "c = 0.5\n": "fraction_literal", "d = 1 / 2\n": "true_division",
            "e = 1\ne /= 2\n": "true_division",
            "def g():\n    global h\n    h = 1\n": "rebinding", "def broken(:\n": "syntax",
        }
        for source, rule in loud.items():
            rules = [item["rule"] for item in gate.static_scan(source)]
            self.assertIn(rule, rules, source)

    def test_loaded_modules_see_what_the_scan_cannot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _copy_gate_tree(Path(tmp))
            # The package file is not the scanned file, so the scan stays quiet.
            _append(root / "decision_router" / "__init__.py", "import colorsys\n")
            report = gate.run(root)
            self.assertTrue(report["static_scan"]["all_pass"])
            self.assertFalse(report["loaded_modules"]["all_pass"])
            self.assertEqual(report["loaded_modules"]["unexpected"], ["colorsys"])
            self.assertFalse(report["all_pass"])

    def test_loaded_modules_follow_the_code_that_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _copy_gate_tree(Path(tmp))
            path = root / gate.SPEC_PATH
            source = path.read_text(encoding="utf-8")
            marker = "def counts_at(rows, step):\n"
            self.assertIn(marker, source)
            with path.open("w", encoding="utf-8", newline="\n") as fp:
                fp.write(source.replace(marker, marker + "    import colorsys\n"))
            # Nothing is loaded at import time. The probe has to run a check to see it.
            loaded = gate.check_loaded_modules(root)
            self.assertEqual(loaded["unexpected"], ["colorsys"])
            self.assertEqual([item["rule"] for item in gate.check_static(root)["violations"]], ["import"])

    def test_a_vacuous_checker_fails_the_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _copy_gate_tree(Path(tmp))
            path = root / gate.SPEC_PATH
            source = path.read_text(encoding="utf-8")
            marker = '    """The test one grid step must pass."""\n'
            self.assertIn(marker, source)
            with path.open("w", encoding="utf-8", newline="\n") as fp:
                fp.write(source.replace(marker, marker + "    return True\n"))
            loaded = gate.check_loaded_modules(root)
            self.assertFalse(loaded["sample_verdicts_ok"])
            self.assertFalse(loaded["all_pass"])

    def test_gate_command_reports_and_sets_its_exit_status(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(gate.main([]), 0)
        self.assertTrue(json.loads(out.getvalue())["all_pass"])

    def test_write_lock_records_the_current_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _copy_gate_tree(Path(tmp))
            _append(root / gate.SPEC_PATH, "# reviewed change\n")
            self.assertFalse(gate.check_lock(root)["all_pass"])
            gate.write_lock(root)
            self.assertTrue(gate.check_lock(root)["all_pass"])
            self.assertNotEqual((root / gate.LOCK_NAME).read_bytes(), (ROOT / gate.LOCK_NAME).read_bytes())
            self.assertNotIn(b"\r", (root / gate.LOCK_NAME).read_bytes())


class RuntimePathTests(unittest.TestCase):
    def test_the_hook_path_does_not_load_the_checker_or_the_gate(self):
        code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import decision_router.router; "
                "print(json.dumps(sorted(name for name in sys.modules if name.startswith('decision_router'))))")
        done = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT)],
                              capture_output=True, text=True, timeout=60, check=True)
        loaded = json.loads(done.stdout)
        for name in ("decision_router.spec", "decision_router.gate", "decision_router.certify",
                     "decision_router.evaluate"):
            self.assertNotIn(name, loaded)


_SOURCE_LINK = re.compile(r"\[[^\]]*\]\((https?://[^)\s]+)\)")
_ENTRY_HEADING = re.compile(r"^### \[[^\n]*\]\((https?://[^)\s]+)\)[ \t]*$", re.M)


def _adopted_sources():
    """First link of every references.md row whose role says something was adopted."""
    links = []
    for line in (ROOT / "docs/references.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[1].startswith(("Adopted", "Partial adoption")):
            links.append(_SOURCE_LINK.search(cells[0]).group(1))
    return links


class DeviationDocTests(unittest.TestCase):
    def setUp(self):
        self.text = (ROOT / "docs/deviations.md").read_text(encoding="utf-8")
        self.entries = _ENTRY_HEADING.findall(self.text)

    def test_every_adopted_source_has_exactly_one_entry(self):
        adopted = _adopted_sources()
        self.assertGreaterEqual(len(adopted), 20)
        self.assertEqual(len(adopted), len(set(adopted)))
        self.assertEqual(len(self.entries), len(set(self.entries)))
        self.assertEqual(sorted(set(adopted) - set(self.entries)), [], "adopted rows with no deviation entry")
        self.assertEqual(sorted(set(self.entries) - set(adopted)), [], "deviation entries with no adopted row")

    def test_every_entry_says_where_the_code_differs(self):
        sections = _ENTRY_HEADING.split(self.text)[1:]
        for link, body in zip(sections[0::2], sections[1::2]):
            with self.subTest(source=link):
                self.assertIn("**Differs**", body)

    def test_the_certification_entry_sorts_its_trust_base_and_quotes_the_real_limits(self):
        sections = _ENTRY_HEADING.split(self.text)[1:]
        body = dict(zip(sections[0::2], sections[1::2]))["https://arxiv.org/abs/2407.18370"]
        for part in ("**Trusted.**", "**Checked.**", "**Not trusted.**"):
            self.assertIn(part, body)
        self.assertIn(f"At most {spec.MAX_ROWS:,} records", body)
        self.assertIn(f"at most {spec.MAX_GRID} steps", body)
        # The smallest error-free sample the document names is the one the checker accepts.
        alpha = delta = spec.read_rate("0.1")
        self.assertIn("at least 22 kept judgments", body)
        self.assertTrue(spec.step_passes(22, 0, alpha, delta))
        self.assertFalse(spec.step_passes(21, 0, alpha, delta))

    def test_the_document_says_how_its_source_side_was_read(self):
        self.assertIn("No sentence below is a quotation", self.text)
        self.assertIn("There is no soundness theorem", self.text)


if __name__ == "__main__":
    unittest.main()

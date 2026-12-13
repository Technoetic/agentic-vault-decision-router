"""Sanity facts about decision_router/spec.py.

These pin what the definitions mean, so a certificate cannot hold for a reason
nobody intended. The file is listed in SPEC_LOCK.sha256 with the specification:
weakening a fact here shows up as a change to the lock.
"""

import math
import unittest
from fractions import Fraction

from decision_router import spec


def exact_tail(errors, accepted, alpha):
    """P(Bin(accepted, alpha) <= errors), term by term from the textbook formula."""
    return sum(Fraction(math.comb(accepted, i)) * alpha ** i * (1 - alpha) ** (accepted - i)
               for i in range(errors + 1))


def honest_certificate():
    """150 answers at 0.95 with 4 wrong, 50 answers at 0.6 that are all wrong."""
    rows = [[0.95, True]] * 146 + [[0.95, False]] * 4 + [[0.6, False]] * 50
    certificate = {"spec_version": spec.SPEC_VERSION, "alpha": "0.1", "delta": "0.1",
                   "grid": [0.95, 0.8, 0.6], "threshold": 0.8, "samples": 200, "accepted": 150, "errors": 4}
    return certificate, rows


class RateTests(unittest.TestCase):
    def test_a_rate_is_the_decimal_that_was_written(self):
        self.assertEqual(spec.read_rate("0.1"), Fraction(1, 10))
        self.assertEqual(spec.read_rate("0.050"), Fraction(1, 20))
        self.assertEqual(spec.read_rate("0.00001"), Fraction(1, 100000))
        # The float 0.1 is not one tenth. A certificate never carries a float rate.
        self.assertNotEqual(Fraction(0.1), Fraction(1, 10))

    def test_anything_else_is_not_a_rate(self):
        for text in (0.1, 1, None, True, "", ".", ".5", "5.", "1", "0", "0.0", "1.0", "1.5", "-0.1", "+0.1",
                     "1e-1", "1/10", "0,1", " 0.1", "0.1 ", "0.1\n", "٠.١", "0." + "1" * 60):
            self.assertIsNone(spec.read_rate(text), repr(text))


class TailTests(unittest.TestCase):
    def test_agrees_with_the_textbook_sum_on_every_small_case(self):
        tiny = Fraction(1, 10 ** 30)
        for alpha in (Fraction(1, 10), Fraction(1, 3), Fraction(37, 100), Fraction(999, 1000)):
            for accepted in range(0, 25):
                for errors in range(0, accepted + 1):
                    tail = exact_tail(errors, accepted, alpha)
                    # At the boundary itself, just under it and just over it.
                    for delta in (tail, tail - tiny, tail + tiny, Fraction(1, 10)):
                        if 0 < delta < 1:
                            self.assertEqual(spec.tail_within(errors, accepted, alpha, delta), tail <= delta,
                                             (errors, accepted, alpha, delta))

    def test_a_tie_passes_and_a_hair_above_fails(self):
        half = Fraction(1, 2)
        # P(Bin(3, 1/2) <= 0) is exactly 1/8.
        self.assertTrue(spec.tail_within(0, 3, half, Fraction(1, 8)))
        self.assertFalse(spec.tail_within(0, 3, half, Fraction(1, 8) - Fraction(1, 10 ** 18)))

    def test_zero_errors_needs_enough_answers(self):
        tenth = Fraction(1, 10)
        # With no errors the tail is 0.9 ** n, which first drops to 0.1 at n = 22.
        self.assertFalse(spec.step_passes(21, 0, tenth, tenth))
        self.assertTrue(spec.step_passes(22, 0, tenth, tenth))
        self.assertFalse(spec.step_passes(0, 0, tenth, tenth))

    def test_more_errors_never_help_and_all_wrong_never_passes(self):
        tenth = Fraction(1, 10)
        passed = [spec.step_passes(200, errors, tenth, tenth) for errors in range(0, 201)]
        self.assertTrue(passed[0])
        self.assertFalse(passed[200])
        self.assertEqual(passed, sorted(passed, reverse=True))
        # Passing implies the observed error rate is below alpha.
        self.assertTrue(all(errors < 200 * tenth for errors, ok in enumerate(passed) if ok))

    def test_a_large_sample_is_decided_without_rounding(self):
        # 20000 answers at alpha 0.1: 1900 errors pass and 1950 do not.
        tenth = Fraction(1, 10)
        self.assertTrue(spec.step_passes(20000, 1900, tenth, tenth))
        self.assertFalse(spec.step_passes(20000, 1950, tenth, tenth))


class CertificateTests(unittest.TestCase):
    def test_an_honest_certificate_holds(self):
        certificate, rows = honest_certificate()
        self.assertEqual(spec.check_certificate(certificate, rows),
                         {"holds": True, "reason": None, "failed_step": None})
        self.assertEqual(spec.counts_at(rows, 0.8), (150, 4))
        self.assertEqual(spec.counts_at(rows, 0.6), (200, 54))

    def test_a_more_cautious_threshold_also_holds(self):
        # Stopping earlier than the search could have is valid. Being the lowest threshold is not part of the claim.
        certificate, rows = honest_certificate()
        certificate.update(threshold=0.95)
        self.assertTrue(spec.check_certificate(certificate, rows)["holds"])

    def test_every_overclaim_is_rejected(self):
        certificate, rows = honest_certificate()
        cases = {
            "step_fails": [dict(certificate, threshold=0.6, accepted=200, errors=54),
                           dict(certificate, alpha="0.01"), dict(certificate, delta="0.000001")],
            "counts_differ": [dict(certificate, errors=3), dict(certificate, accepted=151),
                              dict(certificate, samples=199)],
            "threshold_not_in_grid": [dict(certificate, threshold=0.7)],
            "unknown_spec_version": [dict(certificate, spec_version=spec.SPEC_VERSION + 1),
                                     {key: value for key, value in certificate.items() if key != "spec_version"}],
            "malformed_certificate": [dict(certificate, alpha=0.1), dict(certificate, delta="0.5"),
                                      dict(certificate, grid=[0.6, 0.8, 0.95]), dict(certificate, grid=[0.8, 0.8]),
                                      dict(certificate, grid=[]), dict(certificate, grid=[0.8, 0.0]),
                                      dict(certificate, grid=[0.5] * (spec.MAX_GRID + 1)),
                                      dict(certificate, threshold="0.8"), dict(certificate, errors=-1),
                                      dict(certificate, accepted=True), dict(certificate, samples=200.0)],
        }
        for reason, certificates in cases.items():
            for changed in certificates:
                verdict = spec.check_certificate(changed, rows)
                self.assertFalse(verdict["holds"], changed)
                self.assertEqual(verdict["reason"], reason, changed)

    def test_the_rows_decide_not_the_certificate(self):
        certificate, rows = honest_certificate()
        # One more wrong answer among the accepted ones: the stated counts no longer match.
        worse = [[0.95, False]] + rows[1:]
        self.assertEqual(spec.check_certificate(certificate, worse)["reason"], "counts_differ")
        # Enough wrong answers and the top step itself fails.
        bad = [[0.95, False]] * 150 + rows[150:]
        verdict = spec.check_certificate(dict(certificate, errors=150), bad)
        self.assertEqual((verdict["reason"], verdict["failed_step"]), ("step_fails", 0.95))
        # A step that fails above the threshold cannot be skipped.
        top_heavy = [[0.99, False]] * 30 + rows
        skipped = dict(certificate, grid=[0.99, 0.95, 0.8, 0.6], samples=230, accepted=180, errors=34)
        self.assertEqual(spec.check_certificate(skipped, top_heavy)["failed_step"], 0.99)

    def test_bad_input_is_rejected_without_an_exception(self):
        certificate, rows = honest_certificate()
        for broken in (None, "rows", {}, [[0.9]], [[0.9, True, 1]], [["0.9", True]], [[0.9, "yes"]],
                       [[0.9, 2]], [[1.5, True]], [[-0.1, True]], [[float("nan"), True]], [[True, True]],
                       [[0.9, True]] * (spec.MAX_ROWS + 1)):
            self.assertEqual(spec.check_certificate(certificate, broken)["reason"], "malformed_rows", broken)
        for broken in (None, [], "certificate", 1):
            self.assertEqual(spec.check_certificate(broken, rows)["reason"], "unknown_spec_version")
        # No rows at all is well formed, and certifies nothing.
        self.assertEqual(spec.check_certificate(certificate, [])["reason"], "step_fails")

    def test_labels_may_be_written_as_one_and_zero(self):
        certificate, rows = honest_certificate()
        as_numbers = [(score, int(correct)) for score, correct in rows]
        self.assertTrue(spec.check_certificate(certificate, as_numbers)["holds"])


if __name__ == "__main__":
    unittest.main()

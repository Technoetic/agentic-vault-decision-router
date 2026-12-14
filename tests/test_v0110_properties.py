"""Seeded property and metamorphic tests of the search, the checker and the pipeline that joins them.

Standard library only, after the pattern of property-based testing (Hypothesis,
doi:10.21105/joss.01891) and metamorphic testing (doi:10.1145/3143561): each
property is checked on seeded random record sets, and a failure is shrunk to a
small record set before it is reported. The seeds are fixed, so a run is
reproducible and takes seconds.
"""

import math
import random
import unittest
from fractions import Fraction

from decision_router import calibration, certify, spec
from decision_router.providers import JEV

GRID = (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)
ALPHA = DELTA = 0.1
# A fixed protocol keeps the pipeline from reading a settings file.
PROTOCOL = {"model": None, "question_templates_sha256": "0" * 64, "calibration_profile_sha256": None}
SEEDS = tuple(range(24))


def labelled_rows(rng: random.Random, count=None) -> list:
    """Scores in [0, 1], a quarter of them exactly on a grid value, wrong more often when lower.

    How often answers are wrong varies by seed, so some record sets certify the
    whole grid, some part of it and some nothing.
    """
    quality = rng.choice((0.02, 0.1, 0.3, 0.6, 1.2))
    rows = []
    for _ in range(rng.randint(40, 320) if count is None else count):
        if rng.random() < 0.25:
            score = rng.choice(GRID)
        else:
            score = rng.choice((0.0, 1.0)) if rng.random() < 0.02 else round(1.0 - 0.7 * rng.random() ** 2, 3)
        wrong = rng.random() < quality * (1.0 - score) ** 1.2
        rows.append([score, int(not wrong) if rng.random() < 0.1 else not wrong])
    return rows


def pipeline(rows, alpha=ALPHA, delta=DELTA, grid=GRID) -> dict:
    """The float search followed by the exact checker, as `certify` runs them."""
    return certify.checked(calibration.certify_threshold(rows, alpha=alpha, delta=delta, grid=grid),
                           rows, grid, PROTOCOL)


def candidate(rows, step, alpha="0.1", delta="0.1", grid=GRID) -> dict:
    """A certificate stating `step` with the counts the rows give, valid or not."""
    accepted, errors = spec.counts_at(rows, step)
    return {"spec_version": spec.SPEC_VERSION, "alpha": alpha, "delta": delta, "grid": list(grid),
            "threshold": step, "samples": len(rows), "accepted": accepted, "errors": errors}


def shrink(rows, still_fails) -> list:
    """A short sublist of `rows` on which `still_fails` stays true, found by deleting chunks.

    A simplified delta debugging: chunks of half the list are deleted first, then
    smaller ones, down to single rows. The order of the rows is kept.
    """
    rows = list(rows)
    chunk = max(1, len(rows) // 2)
    while chunk >= 1:
        index, removed = 0, False
        while index < len(rows):
            trial = rows[:index] + rows[index + chunk:]
            if still_fails(trial):
                rows, removed = trial, True
            else:
                index += chunk
        if not removed:
            chunk //= 2
    return rows


class PropertyCase(unittest.TestCase):
    def holds(self, seed, rows, failure):
        """`failure(rows)` returns None when the property holds, otherwise what went wrong."""
        problem = failure(rows)
        if problem is not None:
            smallest = shrink(rows, lambda trial: failure(trial) is not None)
            shown = repr(smallest[:40]) + (" ..." if len(smallest) > 40 else "")
            self.fail(f"seed {seed}: {problem}. Shrunk to {len(smallest)} rows: {shown} ({failure(smallest)})")


class ShrinkTests(unittest.TestCase):
    def test_shrink_finds_a_smallest_failing_sublist(self):
        rng = random.Random(5)
        rows = [[round(rng.uniform(0, 1), 3), rng.random() < 0.8] for _ in range(200)]

        def two_high_errors(trial):
            return sum(1 for score, correct in trial if score >= 0.9 and not correct) >= 2

        self.assertTrue(two_high_errors(rows))
        smallest = shrink(rows, two_high_errors)
        self.assertEqual(len(smallest), 2)
        self.assertTrue(two_high_errors(smallest))
        positions = [rows.index(row) for row in smallest]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(shrink(rows, lambda trial: True), [])
        self.assertEqual(shrink(rows, lambda trial: len(trial) == len(rows)), rows)


class GeneratorTests(unittest.TestCase):
    def test_the_seeds_reach_every_kind_of_outcome(self):
        outcomes = set()
        for seed in SEEDS:
            result = pipeline(labelled_rows(random.Random(seed)))
            if not result["certified"]:
                outcomes.add("nothing")
            elif result["certificate"]["stopped_at"] == certify.GRID_EXHAUSTED:
                outcomes.add("whole grid")
            else:
                outcomes.add("part of the grid")
        self.assertEqual(outcomes, {"nothing", "whole grid", "part of the grid"})

    def test_search_and_checker_agree_where_the_walk_stops(self):
        for seed in SEEDS:
            result = pipeline(labelled_rows(random.Random(seed)))
            self.assertIn(result["checker"]["verdict"], ("accepted", "nothing_to_check"), seed)
            self.assertIn(result["checker"]["stopped_at"]["verdict"], ("fails", certify.GRID_EXHAUSTED), seed)
            self.assertNotIn("discrepancy", result["checker"], seed)


class AddARecordTests(PropertyCase):
    """On the pipeline: one more correct answer never raises the threshold, one more wrong answer never lowers it."""

    def test_a_correct_record_keeps_or_lowers_the_threshold_and_retires_the_old_certificate(self):
        certified = 0
        for seed in SEEDS:
            rng = random.Random(seed)
            rows = labelled_rows(rng)
            extra = [round(rng.uniform(0.0, 1.0), 3), True]

            def failure(trial, extra=extra):
                before, after = pipeline(trial), pipeline(trial + [extra])
                if before["checker"]["verdict"] != "accepted":
                    return None
                if after["checker"]["verdict"] != "accepted" or after["threshold"] > before["threshold"]:
                    return f"threshold {before['threshold']} became {after['threshold']} after adding {extra}"
                # The old certificate states the old sample size, so the exact checker rightly refuses it.
                fixed = spec.check_certificate(before["certificate"], trial + [extra])
                if fixed != {"holds": False, "reason": "counts_differ", "failed_step": before["threshold"]}:
                    return f"the old certificate gave {fixed}"
                return None

            certified += pipeline(rows)["certified"]
            self.holds(seed, rows, failure)
        self.assertGreaterEqual(certified, 12)

    def test_a_wrong_record_never_helps(self):
        for seed in SEEDS:
            rng = random.Random(seed)
            rows = labelled_rows(rng)
            extra = [rng.choice(GRID + (round(rng.uniform(0.0, 1.0), 3),)), False]

            def failure(trial, extra=extra):
                before, after = pipeline(trial), pipeline(trial + [extra])
                if not after["certified"]:
                    return None
                if not before["certified"] or after["threshold"] < before["threshold"]:
                    return f"threshold {before['threshold']} became {after['threshold']} after adding {extra}"
                return None

            self.holds(seed, rows, failure)


class InvarianceTests(PropertyCase):
    """Metamorphic relations: the order of the records and the scale of the scores do not matter."""

    def test_reordering_the_records_changes_nothing(self):
        for seed in SEEDS:
            rng = random.Random(seed)
            rows = labelled_rows(rng)
            order = list(range(len(rows)))
            rng.shuffle(order)

            def failure(trial, order=order):
                shuffled = [trial[index] for index in order if index < len(trial)]
                if pipeline(shuffled) != pipeline(trial):
                    return "the pipeline result changed"
                for step in GRID:
                    certificate = candidate(trial, step)
                    if spec.check_certificate(certificate, shuffled) != spec.check_certificate(certificate, trial):
                        return f"the checker's verdict at {step} changed"
                return None

            self.holds(seed, rows, failure)

    def test_an_order_preserving_map_of_scores_and_grid_maps_the_threshold(self):
        def square(value):
            return value * value

        mapped_grid = tuple(square(step) for step in GRID)
        same_fields = ("certified", "samples", "accepted", "errors", "coverage", "upper_bound", "tested",
                       "stopped_with", "reason")
        for seed in SEEDS:
            rows = labelled_rows(random.Random(seed))

            def failure(trial):
                mapped = [[square(score), correct] for score, correct in trial]
                before, after = pipeline(trial), pipeline(mapped, grid=mapped_grid)
                if any(before[key] != after[key] for key in same_fields):
                    return "a count changed"
                for key in ("threshold", "stopped_at"):
                    if (None if before[key] is None else square(before[key])) != after[key]:
                        return f"{key} {before[key]} did not map to {after[key]}"
                if before["checker"]["verdict"] != after["checker"]["verdict"]:
                    return "the checker's verdict changed"
                for step, image in zip(GRID, mapped_grid):
                    first = spec.check_certificate(candidate(trial, step), trial)
                    second = spec.check_certificate(candidate(mapped, image, grid=mapped_grid), mapped)
                    if (first["holds"], first["reason"]) != (second["holds"], second["reason"]):
                        return f"the checker's verdict at {step} changed"
                return None

            self.holds(seed, rows, failure)


class MonotoneTests(PropertyCase):
    """Raising alpha or delta never turns acceptance into rejection; records below the grid change nothing."""

    def test_raising_alpha_or_delta_keeps_every_accepted_certificate(self):
        # Each pair raises alpha, delta or both from the pair before it.
        raised = [("0.1", "0.1"), ("0.11", "0.1"), ("0.11", "0.2"), ("0.2", "0.3"), ("0.5", "0.49")]
        for seed in SEEDS:
            rows = labelled_rows(random.Random(seed))

            def failure(trial):
                for step in GRID:
                    held = False
                    for alpha, delta in raised:
                        holds = spec.check_certificate(candidate(trial, step, alpha, delta), trial)["holds"]
                        if held and not holds:
                            return f"accepted at a lower alpha or delta, refused at {alpha}, {delta} (step {step})"
                        held = held or holds
                return None

            self.holds(seed, rows, failure)

    def test_raising_alpha_or_delta_never_raises_the_certified_threshold(self):
        for seed in SEEDS:
            rows = labelled_rows(random.Random(seed))

            def failure(trial):
                before = pipeline(trial)
                if not before["certified"]:
                    return None
                for alpha, delta in ((0.15, 0.1), (0.1, 0.3), (0.3, 0.45)):
                    after = pipeline(trial, alpha=alpha, delta=delta)
                    if not after["certified"] or after["threshold"] > before["threshold"]:
                        return f"threshold {before['threshold']} became {after['threshold']} at {alpha}, {delta}"
                return None

            self.holds(seed, rows, failure)

    def test_records_below_the_lowest_step_keep_the_verdict(self):
        for seed in SEEDS:
            rng = random.Random(seed)
            rows = labelled_rows(rng)
            below = [[round(rng.uniform(0.0, 0.499), 3), rng.random() < 0.5] for _ in range(rng.randint(1, 60))]

            def failure(trial, below=below):
                before, after = pipeline(trial), pipeline(trial + below)
                for key in before:
                    if key not in ("samples", "coverage", "certificate", "checker") and before[key] != after[key]:
                        return f"{key} changed"
                if after["samples"] != before["samples"] + len(below):
                    return "samples were not counted"
                if before["checker"] != after["checker"]:
                    return "the checker's report changed"
                if before["certified"]:
                    if after["certificate"] != dict(before["certificate"], samples=after["samples"]):
                        return "the certificate changed beyond its sample size"
                    if not spec.check_certificate(after["certificate"], trial + below)["holds"]:
                        return "the certificate stopped holding"
                return None

            self.holds(seed, rows, failure)


def direct_tail(errors, accepted, alpha):
    """P(Bin(accepted, alpha) <= errors) as a sum of Fractions, term by term."""
    return sum(Fraction(math.comb(accepted, i)) * alpha ** i * (1 - alpha) ** (accepted - i)
               for i in range(errors + 1))


class ExactTailTests(unittest.TestCase):
    """The specification's integer recurrence against a direct sum, for counts up to its row limit."""

    def assert_agrees(self, errors, accepted, alpha, tail):
        tiny = tail / 10 ** 40
        for delta, expected in ((tail, True), (tail - tiny, False), (tail + tiny, True),
                                (Fraction(1, 10), tail <= Fraction(1, 10))):
            self.assertEqual(spec.tail_within(errors, accepted, alpha, delta), expected, (errors, accepted, alpha))

    def test_large_counts_agree_with_a_direct_fraction_sum(self):
        rng = random.Random(81)
        for _ in range(4):
            alpha = rng.choice((Fraction(1, 10), Fraction(1, 20), Fraction(3, 100), Fraction(1, 4)))
            accepted = rng.randint(1000, 2500)
            # Where the tail crosses one tenth, and its two neighbours.
            total, errors = Fraction(0), -1
            while total <= Fraction(1, 10):
                errors += 1
                total += Fraction(math.comb(accepted, errors)) * alpha ** errors * (1 - alpha) ** (accepted - errors)
            for k in (errors - 1, errors, errors + 1):
                self.assert_agrees(k, accepted, alpha, direct_tail(k, accepted, alpha))

    def test_the_largest_sample_the_checker_reads_agrees_with_a_direct_sum(self):
        accepted, alpha = spec.MAX_ROWS, Fraction(1, 100)
        p, q = alpha.numerator, alpha.denominator
        # Integer form of the direct sum, with the common factor (q - p) ** (accepted - 230) taken out.
        common = (q - p) ** (accepted - 230)
        scale = q ** accepted
        partial, crossed = 0, None
        for i in range(231):
            partial += math.comb(accepted, i) * p ** i * (q - p) ** (230 - i)
            if crossed is None and partial * common * 10 > scale:
                crossed = i
        self.assertIsNotNone(crossed)
        for k in (crossed - 1, crossed):
            numerator = sum(math.comb(accepted, i) * p ** i * (q - p) ** (230 - i) for i in range(k + 1))
            self.assert_agrees(k, accepted, alpha, Fraction(numerator * common, scale))


class TieTests(unittest.TestCase):
    """C076: a score equal to a threshold is accepted by the router, counted by the search and by the checker."""

    def test_every_default_grid_value_is_a_tie_everyone_resolves_the_same_way(self):
        for step in calibration.DEFAULT_CERTIFY_GRID:
            below = math.nextafter(step, 0.0)
            for setting in ({"threshold": step}, {"escalation_thresholds": {JEV: step}}):
                cal = calibration.load_config({"calibration": setting})
                for score, accepted in ((step, True), (below, False)):
                    answer = {"type": "choice", "choice": "write", "confidence": score}
                    self.assertEqual(calibration.should_escalate(answer, model=JEV, cal=cal), not accepted, step)
            for score, count in ((step, 30), (below, 0)):
                found = calibration.certify_threshold([[score, True]] * 30, alpha=ALPHA, delta=DELTA, grid=(step,))
                counted = found["accepted"] if found["certified"] else found["stopped_with"]["accepted"]
                self.assertEqual(counted, count, step)
                self.assertEqual(spec.counts_at([[score, True]] * 30, step), (count, 0), step)

    def test_a_noul_strength_written_below_a_grid_value_is_below_it_everywhere(self):
        # 1 - 0.07 is 0.9299999999999999 in binary floating point, so a 0.07 "no" stays under 0.93.
        answer = {"type": "noul", "noul": 0.07}
        score = calibration.strength(answer)
        self.assertEqual(score, 0.9299999999999999)
        cal = calibration.load_config({"calibration": {"escalation_thresholds": {JEV: 0.93}}})
        self.assertTrue(calibration.should_escalate(answer, model=JEV, cal=cal))
        self.assertEqual(spec.counts_at([[score, True]], 0.93), (0, 0))
        found = calibration.certify_threshold([[score, True]] * 30, alpha=ALPHA, delta=DELTA, grid=(0.93,))
        self.assertEqual(found["stopped_with"], {"accepted": 0, "errors": 0})


if __name__ == "__main__":
    unittest.main()

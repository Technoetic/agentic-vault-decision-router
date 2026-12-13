"""What "certified" means for an acceptance threshold.

Read this file before trusting a certificate printed by
`python -B -m decision_router.certify`. It is the whole definition. It is kept
small, uses nothing from the rest of this package, and its SHA-256 is recorded
in SPEC_LOCK.sha256, so a change to it is visible as a change to that file.

`decision_router.calibration.certify_threshold` searches for a threshold with
floating-point arithmetic. Nothing it reports is taken on trust. Its result
counts as a certificate only when `check_certificate` below accepts it against
the labelled rows themselves.

The claim
---------
`rows` are (score, correct) for answers of the first model, where `score` is
the number the router compares with its threshold. A certificate names `alpha`,
`delta`, a strictly descending `grid` of thresholds and one `threshold` from
that grid. It claims that every grid step from the top down to `threshold`
passes this test:

    accepted > 0  and  P(Bin(accepted, alpha) <= errors) <= delta

`accepted` counts the rows with score >= step, and `errors` counts the wrong
ones among them. The certificate also states `samples`, `accepted` and `errors`
at `threshold`, and they must equal what the rows give.

What follows, and what the checker cannot see
---------------------------------------------
Suppose the rows are independent draws of the inputs the router will see, the
labels are right, and the grid was fixed before the labels were looked at.
Then with probability at least 1 - delta over the draw of the rows, answers
scored at or above `threshold` are wrong at a rate of at most `alpha`
(fixed-sequence testing, as in Trust or Escalate, arXiv:2407.18370). The
checker verifies counts and arithmetic. It cannot verify those three
assumptions, and it does not claim that `threshold` is the lowest one that
could have been certified.

Arithmetic
----------
`alpha` and `delta` are plain decimal strings such as "0.1" and are read as
exact fractions. The test is decided with integers. Scores and thresholds are
only ever compared, with the same >= the router applies at run time. This file
contains no fractional literal and no true division.
"""

from fractions import Fraction

SPEC_VERSION = 1
MAX_ROWS = 20000
MAX_GRID = 200
DIGITS = "0123456789"


def read_rate(text):
    """Read "0.1" as the fraction 1/10. Return None unless it is a plain decimal strictly between 0 and 1."""
    if type(text) is not str or len(text) > 40:
        return None
    whole, dot, tail = text.partition(".")
    if not whole or not dot or not tail or any(ch not in DIGITS for ch in whole + tail):
        return None
    value = Fraction(int(whole + tail), 10 ** len(tail))
    return value if 0 < value < 1 else None


def tail_within(errors, accepted, alpha, delta):
    """Decide exactly whether P(Bin(accepted, alpha) <= errors) <= delta.

    With alpha = p/q the probability is
    sum over i <= errors of C(accepted, i) * p**i * (q-p)**(accepted-i), divided by q**accepted.
    Every term shares the factor (q-p)**(accepted-errors), which is multiplied in once at the end.
    Needs 0 <= errors <= accepted.
    """
    p, q = alpha.numerator, alpha.denominator
    term = (q - p) ** errors
    total = term
    for i in range(errors):
        # The next term from this one. The integer division is exact: C(n, i) * (n - i)
        # is a multiple of i + 1, and the term still holds a factor q - p while i < errors.
        term = term * (accepted - i) * p // ((i + 1) * (q - p))
        total += term
    return total * (q - p) ** (accepted - errors) * delta.denominator <= delta.numerator * q ** accepted


def step_passes(accepted, errors, alpha, delta):
    """The test one grid step must pass."""
    return accepted > 0 and tail_within(errors, accepted, alpha, delta)


def counts_at(rows, step):
    """(accepted, errors) among the rows scored at or above `step`."""
    accepted = errors = 0
    for score, correct in rows:
        if score >= step:
            accepted += 1
            if not correct:
                errors += 1
    return accepted, errors


def _is_number(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _is_count(value):
    return type(value) is int and value >= 0


def _rows_ok(rows):
    if type(rows) not in (list, tuple) or len(rows) > MAX_ROWS:
        return False
    for row in rows:
        if type(row) not in (list, tuple) or len(row) != 2 or not _is_number(row[0]):
            return False
        if type(row[1]) is not bool and (type(row[1]) is not int or row[1] not in (0, 1)):
            return False
    return True


def _grid_ok(grid):
    if type(grid) not in (list, tuple) or not 1 <= len(grid) <= MAX_GRID:
        return False
    if any(not _is_number(step) or step <= 0 for step in grid):
        return False
    return all(grid[i] > grid[i + 1] for i in range(len(grid) - 1))


def check_certificate(certificate, rows):
    """Check a certificate against the labelled rows. Never raises on bad input.

    Returns {"holds": True, "reason": None, "failed_step": None} when the claim
    above is true for these rows, and otherwise "holds": False with the reason.
    """
    def verdict(reason=None, step=None):
        return {"holds": reason is None, "reason": reason, "failed_step": step}

    if type(certificate) is not dict or certificate.get("spec_version") != SPEC_VERSION:
        return verdict("unknown_spec_version")
    alpha = read_rate(certificate.get("alpha"))
    delta = read_rate(certificate.get("delta"))
    grid = certificate.get("grid")
    threshold = certificate.get("threshold")
    # delta below one half matches what the search accepts. The claim needs no more than 0 < delta < 1.
    if alpha is None or delta is None or delta * 2 >= 1 or not _grid_ok(grid) or not _is_number(threshold):
        return verdict("malformed_certificate")
    if not all(_is_count(certificate.get(key)) for key in ("samples", "accepted", "errors")):
        return verdict("malformed_certificate")
    if not _rows_ok(rows):
        return verdict("malformed_rows")
    if threshold not in grid:
        return verdict("threshold_not_in_grid")
    for step in grid:
        accepted, errors = counts_at(rows, step)
        if not step_passes(accepted, errors, alpha, delta):
            return verdict("step_fails", step)
        if step == threshold:
            break
    stated = (certificate["samples"], certificate["accepted"], certificate["errors"])
    if stated != (len(rows), accepted, errors):
        return verdict("counts_differ", threshold)
    return verdict()

"""Certify an escalation threshold from locally labelled answers. Reads local files, sends nothing.

The search for a threshold (`calibration.certify_threshold`) uses floating-point
arithmetic and is not trusted. Its result is printed as certified only after the
exact checker in `decision_router/spec.py` accepts it against the same rows.
`--check` runs that checker alone on a certificate printed earlier.
"""

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

from . import calibration, spec
from .providers import GEMINI, JEV, WIZ

MAX_INPUT_BYTES = 4 * 1024 * 1024
CERTIFICATE_KEYS = ("spec_version", "spec_sha256", "alpha", "delta", "grid", "threshold",
                    "samples", "accepted", "errors")


def _load_json(path: Path):
    with path.open("rb") as fp:
        data = fp.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("input file is too large")
    return json.loads(data.decode("utf-8-sig"))


def _load_pairs(path: Path):
    rows = _load_json(path)
    if not isinstance(rows, list):
        raise ValueError("input must be a JSON list")
    pairs = []
    for row in rows:
        if isinstance(row, dict) and set(row) == {"score", "correct"}:
            row = [row["score"], row["correct"]]
        pairs.append(row)
    return pairs


def _grid(top, bottom, step):
    if top is None and bottom is None and step is None:
        return None
    top = 0.99 if top is None else top
    bottom = 0.5 if bottom is None else bottom
    step = 0.01 if step is None else step
    if not (0.0 < bottom <= top <= 1.0) or not 0.001 <= step <= 0.5:
        raise ValueError("invalid grid options")
    values = []
    index = 0
    while True:
        value = round(top - index * step, 6)
        if value < bottom - 1e-9:
            break
        values.append(value)
        index += 1
        if len(values) > calibration.MAX_CERTIFY_GRID:
            raise ValueError("grid has too many steps")
    return tuple(values)


def spec_sha256() -> str:
    """Digest of the specification file this process loaded, so a certificate names what checked it."""
    return hashlib.sha256(Path(spec.__file__).read_bytes()).hexdigest()


def plain_decimal(value: float) -> str:
    """Write a rate as the shortest plain decimal that names the float: 0.1 becomes "0.1"."""
    text = format(Decimal(repr(float(value))), "f")
    return text if "." in text else text + ".0"


def certificate_for(result: dict, grid=None) -> dict:
    """Restate a certified search result as the claim `spec.check_certificate` decides."""
    sequence = calibration.DEFAULT_CERTIFY_GRID if grid is None else grid
    return {
        "spec_version": spec.SPEC_VERSION, "spec_sha256": spec_sha256(),
        "alpha": plain_decimal(result["alpha"]), "delta": plain_decimal(result["delta"]),
        "grid": list(sequence), "threshold": result["threshold"],
        "samples": result["samples"], "accepted": result["accepted"], "errors": result["errors"],
    }


def checked(result: dict, pairs, grid=None) -> dict:
    """Run the exact checker on a search result and fail closed when it does not accept.

    A result that was not certified has nothing to check. A certified result the
    checker rejects is reported as not certified, with the search's claim kept
    under `search_claimed` for diagnosis and no threshold to apply.
    """
    result = dict(result)
    checker = {"spec_version": spec.SPEC_VERSION, "spec_sha256": spec_sha256(),
               "verdict": "nothing_to_check", "reason": None}
    if result["certified"]:
        certificate = certificate_for(result, grid)
        verdict = spec.check_certificate(certificate, pairs)
        if verdict["holds"]:
            checker["verdict"] = "accepted"
            result["certificate"] = certificate
        else:
            checker.update(verdict="rejected", reason=verdict["reason"], failed_step=verdict["failed_step"])
            result["search_claimed"] = {key: result[key] for key in
                                        ("threshold", "accepted", "errors", "coverage", "upper_bound")}
            result.update(certified=False, threshold=None, accepted=0, errors=0, coverage=0.0,
                          upper_bound=None, reason="checker_rejected")
    result["checker"] = checker
    return result


def _check(pairs_path: Path, certificate_path: Path) -> int:
    document = _load_json(certificate_path)
    if isinstance(document, dict) and isinstance(document.get("certificate"), dict):
        document = document["certificate"]
    verdict = spec.check_certificate(document, _load_pairs(pairs_path))
    digest = spec_sha256()
    issued = document.get("spec_sha256") if isinstance(document, dict) else None
    verdict.update(
        spec_version=spec.SPEC_VERSION, spec_sha256=digest, issued_under_this_spec=issued == digest,
        note="Checks the counts and the exact binomial test against these rows. It cannot check that the rows "
             "were drawn like the inputs the router sees, that their labels are right, or that the thresholds "
             "to try were fixed before the labels were seen.")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    return 0 if verdict["holds"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", help="JSON list of [score, correct] or {\"score\", \"correct\"} rows "
                                      "for the first model, labelled independently of the router.")
    parser.add_argument("--alpha", type=float,
                        help="Largest tolerated error rate among answers accepted without review (default 0.1).")
    parser.add_argument("--delta", type=float,
                        help="Chance that the statement fails for this sample (default 0.1, must be below 0.5).")
    parser.add_argument("--model", choices=(JEV, WIZ, GEMINI),
                        help="Write the result as a per-model threshold for this model.")
    parser.add_argument("--top", type=float, help="Highest threshold tried (default 0.99).")
    parser.add_argument("--bottom", type=float, help="Lowest threshold tried (default 0.5).")
    parser.add_argument("--step", type=float, help="Distance between tried thresholds (default 0.01).")
    parser.add_argument("--check", metavar="CERTIFICATE",
                        help="Check a certificate printed earlier (the whole output or its \"certificate\" "
                             "object) against the rows, with the exact checker only. Exit status 0 when it "
                             "holds, 1 when it does not. Takes no other option.")
    args = parser.parse_args(argv)
    try:
        if args.check is not None:
            if any(value is not None for value in
                   (args.alpha, args.delta, args.model, args.top, args.bottom, args.step)):
                raise ValueError("--check takes only the rows file and the certificate")
            return _check(Path(args.pairs), Path(args.check))
        pairs = _load_pairs(Path(args.pairs))
        grid = _grid(args.top, args.bottom, args.step)
        result = calibration.certify_threshold(
            pairs, alpha=0.1 if args.alpha is None else args.alpha,
            delta=0.1 if args.delta is None else args.delta, grid=grid)
        result = checked(result, pairs, grid)
    except (OSError, ValueError, RecursionError) as error:
        print(json.dumps({"error": str(error) or type(error).__name__}, ensure_ascii=False))
        return 2
    if result["certified"]:
        setting = ({"escalation_thresholds": {args.model: result["threshold"]}} if args.model
                   else {"threshold": result["threshold"]})
        result["apply"] = {"calibration": setting}
    result["note"] = ("Holds only for inputs drawn like this sample, with the thresholds to try fixed before "
                      "the labels were seen. Certify again after a model, prompt or calibration profile change.")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

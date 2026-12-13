"""Certify an escalation threshold from locally labelled answers. Reads one file, sends nothing."""

import argparse
import json
from pathlib import Path

from . import calibration
from .providers import GEMINI, JEV, WIZ

MAX_INPUT_BYTES = 4 * 1024 * 1024


def _load_pairs(path: Path):
    with path.open("rb") as fp:
        data = fp.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("input file is too large")
    rows = json.loads(data.decode("utf-8-sig"))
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("pairs", help="JSON list of [score, correct] or {\"score\", \"correct\"} rows "
                                      "for the first model, labelled independently of the router.")
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Largest tolerated error rate among answers accepted without review (default 0.1).")
    parser.add_argument("--delta", type=float, default=0.1,
                        help="Chance that the statement fails for this sample (default 0.1, must be below 0.5).")
    parser.add_argument("--model", choices=(JEV, WIZ, GEMINI),
                        help="Write the result as a per-model threshold for this model.")
    parser.add_argument("--top", type=float, help="Highest threshold tried (default 0.99).")
    parser.add_argument("--bottom", type=float, help="Lowest threshold tried (default 0.5).")
    parser.add_argument("--step", type=float, help="Distance between tried thresholds (default 0.01).")
    args = parser.parse_args(argv)
    try:
        pairs = _load_pairs(Path(args.pairs))
        result = calibration.certify_threshold(
            pairs, alpha=args.alpha, delta=args.delta, grid=_grid(args.top, args.bottom, args.step))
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

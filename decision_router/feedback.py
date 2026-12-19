"""Submit an independently checked label for an opt-in bandit decision."""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    # Also support an absolute script path under Python's isolated mode.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from decision_router.bandit import Bandit, MAX_PENDING, RECEIPT_TTL
else:
    from .bandit import Bandit, MAX_PENDING, RECEIPT_TTL


class _FeedbackParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes unexpected arguments, including misplaced IDs.
        super().error("provide a receipt followed by correct, incorrect, infra-error or policy-error")


def main(argv=None) -> int:
    parser = _FeedbackParser(
        description="Record your independent check of the first model's decision. "
                    "Skip feedback when you cannot verify it. No API key or network is used.",
        epilog=f"Use the same local router state as the hook. Receipts expire after "
               f"{RECEIPT_TTL // 86400} days or when displaced by {MAX_PENDING} newer pending receipts. "
               "infra-error consumes the receipt without training (an infrastructure failure such as a "
               "network error or a timeout before sending); policy-error trains reward 0 (a timeout after "
               "sending, a malformed reply, or another policy failure).",
        allow_abbrev=False,
    )
    parser.add_argument("receipt", metavar="RECEIPT", help="32 lowercase hex characters from [feedback: ...]")
    parser.add_argument("label", choices=("correct", "incorrect", "infra-error", "policy-error"),
                        help="your verdict on the first decision")
    args = parser.parse_args(argv)
    if args.label == "infra-error":
        accepted = Bandit().submit_feedback(args.receipt, failure_kind="infra")
    elif args.label == "policy-error":
        accepted = Bandit().submit_feedback(args.receipt, correct=False, failure_kind="policy")
    else:
        accepted = Bandit().submit_feedback(args.receipt, correct=args.label == "correct")
    if not accepted:
        print("Feedback was not recorded. Check the local state and the receipt. "
              "It may be invalid, expired or already used.", file=sys.stderr)
        return 1
    if args.label == "infra-error":
        print("Feedback recorded. Excluded from training (infra error).")
    else:
        print("Feedback recorded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

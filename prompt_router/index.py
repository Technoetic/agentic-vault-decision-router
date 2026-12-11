"""Warm the user-selected tool catalog (including TDWA examples) before interactive use."""

import sys
import time

from . import catalog
from .providers import Client, DIMENSIONS, ProviderError


def main():
    try:
        records, examples = catalog.entries_with_examples(catalog.config())
        with Client(time.monotonic() + 60, keep_alive=True) as client:
            catalog.document_vectors(client, records, DIMENSIONS, examples=examples)
        print(f"Catalog processed: {len(records)} definitions.")
        return 0
    except ProviderError as error:
        print(f"Indexing failed: {error.code} ({error.stage}).", file=sys.stderr)
    except (OSError, ValueError, RecursionError):
        print("Indexing failed: invalid local configuration.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

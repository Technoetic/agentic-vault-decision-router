"""Warm the user-selected tool catalog before interactive use."""

import sys
import time

from . import catalog
from .providers import Client, DIMENSIONS, ProviderError


def main():
    try:
        records = catalog.entries(catalog.config())
        catalog.document_vectors(Client(time.monotonic() + 60), records, DIMENSIONS)
        print(f"Catalog processed: {len(records)} definitions.")
        return 0
    except ProviderError as error:
        print(f"Indexing failed: {error.code} ({error.stage}).", file=sys.stderr)
    except (OSError, ValueError, RecursionError):
        print("Indexing failed: invalid local configuration.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

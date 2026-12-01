"""Measure frozen CPU inference boundaries without changing model selection."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from crf.timing_comparison import benchmark


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--confidence",
        action="store_true",
        help="Include CRF selected-tag marginals and Flair native scores",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    print(
        benchmark(
            Path(__file__).resolve().parents[1], args.output, args.seed, args.confidence
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

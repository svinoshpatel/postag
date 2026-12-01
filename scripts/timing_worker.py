"""Run one fresh-process trial from a frozen CPU timing protocol."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from crf.timing_worker import run_worker


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("crf", "flair"), required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_worker(
        args.model,
        Path(__file__).resolve().parents[1],
        args.directory,
        args.trial,
        args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

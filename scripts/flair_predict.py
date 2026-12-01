"""Isolated Flair worker: predict a core-prepared label-free JSONL input."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from crf.external_flair import configure_worker_logging
from crf.flair_worker import predict_file


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    configure_worker_logging()
    predict_file(
        args.model,
        args.input,
        args.output,
        Path(__file__).resolve().parents[1],
        args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

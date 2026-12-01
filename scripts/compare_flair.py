"""Save verified Flair predictions aligned to an existing frozen CRF evaluation."""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from crf.flair_comparison import run_comparison


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    result = run_comparison(
        Path(__file__).resolve().parents[1], args.run_id, args.output, args.seed
    )
    print(json.dumps({"output": str(result), "status": "complete"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

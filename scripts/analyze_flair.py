"""Build shared-label metrics and Ukrainian HTML from saved CRF/Flair predictions."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from crf.flair_analysis import analyze


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    result = analyze(
        Path(__file__).resolve().parents[1], args.source, args.output, args.seed
    )
    print(json.dumps({"output": str(result), "status": "complete"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

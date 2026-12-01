"""Verify the pinned Flair model on small synthetic pretokenized inputs."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from crf.external_flair import configure_worker_logging, run_smoke


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    configure_worker_logging()
    root = Path(__file__).resolve().parents[1]
    output = run_smoke(args.model, args.output, root, args.seed)
    print(json.dumps({"output": str(output), "status": "complete"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

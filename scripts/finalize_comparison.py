"""Save combined and intermediate CRF–Flair reports as project documentation."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from crf.comparison_final import write_final


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        write_final(
            Path(__file__).resolve().parents[1], args.quality, args.timing, args.output
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

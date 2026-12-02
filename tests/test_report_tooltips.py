"""Exercise the report's actual JavaScript event handlers without a browser."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Chart event tests require Node.js"
)
def test_chart_tooltip_events() -> None:
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            "node",
            str(root / "tests/fixtures/report_tooltips.cjs"),
            str(root / "src/crf/assets/experiment_report.js"),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
    )

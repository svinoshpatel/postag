"""Report archival verifies actual saved bytes and refuses misleading inputs."""

import hashlib
import json
from pathlib import Path

import pytest

from crf.comparison_final import verified_report, write_final


def test_archived_output_hashes_are_required(tmp_path: Path) -> None:
    file = tmp_path / "result.json"
    file.write_text("{}\n", encoding="utf-8")
    done = {
        "status": "complete",
        "outputs": {"result.json": hashlib.sha256(file.read_bytes()).hexdigest()},
    }
    (tmp_path / "completion.json").write_text(json.dumps(done), encoding="utf-8")
    assert verified_report(tmp_path) == done
    file.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        verified_report(tmp_path)


def test_report_output_cannot_overwrite_or_escape_docs(tmp_path: Path) -> None:
    folder = tmp_path / "docs/reports/existing"
    folder.mkdir(parents=True)
    for output in [folder, tmp_path / "data/raw/report"]:
        with pytest.raises(ValueError, match="fresh docs/reports"):
            write_final(tmp_path, tmp_path, tmp_path, output)

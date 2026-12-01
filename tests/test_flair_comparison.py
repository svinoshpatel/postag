"""Offline integration with tiny frozen corpus/model fixtures and a fake worker."""

import json
from pathlib import Path
from typing import Any

import pytest

from crf import flair_comparison as comparison
from crf.flair_worker import sha256

pytestmark = pytest.mark.integration


def test_complete_alignment_and_no_overwrite(
    setup_comparison: Any, monkeypatch: pytest.MonkeyPatch, fake_worker: Any
) -> None:
    root, experiment = setup_comparison
    original = root / "reports" / experiment.run_id / "evaluation/final.jsonl"
    before = original.read_bytes()
    monkeypatch.setattr(comparison, "_run_worker", fake_worker)
    output = root / "reports/comparison-test"
    assert comparison.run_comparison(root, experiment.run_id, output) == output
    report = json.loads((output / "completion.json").read_text())
    assert report["status"] == "complete"
    assert (report["sentence_count"], report["token_count"]) == (3, 6)
    for name, digest in report["outputs"].items():
        assert sha256(output / name) == digest
    rows = [
        json.loads(line) for line in (output / "flair.jsonl").read_text().splitlines()
    ]
    assert [row["sentence_ordinal"] for row in rows] == [1, 2, 3]
    assert all(
        row["native_labels"] == row["mapped_labels"] == ["NOUN", "VERB"] for row in rows
    )
    assert original.read_bytes() == before
    with pytest.raises(ValueError, match="fresh reports"):
        comparison.run_comparison(root, experiment.run_id, output)


@pytest.mark.parametrize(
    "failure",
    [
        "empty",
        "missing",
        "extra",
        "duplicate",
        "reorder",
        "bad_label",
        "metadata",
        "source_change",
    ],
)
def test_failure_never_publishes_completion(
    setup_comparison: Any,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    fake_worker: Any,
) -> None:
    root, experiment = setup_comparison

    def bad_worker(root: Path, output: Path, model: Path, seed: int) -> None:
        fake_worker(root, output, model, seed)
        path = output / "flair-native.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if failure == "empty":
            rows.clear()
        elif failure == "missing":
            rows.pop()
        elif failure == "extra":
            rows.append(rows[-1])
        elif failure == "reorder":
            rows.reverse()
        elif failure == "duplicate":
            rows[1] = rows[0]
        elif failure == "bad_label":
            rows[0]["native_labels"][0] = "FUNC"
        elif failure == "source_change":
            (root / "data/raw/gold/test.conllu").write_text("changed", encoding="utf-8")
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        report_path = output / "worker.json"
        report = json.loads(report_path.read_text())
        report["predictions_sha256"] = sha256(path)
        if failure == "metadata":
            report["seed"] = 43
        report_path.write_text(json.dumps(report), encoding="utf-8")

    monkeypatch.setattr(comparison, "_run_worker", bad_worker)
    output = root / "reports/comparison-bad"
    with pytest.raises(ValueError):
        comparison.run_comparison(root, experiment.run_id, output)
    assert not (output / "completion.json").exists()


def test_changed_prior_output_refused_before_worker(
    setup_comparison: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, experiment = setup_comparison
    (root / "reports" / experiment.run_id / "evaluation/final.jsonl").write_text(
        "changed", encoding="utf-8"
    )
    output = root / "reports/comparison-bad-prior"
    with pytest.raises(ValueError, match="checksum"):
        comparison.run_comparison(root, experiment.run_id, output)
    assert not output.exists()

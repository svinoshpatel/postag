"""Cached-report analysis on tiny offline fixtures and hand-calculated answers."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from crf import flair_analysis as analysis
from crf import flair_comparison as comparison
from crf.flair_html import render_report
from crf.flair_worker import sha256


@pytest.fixture
def analysis_repository(
    setup_comparison: Any, fake_worker: Any, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    root, experiment = setup_comparison
    monkeypatch.setattr(comparison, "_run_worker", fake_worker)
    source = root / "reports/comparison-cache"
    comparison.run_comparison(root, experiment.run_id, source)
    for name in (
        "src/crf/flair_analysis.py",
        "src/crf/flair_html.py",
        "src/crf/assets/flair_report.js",
        "src/crf/assets/flair_report.css",
        "scripts/analyze_flair.py",
        "src/crf/evaluation.py",
        "src/crf/bootstrap.py",
        "uv.lock",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    return root, source


@pytest.mark.parametrize(
    "gold,crf,flair,expected",
    [
        ("NOUN", "NOUN", "NOUN", "both_match"),
        ("NOUN", "NOUN", "ADJ", "crf_only"),
        ("NOUN", "ADJ", "NOUN", "flair_only"),
        ("NOUN", "ADJ", "ADJ", "both_same"),
        ("NOUN", "ADJ", "VERB", "both_different"),
    ],
)
def test_five_exhaustive_agreement_categories(
    gold: str, crf: str, flair: str, expected: str
) -> None:
    assert analysis.agreement_category(gold, crf, flair) == expected


def test_hand_calculated_metrics_macro_and_negative_difference(
    analysis_repository: tuple[Path, Path],
) -> None:
    root, source = analysis_repository
    cached = analysis.load_cached(root, source)
    first = replace(cached.flair[0], native_labels=("ADJ", "VERB"))
    changed = replace(cached, flair=(first, *cached.flair[1:]))
    metrics, result, tokens, sentences, units = analysis.calculate(
        changed, root, source
    )
    assert metrics["models"]["crf"]["correct_token_count"] == 6
    flair = metrics["models"]["flair"]
    assert flair["correct_token_count"] == 5
    assert flair["accuracy"] == pytest.approx(5 / 6)
    assert flair["macro_f1"] == pytest.approx((0.8 + 1.0) / 17)
    assert flair["per_tag"]["NOUN"] == {
        "precision": 1.0,
        "recall": 2 / 3,
        "f1": 0.8,
        "support": 3,
    }
    assert result["accuracy_difference_pp"] == pytest.approx(-100 / 6)
    assert result["agreement_categories"] == {
        "both_match": 5,
        "crf_only": 1,
        "flair_only": 0,
        "both_same": 0,
        "both_different": 0,
    }
    assert result["bootstrap"]["unit_type"] == "document"
    assert result["bootstrap"]["unit_count"] == len(units) == 2
    assert result["bootstrap"]["lower_pp"] == pytest.approx(-25)
    assert result["bootstrap"]["upper_pp"] == 0
    assert len(tokens) == 6 and len(sentences) == 3
    assert result == analysis.calculate(changed, root, source)[1]


def test_report_publish_integrity_and_no_overwrite(
    analysis_repository: tuple[Path, Path],
) -> None:
    root, source = analysis_repository
    prior = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    output = root / "reports/comparison-analysis"
    assert analysis.analyze(root, source, output) == output
    completed = json.loads((output / "completion.json").read_text())
    assert completed["inference_performed"] is False
    assert completed["annotations_changed"] is False
    assert (completed["sentence_count"], completed["token_count"]) == (3, 6)
    for name, checksum in completed["outputs"].items():
        assert sha256(output / name) == checksum
    assert prior == {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="fresh comparison"):
        analysis.analyze(root, source, output)


@pytest.mark.parametrize(
    "target", ["flair.jsonl", "flair-native.jsonl", "worker.json", "completion.json"]
)
def test_corrupt_cached_artifact_fails_before_output(
    analysis_repository: tuple[Path, Path], target: str
) -> None:
    root, source = analysis_repository
    (source / target).write_text("{}\n", encoding="utf-8")
    output = root / "reports/comparison-corrupt"
    with pytest.raises((ValueError, KeyError)):
        analysis.analyze(root, source, output)
    assert not output.exists()


def test_mapping_mismatch_rejected_even_with_updated_output_checksum(
    analysis_repository: tuple[Path, Path],
) -> None:
    root, source = analysis_repository
    path = source / "flair.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["mapped_labels"][0] = "ADJ"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    report_path = source / "completion.json"
    completed = json.loads(report_path.read_text())
    completed["outputs"]["flair.jsonl"] = sha256(path)
    report_path.write_text(json.dumps(completed), encoding="utf-8")
    with pytest.raises(ValueError, match="native/mapped"):
        analysis.load_cached(root, source)


def test_frozen_seed_is_required(analysis_repository: tuple[Path, Path]) -> None:
    root, source = analysis_repository
    output = root / "reports/comparison-seed"
    with pytest.raises(ValueError, match="frozen configuration"):
        analysis.analyze(root, source, output, seed=43)
    assert not output.exists()


def test_mismatched_partition_rejected(
    analysis_repository: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, source = analysis_repository
    cached = analysis.load_cached(root, source)
    original = analysis.resampling_units

    def reordered(gold: Any) -> Any:
        kind, units, reason = original(gold)
        return kind, tuple(reversed(units)), reason

    monkeypatch.setattr(analysis, "resampling_units", reordered)
    with pytest.raises(ValueError, match="partition"):
        analysis.calculate(cached, root, source)


def test_html_escapes_corpus_script_and_keeps_agreements(
    analysis_repository: tuple[Path, Path],
) -> None:
    root, source = analysis_repository
    cached = analysis.load_cached(root, source)
    metrics, result, _, sentences, _ = analysis.calculate(cached, root, source)
    hostile = '</script><img src=x onerror="alert(1)">'
    sentences[0] = replace(sentences[0], forms=(hostile, "летить"), text=hostile)
    page = render_report(metrics, result, sentences, hostile)
    assert "\\u003c/script>" in page
    assert '<img src=x onerror="alert(1)">' not in page
    assert "&lt;/script&gt;" in page
    assert 'value="both_match"' in page
    assert 'value="all"' in page
    assert 'id="prev"' in page and 'id="next"' in page
    assert "textContent" in page and "innerHTML" not in page

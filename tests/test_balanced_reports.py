"""Hand-derived metrics and offline report integration with tiny native fixtures."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

from crf import human_reports, pipeline
from crf.calibration import CalibrationSentence, calibration_report
from crf.experiments import load_development
from crf.final_evaluation import evaluate
from crf.metrics import balanced_metrics, selection_rank
from crf.utils.config import ConfigError, parse_config
from crf.utils.resources import MemoryMonitor
from crf.utils.serialization import canonical_config_bytes


@pytest.mark.parametrize(
    "matrix",
    [
        [[8, 2], [1, 1]],
        [[0, 2], [3, 0]],
        [[3, 0], [0, 0]],
        [[2, 0, 0], [0, 3, 0], [0, 0, 0]],
    ],
)
def test_metrics(matrix: list[list[int]]) -> None:
    gold, pred = [], []
    for i, row in enumerate(matrix):
        for j, n in enumerate(row):
            gold.extend([i] * n)
            pred.extend([j] * n)
    result = balanced_metrics(matrix)
    assert result["mcc"] == pytest.approx(matthews_corrcoef(gold, pred))
    assert result["balanced_accuracy"] == pytest.approx(
        balanced_accuracy_score(gold, pred)
    )
    if len(set(gold)) > 1:
        assert result["adjusted_balanced_accuracy"] == pytest.approx(
            balanced_accuracy_score(gold, pred, adjusted=True)
        )
    else:
        assert result["adjusted_balanced_accuracy"] is None


def test_hand_calculation_and_ranking() -> None:
    result = balanced_metrics([[8, 2], [1, 1]])
    assert result["balanced_accuracy"] == pytest.approx(0.65)
    assert result["adjusted_balanced_accuracy"] == pytest.approx(0.3)
    a = (0.9, 0.7, {"mcc": 0.6, "balanced_accuracy": 0.65})
    b = (0.8, 0.8, {"mcc": 0.7, "balanced_accuracy": 0.75})
    assert selection_rank("accuracy", *a) < selection_rank("accuracy", *b)
    assert selection_rank("mcc", *b) < selection_rank("mcc", *a)
    assert selection_rank("balanced_accuracy", *b) < selection_rank(
        "balanced_accuracy", *a
    )
    assert selection_rank("macro_f1", *b) < selection_rank("macro_f1", *a)
    with pytest.raises(ValueError):
        selection_rank("mcc", 0.9, 0.7, {})


def test_calibration_boundaries() -> None:
    sentences = [
        CalibrationSentence(("NOUN", "NOUN"), (0.95, 1.0), ("NOUN", "VERB")),
        CalibrationSentence(("VERB",), (0.7,), ("VERB",)),
    ]
    result = calibration_report(sentences, ("NOUN", "VERB", "X"), (0.955,))
    bins = result["groups"]["overall"]["bins"]
    assert sum(b["count"] for b in bins) == 3
    assert next(b for b in bins if b["lower"] == 0.95)["count"] == 1
    assert bins[-1]["count"] == 1 and bins[-1]["accuracy"] == 0
    curve = {r["threshold"]: r for r in result["sentence_curve"]}
    assert curve[0.95]["sentences"] == 1 and curve[0.95]["accuracy"] == 0.5
    assert curve[0.955]["sentences"] == 0 and curve[0.955]["accuracy"] is None
    assert result["groups"]["X"]["curve"][0]["coverage"] is None
    assert result["groups"]["NOUN"]["curve"][95]["precision"] == 0.5
    with pytest.raises(ValueError):
        CalibrationSentence(("NOUN",), (float("nan"),), ("NOUN",))
    with pytest.raises(ValueError):
        CalibrationSentence(("NOUN",), (), ("NOUN",))


@pytest.mark.integration
@pytest.mark.parametrize("metric,ratio", [("mcc", 0.0), ("balanced_accuracy", 1.0)])
def test_version_two_and_reports(
    frozen_evaluation: Any, monkeypatch: pytest.MonkeyPatch, metric: str, ratio: float
) -> None:
    root, old = frozen_evaluation
    monkeypatch.setattr(
        human_reports,
        "MemoryMonitor",
        lambda budget: MemoryMonitor(budget, sampler=lambda: 1, interval_seconds=60),
    )
    old_bytes = canonical_config_bytes(old.config)
    assert b"selection_metric" not in old_bytes
    raw = old.config.to_dict()
    raw["config_version"] = 2
    raw["training"]["selection_metric"] = metric
    raw["self_training"]["thresholds"] = [0.0]
    raw["self_training"]["pseudo_to_gold_ratio"] = ratio
    config = parse_config(raw, repository_root=root)
    assert config.training.selection_metric == metric
    new = pipeline.develop(config, root)
    assert load_development(root, new.run_id).selection == new.selection
    assert canonical_config_bytes(old.config) == old_bytes
    evaluate(root, new.run_id)
    path = human_reports.create_report(root, new.run_id, "evaluation")
    manifest = json.loads((path.parent / "manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        assert hashlib.sha256((path.parent / name).read_bytes()).hexdigest() == digest
    summary = json.loads((path.parent / "summary.json").read_text())
    assert set(summary["models"]) == {"gate", "final", "gold_control"}
    assert all("mcc" in m for m in summary["models"].values())
    assert "test_gold / final" in json.loads(
        (path.parent / "calibration.json").read_text()
    )
    encoded = path.read_bytes()
    second = human_reports.create_report(root, new.run_id, "development")
    assert second.parent != path.parent and path.read_bytes() == encoded
    # Backfill the untouched version-1 run using the same report path.
    legacy = human_reports.create_report(root, old.run_id, "development")
    assert (
        legacy.exists()
        and load_development(root, old.run_id).selection == old.selection
    )


def test_html_payload_escape() -> None:
    text = human_reports.render_html({"run_id": "</script><script>alert(1)</script>"})
    assert "</script><script>alert(1)" not in text
    assert "\\u003c/script" in text
    assert 'src="https://' not in text


def test_v1_rejects_selection_setting(
    artifact_repository: Path, artifact_config: Any
) -> None:
    raw = artifact_config.to_dict()
    raw["training"]["selection_metric"] = "mcc"
    with pytest.raises(ConfigError):
        parse_config(raw, repository_root=artifact_repository)


def test_cli_preserves_completed_stage_on_report_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util
    from types import SimpleNamespace

    source = Path(__file__).parents[1] / "scripts/run_pipeline.py"
    spec = importlib.util.spec_from_file_location("balanced_report_cli", source)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: None)
    monkeypatch.setattr(
        cli,
        "develop",
        lambda *a, **k: SimpleNamespace(
            run_id="frozen", run_path=tmp_path / "run.json"
        ),
    )

    def fail(*args: Any) -> Path:
        raise ValueError("report failure")

    monkeypatch.setattr(cli, "create_report", fail)
    assert cli.main(["develop", "--config", "example.yml"]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "status": "complete",
        "run_id": "frozen",
        "report_status": "failed",
    }

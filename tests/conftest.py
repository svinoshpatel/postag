"""Shared offline artifact fixtures; originals exist only in pytest tmp_path."""

import json
from pathlib import Path
from typing import Any

import pytest

from crf.data.identity import InputIdentity, iter_input_identities
from crf.utils.config import PipelineConfig, parse_config


@pytest.fixture
def artifact_repository(tmp_path: Path) -> Path:
    gold = tmp_path / "data/raw/gold"
    gold.mkdir(parents=True)
    for name in ("train", "val", "test"):
        (gold / f"{name}.conllu").write_bytes(b"\xff opaque " + name.encode())
    literature = tmp_path / "data/raw/literature"
    literature.mkdir()
    (literature / "б.txt").write_bytes(b"\xef\xbb\xbfB\r\n")
    (literature / "а.txt").write_text("Кіт спить.", encoding="utf-8")
    return tmp_path


@pytest.fixture
def artifact_config(artifact_repository: Path) -> PipelineConfig:
    return parse_config(
        {
            "config_version": 1,
            "data": {
                "train_gold": "data/raw/gold/train.conllu",
                "val_gold": "data/raw/gold/val.conllu",
                "test_gold": "data/raw/gold/test.conllu",
                "ud_release": "offline-fixture",
            },
        },
        repository_root=artifact_repository,
    )


@pytest.fixture
def artifact_sources(
    artifact_repository: Path, artifact_config: PipelineConfig
) -> tuple[InputIdentity, ...]:
    return tuple(iter_input_identities(artifact_config, artifact_repository))


@pytest.fixture
def frozen_evaluation(
    artifact_repository: Path,
    artifact_config: PipelineConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> object:
    """Tiny real frozen run shared by M8 tests; no production corpus/network."""
    from dataclasses import replace

    from crf import experiments, final_evaluation, inference, pipeline
    from crf.models import bundles, reuse, sampling, search
    from crf.utils.resources import MemoryMonitor

    for module in (
        experiments,
        final_evaluation,
        inference,
        pipeline,
        bundles,
        reuse,
        sampling,
        search,
    ):
        monkeypatch.setattr(
            module,
            "MemoryMonitor",
            lambda budget: MemoryMonitor(
                budget, sampler=lambda: 1, interval_seconds=60
            ),
        )
    for name, words in (
        ("train", ("Кіт", "спить")),
        ("val", ("Пес", "біжить")),
        ("test", ("Птах", "летить")),
    ):
        content = ""
        for ordinal in range(1, 4):
            content += f"# sent_id = {name}-{ordinal}\n"
            if ordinal == 1:
                content += "# newdoc id = document-one\n"
            if ordinal == 3:
                content += "# newdoc id = document-two\n"
            content += f"# text = {' '.join(words)}\n"
            for i, (form, label) in enumerate(
                zip(words, ("NOUN", "VERB"), strict=True), 1
            ):
                content += f"{i}\t{form}\t_\t{label}\t_\t_\t0\troot\t_\t_\n"
            content += "\n"
        (artifact_repository / f"data/raw/gold/{name}.conllu").write_text(
            content, encoding="utf-8"
        )
    config = replace(
        artifact_config,
        training=replace(
            artifact_config.training,
            c1_grid=(0.1,),
            c2_grid=(0.1,),
            parameters=replace(artifact_config.training.parameters, max_iterations=3),
        ),
        self_training=replace(artifact_config.self_training, pseudo_to_gold_ratio=0.0),
        evaluation=replace(artifact_config.evaluation, bootstrap_resamples=40),
    )
    return artifact_repository, pipeline.develop(config, artifact_repository)


@pytest.fixture
def setup_comparison(
    frozen_evaluation: Any, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Any]:
    from crf import external_flair, final_evaluation
    from crf import flair_comparison as comparison
    from crf.flair_worker import sha256

    root, experiment = frozen_evaluation
    final_evaluation.evaluate(root, experiment.run_id)
    for name in (
        *comparison.WORKER_SOURCES,
        "src/crf/flair_comparison.py",
        "scripts/compare_flair.py",
        "src/crf/data/normalization.py",
        "tools/flair/uv.lock",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    tools = root / "tools/flair"
    (tools / ".python-version").write_text("3.12.13\n", encoding="utf-8")
    (tools / "pyproject.toml").write_text(
        '[project]\ndependencies=["flair==0.15.1"]\n[tool.uv]\nconstraint-dependencies=["conllu==4.5.3"]\n',
        encoding="utf-8",
    )
    model = (
        root / "models/external/flair" / comparison.FLAIR_REVISION / "pytorch_model.bin"
    )
    model.parent.mkdir(parents=True)
    model.write_bytes(b"tiny trusted checkpoint fixture")
    monkeypatch.setattr(external_flair, "MODEL_BYTES", model.stat().st_size)
    monkeypatch.setattr(external_flair, "MODEL_SHA256", sha256(model))
    monkeypatch.setattr(comparison, "MODEL_SHA256", sha256(model))
    return root, experiment


def _fake_flair_worker(root: Path, output: Path, model: Path, seed: int) -> None:
    from crf import flair_comparison as comparison
    from crf.flair_wire import WirePrediction, parse_sentence
    from crf.flair_worker import sha256

    sentences = [
        parse_sentence(json.loads(line))
        for line in (output / "worker-input.jsonl").read_text().splitlines()
    ]
    with (output / "flair-native.jsonl").open("x", encoding="utf-8") as stream:
        for sentence in sentences:
            row = WirePrediction(sentence, ("NOUN", "VERB"), (0.9, 0.8))
            stream.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
    metadata = {
        "schema_version": 1,
        "status": "complete",
        "model_repository": "lang-uk/flair-uk-pos",
        "model_revision": comparison.FLAIR_REVISION,
        "model_sha256": sha256(model),
        "seed": seed,
        "device": "cpu",
        "threads": 1,
        "sentence_count": len(sentences),
        "token_count": sum(len(s.token_ids) for s in sentences),
        "input_sha256": sha256(output / "worker-input.jsonl"),
        "predictions_sha256": sha256(output / "flair-native.jsonl"),
        "worker_lock_sha256": sha256(root / "tools/flair/uv.lock"),
        "python_version": "3.12.13",
        "source_sha256": {
            name: sha256(root / name) for name in comparison.WORKER_SOURCES
        },
        "dependency_versions": {"flair": "0.15.1", "conllu": "4.5.3"},
    }
    (output / "worker.json").write_text(json.dumps(metadata), encoding="utf-8")
    (output / "worker.log").write_text("fake worker\n", encoding="utf-8")


@pytest.fixture
def fake_worker() -> Any:
    return _fake_flair_worker

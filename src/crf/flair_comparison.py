"""Prepare, execute and validate frozen external test predictions without scoring."""

import json
import logging
import os
import platform
import subprocess
import tomllib
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any, cast

from crf.data.conllu import iter_gold_sentences
from crf.data.identity import InputIdentity, parse_input_identity
from crf.data.normalization import normalize_forms
from crf.experiments import FrozenExperiment, identifier, validate_run
from crf.external_flair import FLAIR_REVISION, MODEL_SHA256, verify_checkpoint
from crf.flair_wire import WirePrediction, WireSentence, parse_prediction
from crf.flair_worker import sha256
from crf.models.training import dependency_versions
from crf.predictions import parse_prediction as parse_crf_prediction
from crf.reporting import validate_observation
from crf.utils.config import parse_config
from crf.utils.serialization import canonical_config_bytes, jsonl_bytes, loads_json

logger = logging.getLogger(__name__)
WORKER_SOURCES = (
    "src/crf/flair_worker.py",
    "src/crf/flair_wire.py",
    "src/crf/external_flair.py",
    "scripts/flair_predict.py",
)


@dataclass(frozen=True)
class PreparedComparison:
    experiment: FrozenExperiment
    source: InputIdentity
    sentences: tuple[WireSentence, ...]
    bound_files: tuple[tuple[str, str], ...]


def _read(path: Path) -> Any:
    return loads_json(path.read_bytes())


def prepare(root: Path, run_id: str) -> PreparedComparison:
    """Read-only authorization and complete gold/cache alignment, no inference."""
    identifier(run_id)
    directory = root / "reports" / run_id
    config_path = directory / "effective_config.json"
    config = parse_config(_read(config_path), repository_root=root, resolve_paths=False)
    if config_path.read_bytes() != canonical_config_bytes(config):
        raise ValueError("noncanonical saved configuration")
    experiment = validate_run(_read(directory / "run.json"), root, run_id, config)
    if experiment is None:
        raise ValueError("development run is incomplete")
    evaluation = directory / "evaluation"
    completion = _read(evaluation / "completion.json")
    if (
        completion["schema_version"] != 1
        or completion["status"] != "complete"
        or completion["run_id"] != run_id
        or completion["error"] is not None
        or completion["development_sha256"] != sha256(directory / "run.json")
        or completion["selected_sha256"]
        != sha256(root / "models" / run_id / "selected.json")
    ):
        raise ValueError("prior evaluation is incomplete or changed")
    validate_observation(
        completion["environment"],
        completion["started_at"],
        completion["finished_at"],
        completion["peak_rss_mib"],
    )
    expected_outputs = {
        "gate.jsonl",
        "final.jsonl",
        "gold_control.jsonl",
        "metrics.json",
        "comparison.json",
        "units.jsonl",
    }
    if set(completion["outputs"]) != expected_outputs:
        raise ValueError("prior evaluation output inventory mismatch")
    for name, digest in completion["outputs"].items():
        if sha256(evaluation / name) != digest:
            raise ValueError("prior evaluation output checksum mismatch")
    sources = [
        parse_input_identity(loads_json(line), config)
        for line in (directory / "inputs.jsonl").read_bytes().splitlines()
    ]
    test_sources = [source for source in sources if source.source_role == "test_gold"]
    if len(test_sources) != 1:
        raise ValueError("expected exactly one frozen test source")
    source = test_sources[0]
    gold = tuple(iter_gold_sentences(source, config, root, final_evaluation=True))
    sentences = tuple(
        WireSentence(
            item.audit.sentence_id,
            item.audit.sentence_ordinal,
            item.audit.token_ids,
            item.audit.original_forms,
            normalize_forms(
                item.audit.original_forms,
                version=config.preprocessing.normalizer_version,
            ),
        )
        for item in gold
    )
    if not sentences:
        raise ValueError("empty comparison test set")
    with (evaluation / "final.jsonl").open(encoding="utf-8") as stream:
        for expected, line in zip_longest(sentences, stream):
            if expected is None or line is None:
                raise ValueError("missing/extra cached CRF sentence")
            prediction = parse_crf_prediction(loads_json(line), config)
            actual = WireSentence(
                prediction.sentence_id,
                prediction.sentence_ordinal,
                prediction.token_ids,
                prediction.original_forms,
                prediction.normalized_forms,
            )
            if (
                actual != expected
                or prediction.run_id != run_id
                or prediction.model_ref != experiment.selection.final
                or prediction.source_path != source.source_path
                or prediction.source_sha256 != source.source_sha256
                or prediction.source_role != "test_gold"
                or prediction.token_spans != (None,) * len(expected.token_ids)
            ):
                raise ValueError("gold/cached CRF alignment mismatch")
    model_directory = root / "models" / run_id
    paths = [
        config_path,
        directory / "run.json",
        directory / "inputs.jsonl",
        directory / "trials.jsonl",
        model_directory / "selected.json",
        evaluation / "completion.json",
        root / source.source_path,
    ]
    paths.extend(evaluation / name for name in expected_outputs)
    for role in (
        experiment.selection.gate,
        experiment.selection.final,
        experiment.selection.gold_control,
    ):
        paths.extend(
            model_directory / "candidates" / role.candidate_id / name
            for name in ("metadata.json", "model.joblib")
        )
    return PreparedComparison(
        experiment,
        source,
        sentences,
        tuple((str(path.relative_to(root)), sha256(path)) for path in paths),
    )


def _run_worker(root: Path, output: Path, model: Path, seed: int) -> None:
    environment = os.environ.copy()
    cache = root / "tools/flair/.cache"
    environment.update(
        {
            "PYTHONPATH": str(root / "src"),
            "FLAIR_DEVICE": "cpu",
            "FLAIR_CACHE_ROOT": str(cache / "flair"),
            "HF_HOME": str(cache / "huggingface"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "XDG_CACHE_HOME": str(cache),
            "MPLCONFIGDIR": str(cache / "matplotlib"),
        }
    )
    command = [
        str(root / "tools/flair/.venv/bin/python"),
        str(root / "scripts/flair_predict.py"),
        "--model",
        str(model),
        "--input",
        str(output / "worker-input.jsonl"),
        "--output",
        str(output / "flair-native.jsonl"),
        "--seed",
        str(seed),
    ]
    with (output / "worker.log").open("x", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            check=True,
        )


def _validate_worker(
    root: Path, output: Path, prepared: PreparedComparison, seed: int
) -> dict[str, Any]:
    report = _read(output / "worker.json")
    expected = {
        "schema_version": 1,
        "status": "complete",
        "model_repository": "lang-uk/flair-uk-pos",
        "model_revision": FLAIR_REVISION,
        "model_sha256": MODEL_SHA256,
        "seed": seed,
        "device": "cpu",
        "threads": 1,
        "sentence_count": len(prepared.sentences),
        "token_count": sum(len(item.token_ids) for item in prepared.sentences),
        "input_sha256": sha256(output / "worker-input.jsonl"),
        "predictions_sha256": sha256(output / "flair-native.jsonl"),
        "worker_lock_sha256": sha256(root / "tools/flair/uv.lock"),
        "python_version": (root / "tools/flair/.python-version")
        .read_text(encoding="utf-8")
        .strip(),
        "source_sha256": {name: sha256(root / name) for name in WORKER_SOURCES},
    }
    if not isinstance(report, dict) or any(
        report.get(key) != value
        or (type(value) is int and type(report.get(key)) is not int)
        for key, value in expected.items()
    ):
        raise ValueError("worker metadata identity/checksum/configuration mismatch")
    settings = tomllib.loads(
        (root / "tools/flair/pyproject.toml").read_text(encoding="utf-8")
    )
    versions = {
        key.lower().replace("_", "-"): value
        for key, value in report["dependency_versions"].items()
    }
    pins = (
        settings["project"]["dependencies"]
        + settings["tool"]["uv"]["constraint-dependencies"]
    )
    for pin in pins:
        name, version = pin.split("==")
        if versions.get(name) != version:
            raise ValueError(f"worker installed package differs from pin: {name}")
    return cast(dict[str, Any], report)


def validate_outputs(
    root: Path, output: Path, prepared: PreparedComparison, seed: int
) -> tuple[WirePrediction, ...]:
    """Validate metadata and every token; caller publishes completion only after this."""
    _validate_worker(root, output, prepared, seed)
    result: list[WirePrediction] = []
    with (output / "flair-native.jsonl").open(encoding="utf-8") as stream:
        for sentence, line in zip_longest(prepared.sentences, stream):
            if sentence is None or line is None:
                raise ValueError("missing/extra Flair sentence")
            result.append(parse_prediction(loads_json(line), sentence))
    return tuple(result)


def run_comparison(root: Path, run_id: str, output: Path, seed: int = 42) -> Path:
    """Publish full-test predictions only; no metric calculation or training."""
    root, output = root.resolve(), output.resolve()
    if seed != 42 or type(seed) is not int:
        raise ValueError("frozen comparison requires seed 42")
    if (
        output.parent != (root / "reports").resolve()
        or not output.name.startswith("comparison-")
        or output.exists()
    ):
        raise ValueError("output must be a fresh reports/comparison-<id> directory")
    started = datetime.now(UTC).isoformat()
    prepared = prepare(root, run_id)
    logger.info("Verified gold/CRF alignment: %d sentences", len(prepared.sentences))
    model = root / "models/external/flair" / FLAIR_REVISION / "pytorch_model.bin"
    verify_checkpoint(model)
    tracked = dict(prepared.bound_files)
    source_names = (
        *WORKER_SOURCES,
        "src/crf/flair_comparison.py",
        "scripts/compare_flair.py",
        "src/crf/data/normalization.py",
        "tools/flair/uv.lock",
        "tools/flair/pyproject.toml",
        "tools/flair/.python-version",
    )
    tracked.update({name: sha256(root / name) for name in source_names})
    tracked[str(model.relative_to(root))] = MODEL_SHA256
    output.mkdir(parents=True, exist_ok=False)
    with (output / "worker-input.jsonl").open("xb") as stream:
        for sentence in prepared.sentences:
            stream.write(jsonl_bytes(sentence.to_dict()))
    input_sha = sha256(output / "worker-input.jsonl")
    _run_worker(root, output, model, seed)
    if input_sha != sha256(output / "worker-input.jsonl"):
        raise ValueError("worker input changed during inference")
    predictions = validate_outputs(root, output, prepared, seed)
    with (output / "flair.jsonl").open("xb") as stream:
        for prediction in predictions:
            record = {
                **prediction.to_dict(),
                "schema_version": 1,
                "source_path": prepared.source.source_path,
                "source_sha256": prepared.source.source_sha256,
                "source_role": "test_gold",
                "crf_run_id": run_id,
                "model_repository": "lang-uk/flair-uk-pos",
                "model_revision": FLAIR_REVISION,
                "model_sha256": MODEL_SHA256,
                "mapped_labels": list(
                    prepared.experiment.config.label_space.map_upos(
                        prediction.native_labels
                    )
                ),
            }
            stream.write(jsonl_bytes(record))
    for name, digest in tracked.items():
        if sha256(root / name) != digest:
            raise ValueError(f"source changed during comparison: {name}")
    files = (
        "worker-input.jsonl",
        "flair-native.jsonl",
        "flair.jsonl",
        "worker.json",
        "worker.log",
    )
    completion = {
        "schema_version": 1,
        "status": "complete",
        "stage": "predictions_only",
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "crf_run_id": run_id,
        "crf_model_ref": prepared.experiment.selection.final.to_dict(),
        "source": asdict(prepared.source),
        "seed": seed,
        "sentence_count": len(predictions),
        "token_count": sum(len(row.sentence.token_ids) for row in predictions),
        "target_inventory": prepared.experiment.config.target_inventory,
        "tag_mapping": dict(prepared.experiment.config.tag_mapping),
        "normalizer_version": prepared.experiment.config.preprocessing.normalizer_version,
        "core_environment": {
            "python_version": platform.python_version(),
            "dependency_versions": dict(dependency_versions()),
        },
        "source_sha256": tracked,
        "outputs": {name: sha256(output / name) for name in files},
        "limitations": [
            "Stage-1 provenance limitations remain; no independence claim",
            "Native Flair scores are not calibrated or mapped confidences",
            "No metrics or inference benchmark produced in this stage",
        ],
    }
    with (output / "completion.json").open("x", encoding="utf-8") as stream:
        json.dump(completion, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    logger.info("Validated and saved %d full-test predictions", len(predictions))
    return output

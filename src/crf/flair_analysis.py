"""Score immutable CRF/Flair predictions and publish a separate offline report."""

import json
import platform
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from crf.bootstrap import Outcome, paired_bootstrap, resampling_units
from crf.data.conllu import GoldSentence, iter_gold_records, iter_gold_sentences
from crf.data.identity import parse_input_identity
from crf.data.records import SentenceRecord
from crf.evaluation import (
    ModelReference,
    SentencePrediction,
    gold_vocabulary,
    score_test,
)
from crf.flair_comparison import PreparedComparison, prepare, validate_outputs
from crf.flair_html import ReportSentence, render_report
from crf.flair_wire import WirePrediction
from crf.flair_worker import sha256
from crf.models.training import dependency_versions
from crf.predictions import Prediction, parse_prediction
from crf.utils.serialization import jsonl_bytes, loads_json

CATEGORIES = ("both_match", "crf_only", "flair_only", "both_same", "both_different")


@dataclass(frozen=True)
class CachedInputs:
    prepared: PreparedComparison
    gold: tuple[GoldSentence, ...]
    records: tuple[SentenceRecord, ...]
    train: tuple[SentenceRecord, ...]
    crf: tuple[Prediction, ...]
    flair: tuple[WirePrediction, ...]
    bound_files: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class TokenComparison:
    sentence_id: str
    sentence_ordinal: int
    token_id: int
    form: str
    gold_native: str
    gold: str
    crf: str
    flair_native: str
    flair: str
    crf_marginal: float
    flair_native_score: float
    category: str


def agreement_category(gold: str, crf: str, flair: str) -> str:
    if crf == flair == gold:
        return "both_match"
    if crf == gold:
        return "crf_only"
    if flair == gold:
        return "flair_only"
    return "both_same" if crf == flair else "both_different"


def _read(path: Path) -> Any:
    return loads_json(path.read_bytes())


def load_cached(root: Path, source: Path) -> CachedInputs:
    """Validate successful stage-3 output before any comparative scoring."""
    completion_path = source / "completion.json"
    completed = _read(completion_path)
    if (
        completed["schema_version"] != 1
        or completed["status"] != "complete"
        or completed["stage"] != "predictions_only"
    ):
        raise ValueError("expected completed stage-3 predictions")
    tracked: dict[str, str] = {
        str(completion_path.relative_to(root)): sha256(completion_path)
    }
    if set(completed["outputs"]) != {
        "worker-input.jsonl",
        "flair-native.jsonl",
        "flair.jsonl",
        "worker.json",
        "worker.log",
    }:
        raise ValueError("stage-3 output inventory mismatch")
    for name, digest in completed["outputs"].items():
        path = source / name
        if sha256(path) != digest:
            raise ValueError("stage-3 output checksum mismatch")
        tracked[str(path.relative_to(root))] = digest
    for name, digest in completed["source_sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256(path) != digest:
            raise ValueError("stage-3 bound source changed")
        tracked[name] = digest
    prepared = prepare(root, completed["crf_run_id"])
    config = prepared.experiment.config
    expected = {
        "source": asdict(prepared.source),
        "seed": 42,
        "sentence_count": len(prepared.sentences),
        "token_count": sum(len(s.token_ids) for s in prepared.sentences),
        "crf_model_ref": prepared.experiment.selection.final.to_dict(),
        "target_inventory": list(config.target_inventory),
        "tag_mapping": dict(config.tag_mapping),
        "normalizer_version": config.preprocessing.normalizer_version,
    }
    if any(completed.get(key) != value for key, value in expected.items()):
        raise ValueError("stage-3 completion identity/configuration mismatch")
    flair = validate_outputs(root, source, prepared, 42)
    mapped_rows = list(
        map(loads_json, (source / "flair.jsonl").read_bytes().splitlines())
    )
    worker = _read(source / "worker.json")
    if len(mapped_rows) != len(flair):
        raise ValueError("mapped Flair sentence count mismatch")
    for prediction, row in zip(flair, mapped_rows, strict=True):
        expected_row = {
            **prediction.to_dict(),
            "schema_version": 1,
            "source_path": prepared.source.source_path,
            "source_sha256": prepared.source.source_sha256,
            "source_role": "test_gold",
            "crf_run_id": prepared.experiment.run_id,
            "model_repository": "lang-uk/flair-uk-pos",
            "model_revision": worker["model_revision"],
            "model_sha256": worker["model_sha256"],
            "mapped_labels": list(
                config.label_space.map_upos(prediction.native_labels)
            ),
        }
        if row != expected_row:
            raise ValueError("native/mapped Flair prediction mismatch")
    run = root / "reports" / prepared.experiment.run_id
    gold = tuple(
        iter_gold_sentences(prepared.source, config, root, final_evaluation=True)
    )
    records = tuple(item.to_record(config, final_evaluation=True) for item in gold)
    identities = [
        parse_input_identity(loads_json(line), config)
        for line in (run / "inputs.jsonl").read_bytes().splitlines()
    ]
    training = [item for item in identities if item.source_role == "train_gold"]
    if len(training) != 1:
        raise ValueError("expected one supervised training vocabulary source")
    train = tuple(iter_gold_records(training[0], config, root))
    tracked[training[0].source_path] = training[0].source_sha256
    crf = tuple(
        parse_prediction(loads_json(line), config)
        for line in (run / "evaluation/final.jsonl").read_bytes().splitlines()
    )
    tracked.update(dict(prepared.bound_files))
    return CachedInputs(
        prepared, gold, records, train, crf, flair, tuple(tracked.items())
    )


def calculate(
    inputs: CachedInputs, root: Path, source: Path
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[TokenComparison],
    list[ReportSentence],
    list[dict[str, object]],
]:
    """Reuse specified scoring/paired-resampling definitions, without inference."""
    config = inputs.prepared.experiment.config
    vocabulary = gold_vocabulary(inputs.train, config)
    crf_predictions = tuple(
        SentencePrediction(
            p.sentence_id, p.token_ids, p.normalized_forms, p.predicted_labels
        )
        for p in inputs.crf
    )
    flair_predictions = tuple(
        SentencePrediction(
            p.sentence.sentence_id,
            p.sentence.token_ids,
            p.sentence.normalized_forms,
            config.label_space.map_upos(p.native_labels),
        )
        for p in inputs.flair
    )
    references = {
        "crf": inputs.prepared.experiment.selection.final,
        "flair": ModelReference(
            "flair_pretrained",
            _read(source / "worker.json")["model_sha256"],
            sha256(source / "worker.json"),
        ),
    }
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "scope": "external_shared_inventory",
        "split": "test_gold",
        "target_inventory": list(config.target_inventory),
        "models": {
            name: score_test(
                inputs.records,
                predictions,
                config=config,
                vocabulary=vocabulary,
                model_ref=references[name],
                final_evaluation=True,
            )
            for name, predictions in (
                ("crf", crf_predictions),
                ("flair", flair_predictions),
            )
        },
    }
    run = root / "reports" / inputs.prepared.experiment.run_id
    if (
        metrics["models"]["crf"]
        != _read(run / "evaluation/metrics.json")["models"]["final"]
    ):
        raise ValueError("recomputed CRF metrics differ from the completed evaluation")
    counts: Counter[str] = Counter({key: 0 for key in CATEGORIES})
    tokens: list[TokenComparison] = []
    sentences: list[ReportSentence] = []
    outcomes: list[Outcome] = []
    for record, gold_sentence, crf, flair, mapped in zip(
        inputs.records,
        inputs.gold,
        inputs.crf,
        inputs.flair,
        flair_predictions,
        strict=True,
    ):
        crf_correct = flair_correct = 0
        for token_id, form, original, gold, left, native, right, marginal, score in zip(
            record.token_ids,
            record.original_forms,
            record.original_upos or (),
            record.target_labels,
            crf.predicted_labels,
            flair.native_labels,
            mapped.predicted_labels,
            crf.token_confidences,
            flair.native_scores,
            strict=True,
        ):
            category = agreement_category(gold, left, right)
            counts[category] += 1
            crf_correct += left == gold
            flair_correct += right == gold
            tokens.append(
                TokenComparison(
                    record.sentence_id,
                    record.sentence_ordinal,
                    token_id,
                    form,
                    original,
                    gold,
                    left,
                    native,
                    right,
                    marginal,
                    score,
                    category,
                )
            )
        outcomes.append(
            Outcome(
                record.sentence_id, len(record.token_ids), crf_correct, flair_correct
            )
        )
        sentences.append(
            ReportSentence(
                record.sentence_id,
                record.sentence_ordinal,
                gold_sentence.audit.sent_id or "",
                gold_sentence.audit.surface_text,
                record.original_forms,
                record.original_upos or (),
                record.target_labels,
                crf.predicted_labels,
                mapped.predicted_labels,
                flair.native_labels,
                crf.token_confidences,
                flair.native_scores,
            )
        )
    kind, units, reason = resampling_units(inputs.gold)
    unit_rows = [unit.to_dict() for unit in units]
    saved_units = list(
        map(loads_json, (run / "evaluation/units.jsonl").read_bytes().splitlines())
    )
    if saved_units != unit_rows:
        raise ValueError("derived bootstrap grouping differs from saved partition")
    bootstrap = paired_bootstrap(
        units,
        tuple(outcomes),
        unit_type=kind,
        resamples=config.evaluation.bootstrap_resamples,
        seed=config.evaluation.bootstrap_seed,
    )
    comparison: dict[str, Any] = {
        "schema_version": 1,
        "difference_direction": "flair_minus_crf",
        "accuracy_difference_pp": 100
        * (
            metrics["models"]["flair"]["accuracy"]
            - metrics["models"]["crf"]["accuracy"]
        ),
        "macro_f1_difference_pp": 100
        * (
            metrics["models"]["flair"]["macro_f1"]
            - metrics["models"]["crf"]["macro_f1"]
        ),
        "agreement_categories": dict(counts),
        "bootstrap": bootstrap,
        "grouping_fallback_reason": reason,
        "interpretation": "Agreement with the unchanged UD benchmark; interval covers evaluation-sample uncertainty, not label correctness or training variability.",
    }
    return metrics, comparison, tokens, sentences, unit_rows


def analyze(root: Path, source: Path, output: Path, seed: int = 42) -> Path:
    root, source, output = root.resolve(), source.resolve(), output.resolve()
    if source.parent != (root / "reports").resolve() or not source.name.startswith(
        "comparison-"
    ):
        raise ValueError("source must be a comparison report directory")
    if (
        output.parent != (root / "reports").resolve()
        or not output.name.startswith("comparison-")
        or output.exists()
    ):
        raise ValueError("output must be a fresh comparison directory")
    started = datetime.now(UTC).isoformat()
    inputs = load_cached(root, source)
    if (
        type(seed) is not int
        or seed != inputs.prepared.experiment.config.evaluation.bootstrap_seed
    ):
        raise ValueError("bootstrap seed must match the frozen configuration")
    tracked = dict(inputs.bound_files)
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
        tracked[name] = sha256(root / name)
    metrics, comparison, tokens, sentences, units = calculate(inputs, root, source)
    html = render_report(metrics, comparison, sentences, str(source.relative_to(root)))
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("metrics.json", metrics), ("comparison.json", comparison)):
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    for name, rows in (
        ("tokens.jsonl", [asdict(token) for token in tokens]),
        ("units.jsonl", units),
    ):
        with (output / name).open("xb") as stream:
            for row in rows:
                stream.write(jsonl_bytes(row))
    with (output / "comparison.uk.html").open("x", encoding="utf-8") as stream:
        stream.write(html)
    for name, digest in tracked.items():
        if sha256(root / name) != digest:
            raise ValueError(f"input/source changed during analysis: {name}")
    filenames = (
        "metrics.json",
        "comparison.json",
        "tokens.jsonl",
        "units.jsonl",
        "comparison.uk.html",
    )
    completion = {
        "schema_version": 1,
        "status": "complete",
        "stage": "cached_analysis",
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "source_comparison": str(source.relative_to(root)),
        "source_sha256": tracked,
        "outputs": {name: sha256(output / name) for name in filenames},
        "sentence_count": len(sentences),
        "token_count": len(tokens),
        "environment": {
            "python_version": platform.python_version(),
            "dependency_versions": dict(dependency_versions()),
        },
        "inference_performed": False,
        "annotations_changed": False,
    }
    with (output / "completion.json").open("x", encoding="utf-8") as stream:
        json.dump(completion, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return output

"""Publish fresh offline report snapshots from validated frozen experiments."""

import hashlib
import html
import json
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, cast
from uuid import uuid4

from crf.calibration import CalibrationSentence, calibration_report
from crf.data.conllu import iter_gold_records
from crf.data.identity import parse_input_identity
from crf.evaluation import validate_metric_report
from crf.experiments import load_development
from crf.final_evaluation import _load_core, _validate_final
from crf.metrics import SELECTION_METRICS, balanced_metrics
from crf.models.bundles import load_bundle
from crf.models.confidence import score_sentence
from crf.predictions import parse_prediction
from crf.utils.artifacts import publish_bytes
from crf.utils.resources import MemoryMonitor
from crf.utils.serialization import json_bytes, loads_json


def render_html(data: dict[str, Any]) -> str:
    """Embed escaped JSON and local assets into one portable HTML document."""
    payload = (
        json.dumps(data, ensure_ascii=False, allow_nan=False)
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )
    assets = Path(__file__).with_name("assets")
    css = (assets / "experiment_report.css").read_text(encoding="utf-8")
    js = (assets / "experiment_report.js").read_text(encoding="utf-8")
    title = html.escape(f"Звіт експерименту {data['run_id']}")
    return f"""<!doctype html>
<html lang="uk">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>{css}</style>
<main>
<h1>{title}</h1>
<p id="provenance">
</p>
<p>Accuracy — частка правильних токенів. Macro-F1 — середнє F1 тегів. MCC — узгодженість прогнозу й еталона з урахуванням розподілів класів. Balanced accuracy — середній recall класів з еталонною підтримкою. Adjusted BA — той самий показник із нулем на рівні випадкового прогнозу.</p>
<h2>Метрики моделей</h2>
<div class="scroll">
<table id="models">
</table>
</div>
<p id="comparison">
</p>
<h2>Пошук гіперпараметрів на validation</h2>
<p>Альтернативні переможці описують наявні кандидати. Збережений вибір моделі наведено вище.</p>
<label>Метрика <select id="metric">
</select>
</label>
<label>Етап / поріг <select id="stage">
</select>
</label>
<p id="winner">
</p>
<div id="grid">
</div>
<div class="scroll">
<table id="trials">
</table>
</div>
<h2>Покласові результати та матриця плутанини</h2>
<label>Модель <select id="model">
</select>
</label>
<label>Матриця <select id="normalization">
<option value="count">Кількість</option>
<option value="rate">Частка від еталонного тегу</option>
</select>
</label>
<div class="scroll">
<table id="tags">
</table>
</div>
<div class="scroll">
<table id="matrix">
</table>
</div>
<h2>Калібрування впевненості</h2>
<p>Кожна точка зіставляє середню впевненість із часткою правильних прогнозів. Нижче діагоналі — надмірна впевненість. Групи з менш ніж 30 прикладами мають обмежену підтримку. Тестові криві є описовими. Калібрування на UD не встановлює точність на UberText.</p>
<label>Дані / модель <select id="calibration">
</select>
</label>
<label>Прогнозований тег <select id="tag">
</select>
</label>
<label>Діапазон <select id="zoom">
<option value="0">0–1</option>
<option value="0.9">0.90–1.00</option>
</select>
</label>
<div class="charts">
<figure>
<figcaption>Впевненість і правильність</figcaption>
<div id="reliability">
</div>
</figure>
<figure>
<figcaption>Розподіл впевненості</figcaption>
<div id="histogram">
</div>
</figure>
<figure>
<figcaption>Precision залежно від збереженої частки токенів</figcaption>
<div id="coverage">
</div>
</figure>
</div>
<div class="scroll">
<table id="bins">
</table>
</div>
<h3>Пороги та цілі речення</h3>
<p>Токен зберігається разом із реченням, лише якщо всі токени проходять поріг. Нульова вибірка має невизначену точність.</p>
<div class="scroll">
<table id="thresholds">
</table>
</div>
<footer>Повні значення, підтримка класів та ідентичності джерел містяться у summary.json, calibration.json і manifest.json поруч зі звітом.</footer>
</main>
<script type="application/json" id="data">{payload}</script>
<script>{js}</script>
</html>"""


def create_report(root: Path, run_id: str, stage: str) -> Path:
    """Validate sources, compute diagnostics and publish one no-clobber snapshot."""
    if stage not in ("development", "evaluation"):
        raise ValueError("Unknown report stage")
    root = root.resolve()
    experiment = load_development(root, run_id)
    config = experiment.config
    directory = root / "reports" / run_id
    sources: dict[str, str] = {}

    def read(path: Path) -> Any:
        encoded = path.read_bytes()
        sources[path.relative_to(root).as_posix()] = hashlib.sha256(encoded).hexdigest()
        return loads_json(encoded)

    for name in ("run.json", "effective_config.json", "inputs.jsonl", "trials.jsonl"):
        path = directory / name
        sources[path.relative_to(root).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    read(root / "models" / run_id / "selected.json")
    trials = []
    for line in (directory / "trials.jsonl").read_text(encoding="utf-8").splitlines():
        trial = cast(dict[str, Any], loads_json(line))
        cid = trial["model_ref"]["candidate_id"]
        report = read(directory / "validation" / cid / "metrics.json")
        validate_metric_report(report, config)
        scores = dict(report["models"][cid])
        scores.update(balanced_metrics(scores["confusion_matrix"]))
        trials.append(
            dict(
                trial_id=trial["trial_id"],
                candidate_id=cid,
                stage=trial["stage"],
                threshold=trial["threshold"],
                c1=trial["crf_parameters"]["c1"],
                c2=trial["crf_parameters"]["c2"],
                **scores,
            )
        )
    selected = {
        role: getattr(experiment.selection, role).candidate_id
        for role in ("gate", "final", "gold_control")
    }
    models = {
        role: next(t for t in trials if t["candidate_id"] == cid)
        for role, cid in selected.items()
    }
    inputs = [
        parse_input_identity(loads_json(line), config)
        for line in (directory / "inputs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    validation = list(iter_gold_records(inputs[1], config, root))
    ref = experiment.selection.gate
    bundle_dir = root / "models" / run_id / "candidates" / ref.candidate_id
    with MemoryMonitor(config.resources.memory_budget_mib) as monitor:
        bundle = load_bundle(
            bundle_dir,
            repository_root=root,
            expected_run_id=run_id,
            expected_candidate_id=ref.candidate_id,
            expected_model_sha256=ref.model_sha256,
            expected_metadata_sha256=ref.metadata_sha256,
            monitor=monitor,
        )
        sentences = []
        try:
            for record in validation:
                confidence = score_sentence(
                    record.feature_forms,
                    model=bundle.model,
                    config=config,
                    monitor=monitor,
                )
                sentences.append(
                    CalibrationSentence(
                        confidence.labels,
                        confidence.token_confidences,
                        record.target_labels,
                    )
                )
        finally:
            bundle.close()
    monitor.ensure_success()
    # Verify the diagnostic inference reproduces the frozen gate's predictions.
    inventory = list(config.target_inventory)
    matrix = [[0] * len(inventory) for _ in inventory]
    for sentence in sentences:
        for gold, pred in zip(sentence.gold, sentence.predicted, strict=True):
            matrix[inventory.index(gold)][inventory.index(pred)] += 1
    if matrix != models["gate"]["confusion_matrix"]:
        raise ValueError("Calibration predictions disagree with frozen gate")
    calibration = {
        "val_gold / gate": calibration_report(
            sentences, inventory, config.self_training.thresholds
        )
    }
    comparison = None
    if stage == "evaluation":
        completion = read(directory / "evaluation" / "completion.json")
        if completion["status"] != "complete":
            raise ValueError("Evaluation is incomplete")
        with MemoryMonitor(config.resources.memory_budget_mib) as cache_monitor:
            core = _load_core(experiment, root)
            _validate_final(completion, core, root, cache_monitor)
        cache_monitor.ensure_success()
        test_metrics = read(directory / "evaluation" / "metrics.json")
        validate_metric_report(test_metrics, config, split="test_gold")
        models = test_metrics["models"]
        gold_records = list(
            iter_gold_records(inputs[2], config, root, final_evaluation=True)
        )
        for role, model in models.items():
            model.update(balanced_metrics(model["confusion_matrix"]))
            path = directory / "evaluation" / f"{role}.jsonl"
            encoded = path.read_bytes()
            sources[path.relative_to(root).as_posix()] = hashlib.sha256(
                encoded
            ).hexdigest()
            predictions = [
                parse_prediction(loads_json(line), config)
                for line in encoded.splitlines()
            ]
            test_sentences = []
            for rec, prediction in zip(gold_records, predictions, strict=True):
                if prediction.sentence_id != rec.sentence_id:
                    raise ValueError("Calibration sentence alignment mismatch")
                test_sentences.append(
                    CalibrationSentence(
                        prediction.predicted_labels,
                        prediction.token_confidences,
                        rec.target_labels,
                    )
                )
            calibration[f"test_gold / {role}"] = calibration_report(
                test_sentences, inventory, config.self_training.thresholds
            )
        comparison = read(directory / "evaluation" / "comparison.json")
        for name, digest in completion["outputs"].items():
            path = directory / "evaluation" / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Completed evaluation source changed: {name}")
    data = dict(
        run_id=run_id,
        stage=stage,
        split="val_gold" if stage == "development" else "test_gold",
        selection_metric=config.training.selection_metric,
        selected=selected,
        inventory=inventory,
        models=models,
        trials=trials,
        calibration=calibration,
        comparison=comparison,
        metrics=list(SELECTION_METRICS) + ["adjusted_balanced_accuracy"],
    )
    output = directory / "human" / uuid4().hex
    files = {
        "summary.json": json_bytes(
            {k: v for k, v in data.items() if k != "calibration"}
        ),
        "calibration.json": json_bytes(calibration),
        "index.uk.html": render_html(data).encode("utf-8"),
    }
    # Guard against sources changing while inference/report generation was running.
    for name, digest in sources.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Report source changed: {name}")
    for name, content in files.items():
        publish_bytes(
            output / name,
            content,
            root,
            validate=partial(_validate_stream, expected=content),
        )
    manifest = dict(
        schema_version=1,
        run_id=run_id,
        stage=stage,
        status="complete",
        sources=sources,
        outputs={
            name: hashlib.sha256(content).hexdigest() for name, content in files.items()
        },
    )
    content = json_bytes(manifest)
    publish_bytes(
        output / "manifest.json",
        content,
        root,
        validate=lambda stream: _validate_bytes(stream.read(), content),
    )
    return output / "index.uk.html"


def _validate_bytes(actual: bytes, expected: bytes) -> None:
    if actual != expected:
        raise ValueError("Report publication changed")


def _validate_stream(stream: BinaryIO, *, expected: bytes) -> None:
    _validate_bytes(stream.read(), expected)

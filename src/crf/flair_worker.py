"""CPU prediction worker using only label-free, already-normalized JSONL input."""

import hashlib
import importlib.metadata
import json
import logging
import platform
from datetime import UTC, datetime
from pathlib import Path

from crf.external_flair import (
    FLAIR_REVISION,
    MODEL_SHA256,
    SmokeCase,
    load_runtime,
    validate_prediction,
)
from crf.flair_wire import WirePrediction, decode_line, parse_sentence

logger = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def predict_file(
    model: Path, inputs: Path, output: Path, root: Path, seed: int
) -> None:
    """Predict each full sentence once, publishing worker metadata last."""
    report_path = output.parent / "worker.json"
    if output.exists() or report_path.exists():
        raise ValueError("worker outputs already exist")
    input_sha = sha256(inputs)
    started = datetime.now(UTC).isoformat()
    tagger, sentence_type, torch = load_runtime(model, seed)
    sentence_count = token_count = 0
    seen: set[str] = set()
    with (
        inputs.open(encoding="utf-8") as stream,
        output.open("x", encoding="utf-8") as target,
    ):
        for ordinal, line in enumerate(stream, 1):
            item = parse_sentence(decode_line(line))
            if item.sentence_ordinal != ordinal or item.sentence_id in seen:
                raise ValueError("worker input order/identity mismatch")
            seen.add(item.sentence_id)
            sentence = sentence_type(list(item.normalized_forms), use_tokenizer=False)
            tagger.predict(sentence, embedding_storage_mode="none", verbose=False)
            validated = validate_prediction(
                SmokeCase(item.sentence_id, item.original_forms),
                item.normalized_forms,
                sentence,
                tagger.label_type,
            )
            prediction = WirePrediction(
                item, validated.predicted_labels, validated.scores
            )
            target.write(
                json.dumps(prediction.to_dict(), ensure_ascii=False, allow_nan=False)
                + "\n"
            )
            sentence_count += 1
            token_count += len(item.token_ids)
            if sentence_count % 100 == 0:
                logger.info(
                    "Predicted %d sentences / %d tokens", sentence_count, token_count
                )
    if not sentence_count or sha256(inputs) != input_sha:
        raise ValueError("empty or changed worker input")
    packages = {
        dist.metadata["Name"]: dist.version
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    }
    source_paths = (
        "src/crf/flair_worker.py",
        "src/crf/flair_wire.py",
        "src/crf/external_flair.py",
        "scripts/flair_predict.py",
    )
    report = {
        "schema_version": 1,
        "status": "complete",
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "model_repository": "lang-uk/flair-uk-pos",
        "model_revision": FLAIR_REVISION,
        "model_sha256": MODEL_SHA256,
        "seed": seed,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "sentence_count": sentence_count,
        "token_count": token_count,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": dict(sorted(packages.items())),
        "input_sha256": input_sha,
        "predictions_sha256": sha256(output),
        "worker_lock_sha256": sha256(root / "tools/flair/uv.lock"),
        "source_sha256": {name: sha256(root / name) for name in source_paths},
        "normalization": "provided by core; no worker renormalization",
        "confidence_semantics": "native Flair selected-label score; not mapped or calibrated",
    }
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    logger.info("Completed %d sentences / %d tokens", sentence_count, token_count)

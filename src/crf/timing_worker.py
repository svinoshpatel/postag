"""Sequential CPU timing worker; syntax supports the isolated Python 3.12 runtime."""

import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any

from crf.data.normalization import normalize_forms
from crf.external_flair import UPOS, load_runtime
from crf.flair_wire import decode_line, parse_sentence
from crf.flair_worker import sha256


def crf_prediction(
    model: Any, payload: list[Any], confidence: bool
) -> tuple[list[list[str]], list[list[float]]]:
    labels = [list(tags) for tags in model.predict(payload)]
    if not confidence:
        return labels, []
    marginals = model.predict_marginals(payload)
    scores = [
        [float(row[tag]) for row, tag in zip(sentence, tags, strict=True)]
        for sentence, tags in zip(marginals, labels, strict=True)
    ]
    return labels, scores


def run_worker(kind: str, root: Path, directory: Path, trial: int, seed: int) -> None:
    inputs = [
        parse_sentence(decode_line(line))
        for line in (directory / "sample.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    if not inputs or len({s.sentence_id for s in inputs}) != len(inputs):
        raise ValueError("empty or duplicate timing inputs")
    for item in inputs:
        if normalize_forms(item.original_forms) != item.normalized_forms:
            raise ValueError("runtime normalization differs from frozen core forms")
    psutil = importlib.import_module("psutil")
    process = psutil.Process()
    start_import = time.perf_counter_ns()
    config = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    confidence = config.get("confidence_mode", "tags_only") == "tags_and_scores"
    feature_fn: Any = None
    if kind == "crf":
        bundles = importlib.import_module("crf.models.bundles")
        features = importlib.import_module("crf.features.surface")
        resources = importlib.import_module("crf.utils.resources")
        feature_fn = features.sentence_features
    elif kind == "flair":
        importlib.import_module("torch")
        importlib.import_module("flair.models")
    else:
        raise ValueError("unknown benchmark model")
    import_seconds = (time.perf_counter_ns() - start_import) / 1e9
    start_load = time.perf_counter_ns()
    if kind == "crf":
        ref = config["crf_model_ref"]
        with resources.MemoryMonitor(
            8192, sampler=lambda: process.memory_info().rss
        ) as monitor:
            loaded = bundles.load_bundle(
                root / config["crf_model_path"],
                expected_model_sha256=ref["model_sha256"],
                expected_metadata_sha256=ref["metadata_sha256"],
                monitor=monitor,
            )
        monitor.ensure_success()
        model = loaded.model
        sentence_type: Any = None
    else:
        model, sentence_type, _ = load_runtime(root / config["flair_model_path"], seed)
    load_seconds = (time.perf_counter_ns() - start_load) / 1e9
    rss_loaded = process.memory_info().rss
    order = list(inputs)
    random.Random(seed + trial).shuffle(order)
    settings = [
        (mode, size) for mode in ("prepared", "from_tokens") for size in (1, 16)
    ]
    random.Random(seed + trial).shuffle(settings)
    rows: list[dict[str, Any]] = []

    def prepare_batch(batch: list[Any], normalized: bool) -> list[Any]:
        forms = [
            s.normalized_forms if normalized else normalize_forms(s.original_forms)
            for s in batch
        ]
        return (
            [feature_fn(f) for f in forms]
            if kind == "crf"
            else [sentence_type(list(f), use_tokenizer=False) for f in forms]
        )

    def predict(payload: list[Any]) -> tuple[list[list[str]], list[list[float]]]:
        if kind == "crf":
            return crf_prediction(model, payload, confidence)
        model.predict(
            payload, mini_batch_size=16, embedding_storage_mode="none", verbose=False
        )
        labels = [
            [token.get_label(model.label_type).value for token in sentence]
            for sentence in payload
        ]
        scores = (
            [
                [float(token.get_label(model.label_type).score) for token in sentence]
                for sentence in payload
            ]
            if confidence
            else []
        )
        return labels, scores

    for mode, size in settings:
        batches = [order[i : i + size] for i in range(0, len(order), size)]
        predict(prepare_batch(batches[0], False))  # excluded warm-up request
        gc.collect()  # excluded, once per setting; normal GC remains enabled
        for number, batch in enumerate(batches):
            payload = prepare_batch(batch, True) if mode == "prepared" else None
            start = time.perf_counter_ns()
            if payload is None:
                payload = prepare_batch(batch, False)
            labels, scores = predict(payload)
            duration = time.perf_counter_ns() - start
            if len(labels) != len(batch) or any(
                len(tags) != len(item.token_ids)
                for tags, item in zip(labels, batch, strict=True)
            ):
                raise ValueError("timed inference changed token counts")
            if any(tag not in UPOS | {"FUNC"} for tags in labels for tag in tags):
                raise ValueError("invalid timed prediction label")
            if confidence and (
                len(scores) != len(labels)
                or any(
                    len(values) != len(tags)
                    or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
                    for values, tags in zip(scores, labels, strict=True)
                )
            ):
                raise ValueError("invalid timed confidence scores")
            if kind == "flair" and any(
                tuple(token.text for token in sentence) != item.normalized_forms
                for sentence, item in zip(payload, batch, strict=True)
            ):
                raise ValueError("timed Flair inference changed token forms")
            rows.append(
                {
                    "model": kind,
                    "confidence_mode": "tags_and_scores" if confidence else "tags_only",
                    "score_sha256": hashlib.sha256(
                        json.dumps(scores).encode()
                    ).hexdigest()
                    if confidence
                    else None,
                    "trial": trial,
                    "mode": mode,
                    "batch_size": size,
                    "request": number,
                    "sentence_ids": [s.sentence_id for s in batch],
                    "sentence_lengths": [len(s.token_ids) for s in batch],
                    "tokens": sum(len(s.token_ids) for s in batch),
                    "duration_ns": duration,
                    "prediction_sha256": hashlib.sha256(
                        json.dumps(labels, ensure_ascii=False).encode()
                    ).hexdigest(),
                }
            )
    high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "status": "complete",
        "model": kind,
        "confidence_mode": "tags_and_scores" if confidence else "tags_only",
        "trial": trial,
        "seed": seed,
        "import_seconds": import_seconds,
        "verified_load_seconds": load_seconds,
        "rss_loaded_bytes": rss_loaded,
        "peak_process_rss_bytes": high if sys.platform == "darwin" else high * 1024,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "processor": platform.processor(),
        "versions": {
            d.metadata["Name"]: d.version
            for d in importlib.metadata.distributions()
            if d.metadata["Name"]
        },
        "sample_sha256": sha256(directory / "sample.jsonl"),
        "protocol_sha256": sha256(directory / "protocol.json"),
        "requests": rows,
    }
    with (directory / f"{kind}-{trial}.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")

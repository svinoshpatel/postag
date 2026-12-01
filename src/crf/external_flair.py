"""Small, isolated Flair compatibility check; this module supports Python 3.12."""

import hashlib
import importlib
import importlib.metadata
import json
import logging
import math
import platform
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PosixPath
from typing import Any
from unittest.mock import patch

from crf.data.normalization import normalize_forms

logger = logging.getLogger(__name__)
FLAIR_REVISION = "ae81f190427c6b667a1c6ea86353349f971d50e6"
MODEL_SHA256 = "8ebf1aeeb3957e24f390117523558e844c91a135514586d641069554a19f5e54"
MODEL_BYTES = 81324806
# The main labels module uses Python 3.14 deferred class annotations. Keep the
# worker's standard UD wire inventory independent; an offline test checks parity.
UPOS = frozenset(
    "ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split()
)


@dataclass(frozen=True)
class SmokeCase:
    case_id: str
    original_forms: tuple[str, ...]


@dataclass(frozen=True)
class FlairPrediction:
    case_id: str
    original_forms: tuple[str, ...]
    normalized_forms: tuple[str, ...]
    predicted_labels: tuple[str, ...]
    scores: tuple[float, ...]


def smoke_cases() -> tuple[SmokeCase, ...]:
    """Hand-written inputs exercise alignment, without gold labels or test access."""
    return (
        SmokeCase("simple", ("Кіт", "спить", ".")),
        SmokeCase("punctuation", ("«", "Привіт", ",", "світе", "!", "»", "(", ")")),
        SmokeCase(
            "hyphens", ("Все-таки", "це", "північно", "-", "східний", "вітер", ".")
        ),
        SmokeCase("apostrophes", ("Мар’яна", "памʼятає", "п'ять", "імен", ".")),
        SmokeCase("single", ("Україна",)),
        SmokeCase("repeated", ("так", "так", "ні", "так", ".")),
        SmokeCase("long", ("Кіт", "бачить", "дерево", ",") * 75 + ("кінець", ".")),
    )


def verify_checkpoint(path: Path) -> str:
    """Check exact pinned bytes before any third-party model deserialization."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    if size != MODEL_BYTES or digest.hexdigest() != MODEL_SHA256:
        raise ValueError("Flair checkpoint does not match the pinned size and SHA-256")
    return digest.hexdigest()


def validate_prediction(
    case: SmokeCase, forms: Sequence[str], sentence: Any, label_type: str
) -> FlairPrediction:
    """Fail rather than silently align changed words or incomplete predictions."""
    if tuple(token.text for token in sentence) != tuple(forms):
        raise ValueError(f"{case.case_id}: Flair changed token forms or order")
    labels: list[str] = []
    scores: list[float] = []
    for token in sentence:
        annotations = token.get_labels(label_type)
        if len(annotations) != 1 or annotations[0].value not in UPOS:
            raise ValueError(f"{case.case_id}: expected exactly one native UPOS label")
        score = float(annotations[0].score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{case.case_id}: invalid prediction score")
        labels.append(annotations[0].value)
        scores.append(score)
    return FlairPrediction(
        case.case_id, case.original_forms, tuple(forms), tuple(labels), tuple(scores)
    )


def predict_cases(tagger: Any, sentence_type: Any) -> tuple[FlairPrediction, ...]:
    """Always construct fresh pretokenized inputs; retain every input token."""
    predictions: list[FlairPrediction] = []
    for case in smoke_cases():
        forms = normalize_forms(case.original_forms)
        sentence = sentence_type(list(forms), use_tokenizer=False)
        tagger.predict(sentence, embedding_storage_mode="none", verbose=False)
        predictions.append(
            validate_prediction(case, forms, sentence, tagger.label_type)
        )
    return tuple(predictions)


def load_runtime(model: Path, seed: int) -> tuple[Any, Any, Any]:
    """Load only the verified legacy model with fixed CPU execution settings."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    verify_checkpoint(model)
    # Import only in the worker environment; core tests use dependency-free fakes.
    torch = importlib.import_module("torch")
    flair: Any = importlib.import_module("flair")
    configure_worker_logging()
    sentence_type = importlib.import_module("flair.data").Sentence
    tagger_type = importlib.import_module("flair.models").SequenceTagger
    flair.device = torch.device("cpu")
    torch.set_num_threads(1)
    flair.set_seed(seed)
    logger.info("Loading verified Flair checkpoint on CPU")
    # This verified legacy checkpoint pickles WindowsPath metadata. The alias
    # is limited to single-threaded loading and is restored on every exit.
    compatibility = (
        patch("pathlib.WindowsPath", PosixPath)
        if sys.platform != "win32"
        else nullcontext()
    )
    with compatibility:
        tagger = tagger_type.load(model)
    tagger.eval()
    return tagger, sentence_type, torch


def run_smoke(model: Path, output: Path, root: Path, seed: int = 42) -> Path:
    """Run a CPU-only smoke check and publish a fresh, self-describing report."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    output = output.resolve()
    if (
        output.parent != (root.resolve() / "reports").resolve()
        or not output.name.startswith("comparison-")
        or output.exists()
    ):
        raise ValueError("output must be a fresh reports/comparison-<id> directory")
    checksum = verify_checkpoint(model)
    tagger, sentence_type, torch = load_runtime(model, seed)
    first = predict_cases(tagger, sentence_type)
    second = predict_cases(tagger, sentence_type)
    if first != second:
        raise ValueError("fresh repeated smoke predictions differ")
    packages = {
        dist.metadata["Name"]: dist.version
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    }
    payload = "".join(
        json.dumps(asdict(item), ensure_ascii=False, allow_nan=False) + "\n"
        for item in first
    )
    report = {
        "schema_version": 1,
        "status": "complete",
        "finished_at": datetime.now(UTC).isoformat(),
        "scope": "synthetic smoke only; no test corpus or accuracy evaluation",
        "model_repository": "lang-uk/flair-uk-pos",
        "model_revision": FLAIR_REVISION,
        "model_sha256": checksum,
        "model_size_bytes": MODEL_BYTES,
        "seed": seed,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "normalizer_version": 1,
        "case_count": len(first),
        "token_count": sum(len(item.original_forms) for item in first),
        "longest_sentence_tokens": max(len(item.original_forms) for item in first),
        "fresh_repeat_identical": True,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": dict(sorted(packages.items())),
        "worker_lock_sha256": hashlib.sha256(
            (root / "tools/flair/uv.lock").read_bytes()
        ).hexdigest(),
        "source_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                root / "src/crf/external_flair.py",
                root / "src/crf/data/normalization.py",
                root / "scripts/flair_smoke.py",
            )
        },
        "predictions_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "smoke-predictions.jsonl").open("x", encoding="utf-8") as stream:
        stream.write(payload)
    with (output / "smoke.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        stream.write("\n")
    return output


def configure_worker_logging() -> None:
    """Keep both core diagnostics and Flair's own handlers on stderr."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    flair_logger = logging.getLogger("flair")
    flair_logger.handlers.clear()
    flair_logger.propagate = True

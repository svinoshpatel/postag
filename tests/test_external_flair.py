"""Offline wire/alignment checks; no Flair, downloads, model or corpus needed."""

import hashlib
import pathlib
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from crf import external_flair as worker
from crf.data.labels import UPOS


@dataclass(frozen=True)
class FakeLabel:
    value: str
    score: float


@dataclass(frozen=True)
class FakeToken:
    text: str
    annotations: tuple[FakeLabel, ...] = (FakeLabel("NOUN", 0.75),)

    def get_labels(self, label_type: str) -> list[FakeLabel]:
        assert label_type == "upos"
        return list(self.annotations)


def test_worker_inventory_matches_core() -> None:
    assert worker.UPOS == UPOS


@pytest.mark.parametrize("forms", [("а",), ("а", "а"), ("а", "б", "в")])
def test_preserves_one_prediction_per_supplied_word(forms: tuple[str, ...]) -> None:
    case = worker.SmokeCase("example", forms)
    result = worker.validate_prediction(
        case, forms, [FakeToken(form) for form in forms], "upos"
    )
    assert result.normalized_forms == forms
    assert result.predicted_labels == ("NOUN",) * len(forms)
    assert result.scores == (0.75,) * len(forms)


@pytest.mark.parametrize("actual", [("б", "а"), ("а",), ("а", "б", "в"), ("а", "Б")])
def test_rejects_reordered_missing_extra_or_changed_tokens(
    actual: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError, match="changed token"):
        worker.validate_prediction(
            worker.SmokeCase("bad", ("а", "б")),
            ("а", "б"),
            [FakeToken(form) for form in actual],
            "upos",
        )


@pytest.mark.parametrize(
    "annotations",
    [
        (),
        (FakeLabel("FUNC", 1.0),),
        (FakeLabel("", 1.0),),
        (FakeLabel("NOUN", 0.5), FakeLabel("VERB", 0.5)),
    ],
)
def test_rejects_missing_invalid_or_multiple_labels(
    annotations: tuple[FakeLabel, ...],
) -> None:
    with pytest.raises(ValueError, match="exactly one native UPOS"):
        worker.validate_prediction(
            worker.SmokeCase("bad", ("а",)),
            ("а",),
            [FakeToken("а", annotations)],
            "upos",
        )


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.01, 1.01])
def test_rejects_invalid_scores(score: float) -> None:
    with pytest.raises(ValueError, match="invalid prediction score"):
        worker.validate_prediction(
            worker.SmokeCase("bad", ("а",)),
            ("а",),
            [FakeToken("а", (FakeLabel("NOUN", score),))],
            "upos",
        )


@pytest.mark.parametrize("score", [0.0, 1.0])
def test_accepts_boundary_scores(score: float) -> None:
    result = worker.validate_prediction(
        worker.SmokeCase("boundary", ("а",)),
        ("а",),
        [FakeToken("а", (FakeLabel("NOUN", score),))],
        "upos",
    )
    assert result.scores == (score,)


def test_checkpoint_bytes_must_match_before_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.bin"
    path.write_bytes(b"small deterministic checkpoint")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(worker, "MODEL_BYTES", path.stat().st_size)
    monkeypatch.setattr(worker, "MODEL_SHA256", expected)
    assert worker.verify_checkpoint(path) == expected
    path.write_bytes(b"corrupted but same byte length")
    with pytest.raises(ValueError, match="pinned size and SHA-256"):
        worker.run_smoke(path, tmp_path / "reports/comparison-invalid", tmp_path)
    assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize("seed", [-1, 2**32, True])
def test_invalid_seed_fails_before_loading(tmp_path: Path, seed: int) -> None:
    with pytest.raises(ValueError, match="seed"):
        worker.run_smoke(
            tmp_path / "missing", tmp_path / "reports/comparison-a", tmp_path, seed
        )


def test_output_protection_before_loading(tmp_path: Path) -> None:
    existing = tmp_path / "reports/comparison-existing"
    existing.mkdir(parents=True)
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    for output in [
        existing,
        tmp_path / "data/raw/anything",
        tmp_path / "reports/other",
    ]:
        with pytest.raises(ValueError, match="fresh reports"):
            worker.run_smoke(tmp_path / "missing", output, tmp_path)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_smoke_uses_fresh_pretokenized_sentences() -> None:
    # Fake inference checks the API boundary only; real inference is separately recorded.
    sentences: list[list[FakeToken]] = []

    def sentence_type(forms: list[str], *, use_tokenizer: bool) -> list[FakeToken]:
        assert use_tokenizer is False
        result = [FakeToken(form) for form in forms]
        sentences.append(result)
        return result

    class FakeTagger:
        label_type = "upos"

        def predict(self, sentence: Any, **kwargs: Any) -> None:
            assert kwargs["embedding_storage_mode"] == "none"

    first = worker.predict_cases(FakeTagger(), sentence_type)
    second = worker.predict_cases(FakeTagger(), sentence_type)
    assert first == second
    assert len(sentences) == 2 * len(first)
    assert all(
        a is not b
        for a, b in zip(sentences[: len(first)], sentences[len(first) :], strict=True)
    )
    assert max(len(row.normalized_forms) for row in first) > 256
    apostrophes = next(row for row in first if row.case_id == "apostrophes")
    assert apostrophes.normalized_forms[:2] == ("Мар'яна", "пам'ятає")


@pytest.mark.parametrize("load_fails", [False, True])
def test_legacy_path_alias_is_restored_and_failure_does_not_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_fails: bool
) -> None:
    original = pathlib.WindowsPath
    model = tmp_path / "model.bin"
    model.write_bytes(b"verified fixture")
    monkeypatch.setattr(worker, "MODEL_BYTES", model.stat().st_size)
    monkeypatch.setattr(
        worker, "MODEL_SHA256", hashlib.sha256(model.read_bytes()).hexdigest()
    )
    torch = SimpleNamespace(
        device=lambda name: name,
        set_num_threads=lambda count: None,
        get_num_threads=lambda: 1,
    )
    flair = SimpleNamespace(set_seed=lambda seed: None)

    def load(path: Path) -> Any:
        assert path == model
        if sys.platform != "win32":
            assert pathlib.WindowsPath is pathlib.PosixPath
        if load_fails:
            raise RuntimeError("fixture load failure")
        return Mock()

    modules = {
        "pathlib": pathlib,
        "torch": torch,
        "flair": flair,
        "flair.data": SimpleNamespace(Sentence=Mock()),
        "flair.models": SimpleNamespace(SequenceTagger=SimpleNamespace(load=load)),
    }
    monkeypatch.setattr(worker.importlib, "import_module", modules.__getitem__)
    monkeypatch.setattr(worker.importlib.metadata, "distributions", lambda: [])
    prediction = worker.FlairPrediction("fixture", ("а",), ("а",), ("NOUN",), (1.0,))
    monkeypatch.setattr(
        worker, "predict_cases", lambda tagger, sentence_type: (prediction,)
    )
    for name in [
        "tools/flair/uv.lock",
        "src/crf/external_flair.py",
        "src/crf/data/normalization.py",
        "scripts/flair_smoke.py",
    ]:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("fixture", encoding="utf-8")
    output = tmp_path / "reports/comparison-fixture"
    if load_fails:
        with pytest.raises(RuntimeError, match="fixture load failure"):
            worker.run_smoke(model, output, tmp_path)
        assert not output.exists()
    else:
        assert worker.run_smoke(model, output, tmp_path) == output
        assert (output / "smoke.json").exists()
    assert pathlib.WindowsPath is original

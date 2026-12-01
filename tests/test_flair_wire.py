"""Protocol fixtures assert external-worker boundaries without model dependencies."""

from dataclasses import replace
from typing import Any

import pytest

from crf.flair_wire import (
    WirePrediction,
    WireSentence,
    decode_line,
    parse_prediction,
    parse_sentence,
)


@pytest.fixture
def sentence() -> WireSentence:
    return WireSentence("a" * 64, 1, (1, 2), ("Кіт", "спить"), ("Кіт", "спить"))


def test_wire_roundtrip_is_label_free(sentence: WireSentence) -> None:
    raw = sentence.to_dict()
    assert set(raw) == {
        "sentence_id",
        "sentence_ordinal",
        "token_ids",
        "original_forms",
        "normalized_forms",
    }
    assert parse_sentence(raw) == sentence
    prediction = WirePrediction(sentence, ("NOUN", "VERB"), (0.0, 1.0))
    assert parse_prediction(prediction.to_dict(), sentence) == prediction


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_labels", ["NOUN", "VERB"]),
        ("lemma", ["кіт", "спати"]),
        ("sentence_id", "not-an-id"),
        ("sentence_ordinal", True),
        ("token_ids", [1, 1]),
        ("token_ids", [True, 2]),
        ("original_forms", ["Кіт"]),
        ("normalized_forms", ["", "спить"]),
    ],
)
def test_reject_invalid_or_annotated_inputs(
    sentence: WireSentence, field: str, value: Any
) -> None:
    raw = sentence.to_dict()
    raw[field] = value
    with pytest.raises(ValueError):
        parse_sentence(raw)


@pytest.mark.parametrize(
    "field,value",
    [
        ("native_labels", ["NOUN"]),
        ("native_labels", ["NOUN", "FUNC"]),
        ("native_scores", [0.5]),
        ("native_scores", [True, 0.5]),
        ("native_scores", [float("nan"), 0.5]),
        ("native_scores", [float("inf"), 0.5]),
        ("native_scores", [-0.1, 0.5]),
        ("native_scores", [0.5, 1.1]),
        ("sentence_ordinal", 2),
        ("normalized_forms", ["спить", "Кіт"]),
    ],
)
def test_prediction_rejects_misalignment_and_invalid_native_values(
    sentence: WireSentence, field: str, value: Any
) -> None:
    raw = WirePrediction(sentence, ("NOUN", "VERB"), (0.5, 0.5)).to_dict()
    raw[field] = value
    with pytest.raises(ValueError):
        parse_prediction(raw, sentence)


def test_duplicate_key_and_nonfinite_json_are_rejected() -> None:
    for line in ['{"a": 1, "a": 2}', '{"score": NaN}', '{"score": Infinity}']:
        with pytest.raises(ValueError):
            decode_line(line)


def test_same_words_with_different_identity_do_not_match(
    sentence: WireSentence,
) -> None:
    raw = WirePrediction(
        replace(sentence, sentence_id="b" * 64), ("NOUN", "VERB"), (1.0, 1.0)
    ).to_dict()
    with pytest.raises(ValueError, match="identity/forms/order"):
        parse_prediction(raw, sentence)

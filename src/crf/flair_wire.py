"""Strict label-free interchange for the isolated Python 3.12 Flair worker."""

import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any

from crf.external_flair import UPOS


@dataclass(frozen=True)
class WireSentence:
    sentence_id: str
    sentence_ordinal: int
    token_ids: tuple[int, ...]
    original_forms: tuple[str, ...]
    normalized_forms: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for key in ("token_ids", "original_forms", "normalized_forms"):
            result[key] = list(result[key])
        return result


@dataclass(frozen=True)
class WirePrediction:
    sentence: WireSentence
    native_labels: tuple[str, ...]
    native_scores: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.sentence.to_dict(),
            "native_labels": list(self.native_labels),
            "native_scores": list(self.native_scores),
        }


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate wire JSON key: {key}")
        result[key] = value
    return result


def _nonfinite(value: str) -> Any:
    raise ValueError(f"nonfinite wire JSON: {value}")


def decode_line(line: str) -> Any:
    return json.loads(line, object_pairs_hook=_pairs, parse_constant=_nonfinite)


def parse_sentence(value: Any) -> WireSentence:
    fields = set(WireSentence.__dataclass_fields__)
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("wire sentence must have exactly the label-free fields")
    sid, ordinal, ids = (
        value[k] for k in ("sentence_id", "sentence_ordinal", "token_ids")
    )
    if not isinstance(sid, str) or not re.fullmatch("[0-9a-f]{64}", sid):
        raise ValueError("invalid wire sentence identity")
    if type(ordinal) is not int or ordinal < 1:
        raise ValueError("invalid wire sentence ordinal")
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int for i in ids)
        or ids != list(range(1, len(ids) + 1))
    ):
        raise ValueError("invalid wire token IDs")
    forms: list[tuple[str, ...]] = []
    for key in ("original_forms", "normalized_forms"):
        items = value[key]
        if not isinstance(items, list) or len(items) != len(ids):
            raise ValueError("wire form count mismatch")
        for item in items:
            if not isinstance(item, str) or not item:
                raise ValueError("wire forms must be nonempty text")
            item.encode("utf-8", errors="strict")
        forms.append(tuple(items))
    return WireSentence(sid, ordinal, tuple(ids), forms[0], forms[1])


def parse_prediction(value: Any, expected: WireSentence) -> WirePrediction:
    fields = set(WireSentence.__dataclass_fields__) | {"native_labels", "native_scores"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("invalid wire prediction fields")
    sentence = parse_sentence(
        {key: value[key] for key in WireSentence.__dataclass_fields__}
    )
    if sentence != expected:
        raise ValueError("worker prediction identity/forms/order mismatch")
    labels, scores = value["native_labels"], value["native_scores"]
    size = len(expected.token_ids)
    if not isinstance(labels, list) or len(labels) != size:
        raise ValueError("native label count mismatch")
    if any(type(label) is not str or label not in UPOS for label in labels):
        raise ValueError("invalid native UPOS label")
    if not isinstance(scores, list) or len(scores) != size:
        raise ValueError("native score count mismatch")
    for score in scores:
        if (
            type(score) not in (float, int)
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("invalid native score")
    return WirePrediction(
        sentence, tuple(labels), tuple(float(score) for score in scores)
    )

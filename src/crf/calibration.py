"""Descriptive selected-tag reliability and whole-sentence threshold diagnostics."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from crf.utils.serialization import probability


@dataclass(frozen=True)
class CalibrationSentence:
    predicted: tuple[str, ...]
    confidence: tuple[float, ...]
    gold: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            not self.gold
            or len(self.gold) != len(self.predicted)
            or len(self.gold) != len(self.confidence)
        ):
            raise ValueError("Calibration arrays must be nonempty and aligned")
        for value in self.confidence:
            probability(value, "calibration confidence")


def calibration_report(
    sentences: Sequence[CalibrationSentence],
    inventory: Sequence[str],
    thresholds: Sequence[float],
) -> dict[str, Any]:
    edges = [i / 10 for i in range(10)] + [0.95, 0.98, 0.99, 1.0]
    cutoffs = sorted(set([i / 100 for i in range(101)] + list(thresholds)))
    for cutoff in cutoffs:
        probability(cutoff, "calibration cutoff")
    tokens = [
        (p, c, p == g)
        for s in sentences
        for p, c, g in zip(s.predicted, s.confidence, s.gold, strict=True)
    ]
    if any(
        p not in inventory or g not in inventory
        for s in sentences
        for p, g in zip(s.predicted, s.gold, strict=True)
    ):
        raise ValueError("Calibration label outside target inventory")
    groups = {}
    for tag in ["overall", *inventory]:
        rows = tokens if tag == "overall" else [r for r in tokens if r[0] == tag]
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            batch = [r for r in rows if lo <= r[1] < hi or (hi == 1 and r[1] == 1)]
            n = len(batch)
            correct = sum(r[2] for r in batch)
            bins.append(
                dict(
                    lower=lo,
                    upper=hi,
                    count=n,
                    correct=correct,
                    mean_confidence=sum(r[1] for r in batch) / n if n else None,
                    accuracy=correct / n if n else None,
                    limited_support=n < 30,
                )
            )
        curve = []
        for cutoff in cutoffs:
            kept = [r for r in rows if r[1] >= cutoff]
            curve.append(
                dict(
                    threshold=cutoff,
                    count=len(kept),
                    correct=sum(r[2] for r in kept),
                    precision=sum(r[2] for r in kept) / len(kept) if kept else None,
                    coverage=len(kept) / len(rows) if rows else None,
                )
            )
        groups[tag] = dict(count=len(rows), bins=bins, curve=curve)
    sentence_curve = []
    for cutoff in cutoffs:
        kept_s = [s for s in sentences if min(s.confidence) >= cutoff]
        count = sum(len(s.gold) for s in kept_s)
        correct = sum(
            p == g for s in kept_s for p, g in zip(s.predicted, s.gold, strict=True)
        )
        sentence_curve.append(
            dict(
                threshold=cutoff,
                sentences=len(kept_s),
                tokens=count,
                correct=correct,
                accuracy=correct / count if count else None,
                fully_correct_sentences=sum(s.predicted == s.gold for s in kept_s),
            )
        )
    return dict(
        schema_version=1,
        token_count=len(tokens),
        sentence_count=len(sentences),
        groups=groups,
        sentence_curve=sentence_curve,
    )

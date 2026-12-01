"""Count-derived balanced metrics and shared model-selection ordering."""

import math
from collections.abc import Mapping, Sequence

METRIC_NAMES = (
    "mcc",
    "balanced_accuracy",
    "adjusted_balanced_accuracy",
    "supported_class_count",
)
SELECTION_METRICS = ("accuracy", "macro_f1", "mcc", "balanced_accuracy")


def balanced_metrics(matrix: Sequence[Sequence[int]]) -> dict[str, float | int | None]:
    total = sum(map(sum, matrix))
    rows = [sum(row) for row in matrix]
    cols = [sum(row[j] for row in matrix) for j in range(len(matrix))]
    correct = sum(matrix[i][i] for i in range(len(matrix)))
    supported = sum(n > 0 for n in rows)
    ba = (
        sum(matrix[i][i] / n for i, n in enumerate(rows) if n) / supported
        if supported
        else None
    )
    denominator = (total * total - sum(n * n for n in rows)) * (
        total * total - sum(n * n for n in cols)
    )
    mcc = (
        (correct * total - sum(a * b for a, b in zip(rows, cols, strict=True)))
        / math.sqrt(denominator)
        if denominator
        else 0.0
    )
    return dict(
        mcc=mcc,
        balanced_accuracy=ba,
        adjusted_balanced_accuracy=(ba - 1 / supported) / (1 - 1 / supported)
        if ba is not None and supported > 1
        else None,
        supported_class_count=supported,
    )


def selection_rank(
    metric: str,
    accuracy: float,
    macro_f1: float,
    extra: Mapping[str, float | int | None],
) -> tuple[float, ...]:
    values = dict(extra, accuracy=accuracy, macro_f1=macro_f1)
    result = []
    for name in dict.fromkeys((metric, "accuracy", "macro_f1")):
        value = values.get(name)
        if value is None or not math.isfinite(value):
            raise ValueError(f"Missing or invalid selection metric: {name}")
        result.append(-float(value))
    return tuple(result)

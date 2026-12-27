"""Calibrate a judge against human labels with Cohen's kappa, since raw accuracy lies on imbalanced classes."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    if len(a) != len(b):
        raise ValueError("Разметки должны быть одной длины")
    if not a:
        raise ValueError("Пустая разметка")
    n = len(a)
    classes = set(a) | set(b)
    p_e = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in classes)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    if p_e == 1.0:
        return 1.0
    return (p_o - p_e) / (1 - p_e)


@dataclass
class CalibrationResult:
    kappa: float
    accuracy: float
    n: int
    mismatches: list[dict] = field(default_factory=list)  # примеры, где судья и человек разошлись


async def calibrate(
    predict: Callable[[dict], Awaitable[int]],
    items: Sequence[dict],
) -> CalibrationResult:
    """Run the judge over human-labeled items (each with a `label` field, 1=PASS/0=FAIL) and score agreement."""
    labels = [int(x["label"]) for x in items]
    preds = [int(await predict(x)) for x in items]
    mismatches = [x for x, y in zip(items, preds) if int(x["label"]) != y]
    return CalibrationResult(
        kappa=cohen_kappa(labels, preds),
        accuracy=sum(x == y for x, y in zip(labels, preds)) / len(items),
        n=len(items),
        mismatches=mismatches,
    )

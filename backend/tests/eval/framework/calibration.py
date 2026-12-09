"""Калибровка судьи по разметке людей — каппа Коэна (ДЗ 3, часть 1.2).

Accuracy врёт на несбалансированных классах: судья, который всегда говорит PASS,
на выборке с 80% хороших ответов получит accuracy 0.8. Каппа вычитает согласие,
которое получилось бы случайно. Ориентир — согласие самих ассесоров между собой
(`cohen_kappa(a1, a2)`); если κ судьи на dev близка к 1, а на test заметно ниже,
промпт подогнан под конкретные примеры.
"""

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
    """Прогоняет судью по размеченным людьми примерам.

    `items` — словари с полем `label` (метка человека: 1 — PASS, 0 — FAIL) и всем,
    что нужно `predict` для вердикта; `predict(item)` возвращает 1/0 от судьи.
    """
    labels = [int(x["label"]) for x in items]
    preds = [int(await predict(x)) for x in items]
    mismatches = [x for x, y in zip(items, preds) if int(x["label"]) != y]
    return CalibrationResult(
        kappa=cohen_kappa(labels, preds),
        accuracy=sum(x == y for x, y in zip(labels, preds)) / len(items),
        n=len(items),
        mismatches=mismatches,
    )

"""Универсальный прогон кейсов через грейдеры и отчёт с проверкой порогов.

Перенесено из ДЗ 3 (`run_eval`, `summarize`, часть 1.3) без pandas и без привязки к
домену: что именно запускать, решает вызывающий (`execute`), а раннер только
(1) берёт результат из `RunStore` или считает его, (2) прогоняет грейдеры,
(3) собирает `EvalReport`. Для CI добавлены пороги метрик (`check_thresholds`).
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from framework.grading import Grader, RunResult
from framework.store import RunStore

Execute = Callable[[Any], Awaitable[RunResult]]


@dataclass
class GradeRow:
    case_id: str
    grader: str
    level: str
    passed: bool
    score: float
    reason: str
    details: dict


@dataclass
class EvalReport:
    cases: dict[str, Any] = field(default_factory=dict)
    results: dict[str, RunResult] = field(default_factory=dict)
    rows: list[GradeRow] = field(default_factory=list)

    def pass_rate(self, grader: str, where: Callable[[Any], bool] | None = None) -> float | None:
        """Доля пройденных проверок грейдера `grader` среди кейсов, где он применялся
        (и где выполнено `where(case)`). None — проверять было нечего."""
        rows = [
            r for r in self.rows if r.grader == grader and (where is None or where(self.cases[r.case_id]))
        ]
        if not rows:
            return None
        return sum(r.passed for r in rows) / len(rows)

    def count(self, grader: str, where: Callable[[Any], bool] | None = None) -> int:
        return sum(
            1 for r in self.rows if r.grader == grader and (where is None or where(self.cases[r.case_id]))
        )

    def failures(self) -> list[GradeRow]:
        return [r for r in self.rows if not r.passed]

    def summary(self) -> dict[str, float | None]:
        """Доля пройденных проверок по каждому грейдеру."""
        return {name: self.pass_rate(name) for name in dict.fromkeys(r.grader for r in self.rows)}

    def to_dict(self) -> dict:
        return {
            "summary": self.summary(),
            "rows": [asdict(r) for r in self.rows],
            "results": {cid: asdict(res) for cid, res in self.results.items()},
        }


async def run_eval(
    cases: Sequence[Any],
    execute: Execute,
    graders: Sequence[Grader],
    store: RunStore | None = None,
) -> EvalReport:
    """Кейсы выполняются строго по порядку (важно для цепочек вопросов на одном
    треде — состояние между шагами держит сам `execute`)."""
    report = EvalReport()
    for case in cases:
        result = store.get(case.id) if store is not None else None
        if result is None:
            start = time.monotonic()
            result = await execute(case)
            result.latency = result.latency or time.monotonic() - start
            if store is not None:
                store.put(case.id, result)
        report.cases[case.id] = case
        report.results[case.id] = result
        for grader in graders:
            if not grader.applies(case):
                continue
            g = await grader.grade(case, result)
            report.rows.append(
                GradeRow(case.id, grader.name, grader.level, g.passed, g.score, g.reason, g.details)
            )
    return report


@dataclass
class Threshold:
    min: float | None = None  # метрика должна быть не меньше
    max: float | None = None  # метрика должна быть не больше


def check_thresholds(metrics: dict[str, float | None], thresholds: dict[str, Threshold]) -> list[str]:
    """Возвращает список нарушений (пустой — регрессии нет). Не посчитанная
    метрика (None) — тоже нарушение: молча пропущенная проверка хуже упавшей."""
    violations = []
    for name, t in thresholds.items():
        value = metrics.get(name)
        if value is None:
            violations.append(f"{name}: метрика не посчитана")
        elif t.min is not None and value < t.min:
            violations.append(f"{name} = {value:.3f} < минимума {t.min}")
        elif t.max is not None and value > t.max:
            violations.append(f"{name} = {value:.3f} > максимума {t.max}")
    return violations

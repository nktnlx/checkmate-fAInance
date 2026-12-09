"""Базовые типы eval-фреймворка: результат прогона, вердикт грейдера и сам интерфейс `Grader`.

Перенесено из ДЗ 3 (`hw_agents_evals.ipynb`, части 0 и 1.1) с двумя отличиями:
`grade` асинхронный (LLM-судья ходит в `core.llm.LLM`, а он async) и грейдер не
привязан к домену — `case` это любой объект с полем `id` (EvalItem агента,
размеченная выписка ingestion и т.п.), а `result` — `RunResult` ниже.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class ToolCall:
    """Один вызов тула за прогон: что вызвали, с какими аргументами и что вернулось."""

    name: str
    args: dict = field(default_factory=dict)
    result: Any = None
    error: str | None = None  # None — вызов успешен


@dataclass
class RunResult:
    """Что система (агент, воркфлоу импорта) выдала на один кейс."""

    answer: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    n_llm_calls: int = 0
    latency: float = 0.0
    # Произвольный контекст прогона, нужный грейдерам: например, результаты тулов
    # из предыдущих шагов диалога (для судьи заземления) или сырой вывод воркфлоу.
    meta: dict = field(default_factory=dict)


@dataclass
class GradeResult:
    passed: bool
    reason: str = ""
    score: float | None = None  # доля выполненного, если осмысленна; по умолчанию 1.0 / 0.0
    details: dict = field(default_factory=dict)  # машинно-читаемые подробности (например, {"refused": True})

    def __post_init__(self):
        if self.score is None:
            self.score = float(self.passed)


class Grader(ABC):
    """Проверяет один кейс. Кодовые грейдеры детерминированы, судьи (`LLMJudge`) —
    нет, поэтому их вердикты кэшируются (см. `store.DiskCache`) и калибруются по
    разметке людей (см. `calibration`)."""

    name: str = "grader"
    level: Literal["answer", "trajectory"] = "answer"

    def applies(self, case: Any) -> bool:
        return True

    @abstractmethod
    async def grade(self, case: Any, result: RunResult) -> GradeResult:
        """Проверяет один кейс и возвращает GradeResult."""

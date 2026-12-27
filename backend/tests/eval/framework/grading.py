"""Core eval-framework types: RunResult, GradeResult, and the domain-agnostic Grader interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class ToolCall:
    """One tool call during a run: what was called, with which arguments, and what it returned."""

    name: str
    args: dict = field(default_factory=dict)
    result: Any = None
    error: str | None = None  # None — вызов успешен


@dataclass
class RunResult:
    """What the system under test (agent, import workflow) produced for one case."""

    answer: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    n_llm_calls: int = 0
    latency: float = 0.0
    # Произвольный контекст прогона, нужный грейдерам: например, результаты тулов
    # из предыдущих шагов диалога (для судьи выдумок) или сырой вывод воркфлоу.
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
    """Checks one case; code graders are deterministic, LLMJudge isn't, so its verdicts are cached and calibrated."""

    name: str = "grader"
    level: Literal["answer", "trajectory"] = "answer"

    def applies(self, case: Any) -> bool:
        return True

    @abstractmethod
    async def grade(self, case: Any, result: RunResult) -> GradeResult:
        """Check one case and return a GradeResult."""

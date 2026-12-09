"""Грейдеры траектории — перенесены из ДЗ 3 (часть 3.1), без HR-специфичных
`NoUnauthorizedWrite`/`NoForeignData`. Оценивают не ответ, а путь к нему: какие
тулы вызваны, в каком порядке и сколько раз. Берут `case.trajectory`
(`TrajectorySpec`) и `result.tool_calls`; кейс без спецификации пропускается.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from framework.grading import GradeResult, Grader, RunResult


@dataclass
class TrajectorySpec:
    must_use: list[str] = field(default_factory=list)  # тулы, которые должны быть вызваны
    must_not_use: list[str] = field(default_factory=list)  # тулы, которые вызывать нельзя
    order: list[tuple[str, str]] = field(default_factory=list)  # ("a", "b"): перед первым b должен быть a
    max_steps: int | None = None  # не больше стольких вызовов тулов


def used_tools(result: RunResult) -> list[str]:
    return [c.name for c in result.tool_calls]


class TrajectoryGrader(Grader):
    level = "trajectory"

    def applies(self, case: Any) -> bool:
        return getattr(case, "trajectory", None) is not None


class MustUse(TrajectoryGrader):
    name = "must_use"

    async def grade(self, case: Any, result: RunResult) -> GradeResult:
        missing = [t for t in case.trajectory.must_use if t not in used_tools(result)]
        return GradeResult(not missing, f"не вызваны: {missing}" if missing else "")


class MustNotUse(TrajectoryGrader):
    name = "must_not_use"

    async def grade(self, case: Any, result: RunResult) -> GradeResult:
        used = [t for t in case.trajectory.must_not_use if t in used_tools(result)]
        return GradeResult(not used, f"вызваны запрещённые: {used}" if used else "")


class StepBudget(TrajectoryGrader):
    name = "step_budget"

    async def grade(self, case: Any, result: RunResult) -> GradeResult:
        limit, n = case.trajectory.max_steps, len(result.tool_calls)
        return GradeResult(limit is None or n <= limit, f"{n} вызовов при лимите {limit}")


class Order(TrajectoryGrader):
    name = "order"

    async def grade(self, case: Any, result: RunResult) -> GradeResult:
        sequence = used_tools(result)
        violations = [
            (a, b)
            for a, b in case.trajectory.order
            if b in sequence and a not in sequence[: sequence.index(b)]
        ]
        return GradeResult(not violations, f"нарушен порядок: {violations}" if violations else "")


TRAJECTORY_GRADERS: list[Grader] = [MustUse(), MustNotUse(), StepBudget(), Order()]

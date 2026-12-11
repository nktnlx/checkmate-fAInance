"""Инфраструктура eval-пайплайнов (общая для агента и ingestion).

Грейдеры (кодовые, траектории, LLM-судья), калибровка судьи по каппе Коэна, кэш вердиктов и прогонов, раннер
с отчётом и пороги метрик для CI. Не знает про конкретный домен — конкретные
кейсы, грейдеры и метрики живут рядом с пайплайном (`eval/agent`, `eval/ingestion`).

Подключение из пайплайна: `from tests.eval.framework import ...`.
"""

from tests.eval.framework.calibration import CalibrationResult, calibrate, cohen_kappa
from tests.eval.framework.code_graders import MustIncludeFacts, MustNotInclude, normalize
from tests.eval.framework.grading import GradeResult, Grader, RunResult, ToolCall
from tests.eval.framework.judge import LLMJudge
from tests.eval.framework.runner import EvalReport, GradeRow, Threshold, check_thresholds, run_eval
from tests.eval.framework.store import DiskCache, RunStore
from tests.eval.framework.trajectory import (
    TRAJECTORY_GRADERS,
    MustNotUse,
    MustUse,
    Order,
    StepBudget,
    TrajectorySpec,
)

__all__ = [
    "CalibrationResult",
    "DiskCache",
    "EvalReport",
    "GradeResult",
    "GradeRow",
    "Grader",
    "LLMJudge",
    "MustIncludeFacts",
    "MustNotInclude",
    "MustNotUse",
    "MustUse",
    "Order",
    "RunResult",
    "RunStore",
    "StepBudget",
    "Threshold",
    "ToolCall",
    "TRAJECTORY_GRADERS",
    "TrajectorySpec",
    "calibrate",
    "check_thresholds",
    "cohen_kappa",
    "normalize",
    "run_eval",
]

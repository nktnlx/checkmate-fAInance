"""Инфраструктура eval-пайплайнов (общая для агента и ingestion).

Перенесена из ДЗ 3 («агенты и их тестирование»): грейдеры (кодовые, траектории,
LLM-судья), калибровка судьи по каппе Коэна, кэш вердиктов и прогонов, раннер
с отчётом и пороги метрик для CI. Не знает про конкретный домен — конкретные
кейсы, грейдеры и метрики живут рядом с пайплайном (`eval/agent`, `eval/ingestion`).

Подключение из пайплайна: добавить каталог `tests/eval` в `sys.path` и
`from framework import ...` (так же, как соседние eval-модули импортируют друг друга).
"""

from framework.calibration import CalibrationResult, calibrate, cohen_kappa
from framework.code_graders import MustIncludeFacts, MustNotInclude, normalize
from framework.grading import GradeResult, Grader, RunResult, ToolCall
from framework.judge import LLMJudge
from framework.runner import EvalReport, GradeRow, Threshold, check_thresholds, run_eval
from framework.store import DiskCache, RunStore
from framework.trajectory import (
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

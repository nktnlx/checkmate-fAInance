# TODO (Даниил, задача B.7): здесь нужно реализовать eval-пайплайн воркфлоу импорта.
#
# Использовать подготовленную инфраструктуру из `tests/eval/framework` (интерфейсы
# перенесены из ДЗ 3: `Grader`/`GradeResult`, `RunResult`, `run_eval`/`EvalReport`,
# `check_thresholds`, `DiskCache`/`RunStore`, при необходимости `LLMJudge` и
# `calibrate`/`cohen_kappa`). Образец устройства — `tests/eval/agent`.
#
# Что считать (docs/checkpoint-1.md, «План оценки»):
#   - field-level accuracy извлечения: доля полей операций (дата, сумма, описание,
#     MCC), совпавших с эталоном после разбора CSV/PDF;
#   - macro-F1 категоризации: F1 по каждой категории, усреднённый по категориям;
#   - P/R/F1 по меткам: подписки, регулярные платежи, дубли, аномалии — отдельно
#     для каждой метки.
#
# Как собрать:
#   1. Кейс = одна размеченная выписка из `data/` (файл CSV/PDF + эталонные операции).
#   2. `execute(case)` вызывает `WorkflowIngestion.parse(...)` и кладёт операции в
#      `RunResult.meta`.
#   3. По одному `Grader` на метрику (поля, категории, каждая метка); сами метрики
#      (macro-F1, P/R/F1) считаются поверх `EvalReport.rows`/`details`.
#   4. Пороги для CI — через `Threshold`/`check_thresholds`; одна команда запуска,
#      как у агентского eval (`tests/eval/agent/live_eval.py`).

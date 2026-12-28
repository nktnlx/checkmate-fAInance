"""Evaluate extracted fields, categories, and labels against the expected dataset."""
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from core.schemas import Category, Label
from ingestion.workflow_ingestion import WorkflowIngestion
from tests.eval.framework import EvalReport, RunResult, RunStore, Threshold, run_eval
from tests.eval.ingestion.graders import CategoryGrader, FieldsGrader, LabelGrader

DATA = Path(__file__).resolve().parent / "data"
SAMPLES = DATA.parents[3] / "ingestion" / "statement_samples"

# Ошибка в сумме или дате портит всё остальное, поэтому к полям требование самое строгое.
# Подписки и регулярные платежи — базовый уровень первой версии: порог ловит ухудшение,
# а не подтверждает хорошее качество.
THRESHOLDS = {
    "field_accuracy": Threshold(min=0.99),
    "macro_f1": Threshold(min=0.85),
    "subscription_f1": Threshold(min=0.3),
    "recurring_f1": Threshold(min=0.6),
    "duplicate_f1": Threshold(min=0.9),
    "anomaly_f1": Threshold(min=0.8),
}


@dataclass
class Case:
    id: str
    path: Path
    expected: list[dict]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_dataset() -> list[Case]:
    dataset = read_json(DATA / "dataset.json")
    cases = []
    for manifest in dataset["manifests"]:
        for item in read_json(SAMPLES / manifest)["files"]:
            # У сценариев ожидаемого отказа нет результата для оценки операций.
            if item["scenario"] in {"closing_mismatch", "running_balance_mismatch", "no_text_layer"}:
                continue
            rows = read_json(SAMPLES / item["expected"])["operations"]
            cases.append(Case(item["input"], SAMPLES / item["input"],
                              [row for row in rows if not row.get("is_exact_repeat")]))
    for item in dataset["files"]:
        cases.append(Case(item["input"], DATA / item["input"], read_json(DATA / item["expected"])))
    return cases


async def run_ingestion_eval(workflow: WorkflowIngestion, cases: list[Case],
                             store: RunStore | None = None) -> EvalReport:
    async def execute(case: Case) -> RunResult:
        transactions = await workflow.parse(case.path.read_bytes(), case.path.name)
        return RunResult(meta={"operations": [op.model_dump(mode="json") for op in transactions]})

    graders = [FieldsGrader(), CategoryGrader(), *(LabelGrader(label.value) for label in Label)]
    return await run_eval(cases, execute, graders, store)


def divide(a, b):
    return a / b if b else None


def ingestion_metrics(report: EvalReport) -> dict[str, float | None]:
    counts = {name: Counter() for name in ("fields", "category", *Label)}
    for row in report.rows:
        counts[row.grader].update(row.details)

    fields = counts["fields"]
    metrics = {"field_accuracy": divide(fields["correct"], fields["total"])}
    categories = counts["category"]
    scores = []
    for category in Category:
        tp = categories[category.value + "_tp"]
        fp = categories[category.value + "_fp"]
        fn = categories[category.value + "_fn"]
        if tp + fn:
            scores.append(2 * tp / (2 * tp + fp + fn))
    metrics["macro_f1"] = mean(scores) if scores else None

    for label in Label:
        c = counts[label]
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        metrics[label.value + "_precision"] = divide(tp, tp + fp)
        metrics[label.value + "_recall"] = divide(tp, tp + fn)
        metrics[label.value + "_f1"] = divide(2 * tp, 2 * tp + fp + fn)
    return metrics

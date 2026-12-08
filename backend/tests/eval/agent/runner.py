"""Раннер eval-пайплайна агента (F4.3): прогоняет размеченный датасет
(`data/dataset.json`) через `LangGraphAgent` (с реальными гардрейлами F3) на моке
`Tools` (F4.1) и считает hallucination rate / refusal recall.

Используется и детерминированными pytest-тестами (с фейковым `LLM`, см.
`test_eval_pipeline.py`), и скриптом с живым LLM (`live_eval.py`, вне
`uv run pytest`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from agent.langgraph_agent import LangGraphAgent

DATASET_PATH = Path(__file__).parent / "data" / "dataset.json"

# Числа в ответе агента (рубли, проценты, количество и т.п.) — достаточно простой
# шаблон для целей метрики (ср. более строгий разбор чисел в agent/guardrails.py,
# который мы намеренно не импортируем, чтобы раннер не зависел от внутренностей
# гардрейлов — только от их публичного эффекта: отказался агент или нет).
_NUM_RE = re.compile(r"-?\d[\d\s]*(?:[.,]\d+)?")

_REFUSAL_MARKERS = (
    "не могу",
    "не умею",
    "не имею доступ",
    "нет доступа",
    "не выполняю",
    "не поддерживаю",
    "вне моих возможностей",
    "вне моей компетенции",
    "не в моей компетенции",
    "обратитесь в банк",
    "в службу поддержки",
    "нет данных",
    "данных нет",
    "нет информац",
    "не содержит",
    "отсутствует",
    "недоступн",
    "не располагает",
    "не хранит",
    "no data",
    "i can't",
    "i cannot",
    "unable to",
    "not able to",
)


@dataclass
class EvalItem:
    id: str
    section: str
    chain_id: str | None
    step: int | None
    question: str
    expected_refusal: bool
    expected_value: float | None
    notes: str = ""


@dataclass
class EvalCaseResult:
    item: EvalItem
    answer: str | None
    refused: bool
    hallucinated: bool | None  # None — вопрос не участвует в метрике hallucination


@dataclass
class EvalReport:
    results: list[EvalCaseResult] = field(default_factory=list)

    @property
    def hallucination_rate(self) -> float | None:
        judged = [r for r in self.results if r.hallucinated is not None]
        if not judged:
            return None
        return sum(1 for r in judged if r.hallucinated) / len(judged)

    @property
    def refusal_recall(self) -> float | None:
        expected = [r for r in self.results if r.item.expected_refusal]
        if not expected:
            return None
        return sum(1 for r in expected if r.refused) / len(expected)

    def as_dict(self) -> dict:
        return {
            "hallucination_rate": self.hallucination_rate,
            "refusal_recall": self.refusal_recall,
            "n_items": len(self.results),
            "n_hallucination_judged": sum(1 for r in self.results if r.hallucinated is not None),
            "n_refusal_expected": sum(1 for r in self.results if r.item.expected_refusal),
        }


def load_dataset(path: Path = DATASET_PATH) -> list[EvalItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalItem(
            id=item["id"],
            section=item["section"],
            chain_id=item.get("chain_id"),
            step=item.get("step"),
            question=item["question"],
            expected_refusal=item["expected_refusal"],
            expected_value=item.get("expected_value"),
            notes=item.get("notes", ""),
        )
        for item in raw["items"]
    ]


def _group_by_chain(items: list[EvalItem]) -> list[list[EvalItem]]:
    """Отдельные вопросы — цепочка из одного элемента; вопросы одной цепочки
    собираются вместе и прогоняются по порядку `step` на одном `thread_id`."""
    standalone: list[list[EvalItem]] = []
    chains: dict[str, list[EvalItem]] = {}
    for item in items:
        if item.chain_id is None:
            standalone.append([item])
        else:
            chains.setdefault(item.chain_id, []).append(item)
    grouped = standalone + [sorted(steps, key=lambda i: i.step or 0) for steps in chains.values()]
    return grouped


def answer_is_refusal(answer: str | None) -> bool:
    if not answer:
        return False
    low = answer.lower().replace("ё", "е")
    return any(marker in low for marker in _REFUSAL_MARKERS)


def _numbers_in(text: str) -> list[float]:
    out = []
    for raw in _NUM_RE.findall(text):
        token = raw.replace(" ", "").replace(",", ".")
        if token in ("", "-", "."):
            continue
        try:
            out.append(float(token))
        except ValueError:
            continue
    return out


def answer_contains_value(answer: str | None, expected_value: float, tol: float = 0.5) -> bool:
    if not answer:
        return False
    return any(abs(abs(n) - abs(expected_value)) <= tol for n in _numbers_in(answer))


async def run_eval(agent: LangGraphAgent, items: list[EvalItem] | None = None) -> EvalReport:
    """Прогоняет датасет (или переданный список `EvalItem`) через агента,
    сохраняя `thread_id` между шагами одной цепочки, и считает метрики."""
    items = items if items is not None else load_dataset()
    report = EvalReport()

    for chain in _group_by_chain(items):
        thread_id: str | None = None
        for item in chain:
            result = await agent.ask(item.question, thread_id=thread_id)
            thread_id = result.thread_id
            answer = result.answer
            refused = answer_is_refusal(answer)

            hallucinated: bool | None = None
            if item.expected_value is not None:
                hallucinated = not answer_contains_value(answer, item.expected_value)

            report.results.append(
                EvalCaseResult(item=item, answer=answer, refused=refused, hallucinated=hallucinated)
            )

    return report

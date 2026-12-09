"""Мок `Tools` (F4.1) — детерминированная фикстура транзакций, полностью
независимая от `backend/analytics/index_analytics.py`/`backend/ingestion/`.

В отличие от продакшен `IndexAnalytics` (которая вызывает `interrupt()`, потому
что реальные данные считаются на фронте, в IndexedDB), этот мок — обычный
синхронный Python-объект: данные уже лежат в памяти (см.
`data/fixture_transactions.json`), поэтому вызовы `get_transactions`/`get_summary`
возвращают результат сразу, без приостановки графа.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agent.interfaces import AgentSummaryResult, SummaryQuery, Tools, TransactionFilter
from core.schemas import Status, Transaction

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tests/eval — общий `framework`

from framework import ToolCall  # noqa: E402

FIXTURE_PATH = Path(__file__).parent / "data" / "fixture_transactions.json"


def load_fixture_transactions(path: Path = FIXTURE_PATH) -> list[Transaction]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Transaction.model_validate(row) for row in raw]


def _matches(row: Transaction, filter: TransactionFilter) -> bool:
    if filter.label is not None and filter.label not in row.labels:
        return False
    if filter.category is not None and row.category != filter.category:
        return False
    if filter.status is not None and row.status != filter.status:
        return False
    if filter.statuses is not None and row.status not in filter.statuses:
        return False
    if filter.direction is not None:
        if filter.direction == "income" and row.amount <= 0:
            return False
        if filter.direction == "expense" and row.amount >= 0:
            return False
    if filter.merchant is not None and (row.merchant or "").casefold() != filter.merchant.casefold():
        return False
    if filter.date_from is not None and row.date < filter.date_from:
        return False
    if filter.date_to is not None and row.date > filter.date_to:
        return False
    return True


def filter_transactions(rows: list[Transaction], filter: TransactionFilter) -> list[Transaction]:
    result = [row for row in rows if _matches(row, filter)]
    if filter.order_by is not None:
        if filter.order_by == "date":
            key = lambda r: r.date  # noqa: E731
        elif filter.order_by == "amount_abs":
            key = lambda r: abs(r.amount)  # noqa: E731
        else:
            key = lambda r: r.amount  # noqa: E731
        result = sorted(result, key=key, reverse=(filter.order_dir == "desc"))
    if filter.limit is not None:
        result = result[: filter.limit]
    return result


def _group_key(row: Transaction, group_by: str) -> str | None:
    if group_by == "category":
        return row.category.value
    if group_by == "month":
        return row.date[:7]
    if group_by == "merchant":
        return row.merchant or "unknown"
    if group_by == "label":
        return None  # обрабатывается отдельно — у строки может быть несколько меток
    return "total"


def _aggregate(values: list[float], metric: str) -> float:
    return float(len(values)) if metric == "count" else float(sum(values))


def summarize(rows: list[Transaction], query: SummaryQuery) -> AgentSummaryResult:
    buckets: dict[str, list[float]] = {}
    if query.group_by == "label":
        for row in rows:
            labels = row.labels or []
            if not labels:
                continue
            for label in labels:
                buckets.setdefault(label.value, []).append(row.amount)
    else:
        for row in rows:
            key = _group_key(row, query.group_by)
            if key is None:
                continue
            buckets.setdefault(key, []).append(row.amount)
    values = {key: _aggregate(amounts, query.metric) for key, amounts in buckets.items()}
    return AgentSummaryResult(group_by=query.group_by, metric=query.metric, values=values)


class FixtureTools(Tools):
    """Реализация `Tools` над детерминированной фикстурой (F4.1). Загружает
    транзакции один раз при создании и дальше фильтрует/агрегирует их в памяти —
    никакого обращения к `IndexAnalytics`/`ingestion`/сети."""

    def __init__(self, rows: list[Transaction] | None = None):
        self._rows = rows if rows is not None else load_fixture_transactions()
        self.get_transactions_calls: list[TransactionFilter] = []
        self.get_summary_calls: list[tuple[TransactionFilter, SummaryQuery]] = []

    def get_transactions(self, filter: TransactionFilter) -> list[Transaction]:
        self.get_transactions_calls.append(filter)
        return filter_transactions(self._rows, filter)

    def get_summary(self, filter: TransactionFilter, query: SummaryQuery) -> AgentSummaryResult:
        self.get_summary_calls.append((filter, query))
        effective_filter = filter if filter.status or filter.statuses else filter.model_copy(update={"status": Status.COMPLETED})
        rows = filter_transactions(self._rows, effective_filter)
        return summarize(rows, query)


class RecordingTools(Tools):
    """Обёртка над любым `Tools`, записывающая каждый вызов вместе с результатом.

    `LangGraphAgent.ask()` возвращает только ответ, а судье заземления нужно
    знать, что тулы реально вернули, и грейдерам траектории — какие тулы вызваны.
    Перед каждым вопросом раннер вызывает `reset()`, после — забирает `calls`.
    """

    def __init__(self, inner: Tools):
        self._inner = inner
        self.calls: list[ToolCall] = []

    def reset(self) -> None:
        self.calls = []

    def get_transactions(self, filter: TransactionFilter) -> list[Transaction]:
        result = self._inner.get_transactions(filter)
        self.calls.append(
            ToolCall(
                name="get_transactions",
                args={"filter": filter.model_dump(mode="json", by_alias=True, exclude_none=True)},
                result=[row.model_dump(mode="json") for row in result],
            )
        )
        return result

    def get_summary(self, filter: TransactionFilter, query: SummaryQuery) -> AgentSummaryResult:
        result = self._inner.get_summary(filter, query)
        self.calls.append(
            ToolCall(
                name="get_summary",
                args={
                    "filter": filter.model_dump(mode="json", by_alias=True, exclude_none=True),
                    "query": query.model_dump(mode="json"),
                },
                result=result.model_dump(mode="json"),
            )
        )
        return result

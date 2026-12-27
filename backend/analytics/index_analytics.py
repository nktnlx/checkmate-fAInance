from langgraph.types import interrupt

from agent.interfaces import AgentSummaryResult, SummaryQuery, Tools, TransactionFilter
from core.schemas import Transaction
from orchestrator.interfaces import DataStore


class IndexAnalytics(DataStore, Tools):
    """One implementation of two interfaces: DataStore (write) and Tools (read/aggregate); see docs/conventions.md on interrupt()."""

    def save(self, transactions: list[Transaction]) -> None:
        # Бэкенд не хранит выписку между запросами — записывать тут действительно
        # нечего, операции уже у ingestion и дальше уходят в IndexedDB через gateway.
        pass

    def get_transactions(self, filter: TransactionFilter) -> list[Transaction]:
        result = interrupt({"tool": "get_transactions", "args": filter.model_dump(mode="json", by_alias=True)})
        return [Transaction(**row) for row in result["transactions"]]

    def get_summary(self, filter: TransactionFilter, query: SummaryQuery) -> AgentSummaryResult:
        # Отдельное имя тула от дашбордового "get_summary" (Gateway.getSummary,
        # зафиксированный byCategory/byMonth-контракт) — тот же storage на фронте
        # обслуживает оба через IndexToolRunner.runTool, но с разной агрегацией и
        # разным форматом результата, поэтому их нельзя смешивать под одним именем.
        result = interrupt(
            {
                "tool": "get_summary_query",
                "args": {
                    "filter": filter.model_dump(mode="json", by_alias=True),
                    "query": query.model_dump(mode="json"),
                },
            }
        )
        return AgentSummaryResult(group_by=result["group_by"], metric=result["metric"], values=result["values"])

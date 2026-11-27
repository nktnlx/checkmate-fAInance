from langgraph.types import interrupt

from agent.interfaces import Tools, TransactionFilter
from core.schemas import Transaction
from orchestrator.interfaces import DataStore, SummaryResult


class IndexAnalytics(DataStore, Tools):
    """Одна реализация на два интерфейса: DataStore (orchestrator, только запись) и
    Tools (agent, чтение/агрегация).

    get_transactions/get_summary — тулы агента: каждый вызывает interrupt() и
    передаёт args на фронт — выборку/агрегацию выполняет storage на клиенте над
    IndexedDB и возвращает готовый результат, здесь он только приводится к общей
    pydantic-схеме. Снаружи это обычные синхронные функции (interrupt() внутри —
    исключение, см. docs/conventions.md «Как interrupt() устроен механически»).
    """

    def save(self, transactions: list[Transaction]) -> None:
        # Бэкенд не хранит выписку между запросами — записывать тут действительно
        # нечего, операции уже у ingestion и дальше уходят в IndexedDB через gateway.
        pass

    def get_transactions(self, filter: TransactionFilter) -> list[Transaction]:
        result = interrupt({"tool": "get_transactions", "args": filter.model_dump(mode="json", by_alias=True)})
        return [Transaction(**row) for row in result["transactions"]]

    def get_summary(self, filter: TransactionFilter) -> SummaryResult:
        result = interrupt({"tool": "get_summary", "args": filter.model_dump(mode="json", by_alias=True)})
        return SummaryResult(by_category=result["byCategory"], by_month=result["byMonth"])

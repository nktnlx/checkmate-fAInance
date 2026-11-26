from agent.interfaces import Tools
from core.schemas import Label, Transaction
from orchestrator.interfaces import DataStore, SummaryResult


class IndexAnalytics(DataStore, Tools):
    """Одна реализация на два интерфейса: DataStore (orchestrator, только запись) и
    Tools (agent, чтение/агрегация).

    get_summary/get_labeled — тулы агента: в проде каждый вызывает interrupt() и
    передаёт args на фронт — группировку и фильтрацию выполняет storage на клиенте
    над IndexedDB, здесь — только приведение результата к общей pydantic-схеме. Для
    мока interrupt() не вызывается. REST-эндпоинтов для дашборда (/analytics/*)
    больше нет — тот же путь (gateway → storage → IndexedDB) дашборд использует
    напрямую, без бэкенда, см. docs/conventions.md.
    """

    def save(self, transactions: list[Transaction]) -> None:
        # TODO: write-путь не уходит на фронт — операции уже пришли от ingestion,
        # здесь фиксируется факт записи (реального состояния на сервере не хранится)
        pass

    def get_summary(self, transactions: list[Transaction]) -> SummaryResult:
        # TODO: interrupt({"tool": "get_summary", "args": {...}}) → storage считает
        # суммы по категориям/месяцам над IndexedDB и возвращает агрегат
        return SummaryResult(by_category={"groceries": 0.0}, by_month={"2026-01": 0.0})

    def get_labeled(self, transactions: list[Transaction], label: Label) -> list[Transaction]:
        # TODO: interrupt({"tool": "get_labeled", "args": {"label": label}}) → storage
        # фильтрует операции по метке над IndexedDB
        return []

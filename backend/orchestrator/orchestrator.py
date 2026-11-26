from core.schemas import Label, Transaction
from orchestrator.interfaces import Agent, ChatResult, DataStore, Ingestion, SummaryResult


class Orchestrator:
    """Координирует импорт/аналитику/чат, зависит только от собственных интерфейсов."""

    def __init__(self, ingestion: Ingestion, data_store: DataStore, agent: Agent):
        self._ingestion = ingestion
        self._data_store = data_store
        self._agent = agent

    def import_statement(self, file_bytes: bytes, filename: str) -> list[Transaction]:
        transactions = self._ingestion.parse(file_bytes, filename)
        self._data_store.save(transactions)
        return transactions

    def get_summary(self, transactions: list[Transaction]) -> SummaryResult:
        return self._data_store.get_summary(transactions)

    def get_labeled(self, transactions: list[Transaction], label: Label) -> list[Transaction]:
        return self._data_store.get_labeled(transactions, label)

    def ask_chat(self, question: str, thread_id: str | None = None, tool_result: dict | None = None) -> ChatResult:
        return self._agent.ask(question, thread_id, tool_result)

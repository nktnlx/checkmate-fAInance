from core.schemas import Transaction
from orchestrator.interfaces import Agent, ChatResult, DataStore, Ingestion


class Orchestrator:
    """Coordinates statement import and chat."""

    def __init__(self, ingestion: Ingestion, data_store: DataStore, agent: Agent):
        self._ingestion = ingestion
        self._data_store = data_store
        self._agent = agent

    async def import_statement(self, file_bytes: bytes, filename: str) -> list[Transaction]:
        transactions = await self._ingestion.parse(file_bytes, filename)
        self._data_store.save(transactions)
        return transactions

    async def ask_chat(
        self, question: str, thread_id: str | None = None, tool_result: dict | None = None
    ) -> ChatResult:
        return await self._agent.ask(question, thread_id, tool_result)

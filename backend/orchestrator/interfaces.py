from abc import ABC, abstractmethod

from pydantic import BaseModel

from core.schemas import Transaction


class SummaryResult(BaseModel):
    by_category: dict[str, float]
    by_month: dict[str, float]


class ChatStep(BaseModel):
    """One tool call behind an answer, shown to the user; the format per tool is in docs/conventions.md."""

    tool: str  # "get_transactions" | "get_summary" | "calculate"
    args: dict
    result: dict


class ChatResult(BaseModel):
    status: str  # "need_data" | "done"
    thread_id: str
    answer: str | None = None
    tool: str | None = None
    tool_args: dict | None = None
    # None — показывать нечего (отказ, ответ не по данным); [] — ответ по данным предыдущих ответов.
    steps: list[ChatStep] | None = None


class Ingestion(ABC):
    @abstractmethod
    async def parse(self, file_bytes: bytes, filename: str) -> list[Transaction]: ...


class DataStore(ABC):
    @abstractmethod
    def save(self, transactions: list[Transaction]) -> None: ...


class Agent(ABC):
    @abstractmethod
    async def ask(self, question: str, thread_id: str | None = None, tool_result: dict | None = None) -> ChatResult: ...

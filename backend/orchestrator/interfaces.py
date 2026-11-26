from abc import ABC, abstractmethod

from pydantic import BaseModel

from core.schemas import Transaction


class SummaryResult(BaseModel):
    by_category: dict[str, float]
    by_month: dict[str, float]


class ChatResult(BaseModel):
    status: str  # "need_data" | "done"
    thread_id: str
    answer: str | None = None
    tool: str | None = None
    tool_args: dict | None = None


class Ingestion(ABC):
    @abstractmethod
    async def parse(self, file_bytes: bytes, filename: str) -> list[Transaction]: ...


class DataStore(ABC):
    @abstractmethod
    def save(self, transactions: list[Transaction]) -> None: ...


class Agent(ABC):
    @abstractmethod
    async def ask(self, question: str, thread_id: str | None = None, tool_result: dict | None = None) -> ChatResult: ...

from abc import ABC, abstractmethod

from core.schemas import Label, Transaction
from orchestrator.interfaces import SummaryResult


class Tools(ABC):
    """Обёртки над аналитикой, которые агент вызывает как LangGraph-тулы."""

    @abstractmethod
    def get_summary(self, transactions: list[Transaction]) -> SummaryResult: ...

    @abstractmethod
    def get_labeled(self, transactions: list[Transaction], label: Label) -> list[Transaction]: ...

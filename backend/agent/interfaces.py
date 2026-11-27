from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field

from core.schemas import Category, Label, Status, Transaction
from orchestrator.interfaces import SummaryResult


class TransactionFilter(BaseModel):
    """Зеркало TransactionFilter из frontend/ui/gateway.ts — те же поля, все
    необязательны. Без фильтра тул работает над всей текущей выпиской.

    date_from/date_to сериализуются как dateFrom/dateTo (model_dump(by_alias=True)) —
    так тул-args уходят на фронт в том же регистре, что и TransactionFilter на TS.
    """

    model_config = ConfigDict(populate_by_name=True)

    label: Label | None = None
    category: Category | None = None
    status: Status | None = None
    merchant: str | None = None
    date_from: str | None = Field(default=None, alias="dateFrom")
    date_to: str | None = Field(default=None, alias="dateTo")


class Tools(ABC):
    """Обёртки над аналитикой, которые агент вызывает как LangGraph-тулы — тот же
    набор, что get_transactions/get_summary у фронтового Gateway (см. docs/
    conventions.md): один и тот же TransactionFilter на оба тула, отдельного
    get_labeled нет — выборка по метке это get_transactions с заполненным label.
    """

    @abstractmethod
    def get_transactions(self, filter: TransactionFilter) -> list[Transaction]: ...

    @abstractmethod
    def get_summary(self, filter: TransactionFilter) -> SummaryResult: ...

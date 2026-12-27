from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from core.schemas import Category, Label, Status, Transaction


class TransactionFilter(BaseModel):
    """Mirrors TransactionFilter in frontend/ui/gateway.ts; all fields optional, no filter means the whole statement."""

    # extra="forbid": a misplaced field (e.g. direction sent in query instead of
    # filter) raises ValidationError in _tool_node, a recoverable error the model
    # can retry, rather than being silently dropped and producing a wrong aggregate.
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    label: Label | None = None
    category: Category | None = None
    status: Status | None = None
    statuses: list[Status] | None = None  # multi-value alternative to status; use one or the other, not both
    direction: Literal["income", "expense"] | None = None
    merchant: str | None = None
    date_from: str | None = Field(default=None, alias="dateFrom")
    date_to: str | None = Field(default=None, alias="dateTo")
    # "amount" sorts by the signed value (expenses are negative, so desc finds the
    # smallest expense, not the largest); "amount_abs" sorts by |amount| instead.
    order_by: Literal["date", "amount", "amount_abs"] | None = None
    order_dir: Literal["asc", "desc"] | None = None
    limit: int | None = None


class SummaryQuery(BaseModel):
    """The agent's flexible aggregate query over a TransactionFilter: group_by picks the dimension, metric what to compute."""

    model_config = ConfigDict(extra="forbid")

    group_by: Literal["category", "month", "merchant", "label", "none"] = "none"
    metric: Literal["sum", "count"] = "sum"


class AgentSummaryResult(BaseModel):
    """Result of a SummaryQuery: values keyed by group (or "total" when group_by="none")."""

    group_by: Literal["category", "month", "merchant", "label", "none"]
    metric: Literal["sum", "count"]
    values: dict[str, float]


class GuardrailViolation(BaseModel):
    """One guardrail violation: which guardrail (G1-G10) and a human-readable reason, for logs/debugging."""

    guardrail_id: Literal["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10"]
    message: str


class GuardrailResult(BaseModel):
    """Guardrail run outcome: passed, plus any violations; the G1-G10 checks themselves live in agent/guardrails.py."""

    passed: bool
    violations: list[GuardrailViolation] = []


class Tools(ABC):
    """Analytics wrappers the agent calls as LangGraph tools; see docs/conventions.md."""

    @abstractmethod
    def get_transactions(self, filter: TransactionFilter) -> list[Transaction]: ...

    @abstractmethod
    def get_summary(self, filter: TransactionFilter, query: SummaryQuery) -> AgentSummaryResult: ...

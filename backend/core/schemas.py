from enum import Enum

from pydantic import BaseModel


class Category(str, Enum):
    GROCERIES = "groceries"
    TRANSPORT = "transport"
    ENTERTAINMENT = "entertainment"
    UTILITIES = "utilities"
    HEALTH = "health"
    OTHER = "other"


class Label(str, Enum):
    SUBSCRIPTION = "subscription"
    RECURRING = "recurring"
    DUPLICATE = "duplicate"
    ANOMALY = "anomaly"


class Status(str, Enum):
    COMPLETED = "completed"
    PENDING = "pending"
    FAILED = "failed"
    REVERSED = "reversed"


class Transaction(BaseModel):
    id: str
    date: str
    description: str
    merchant: str | None = None
    amount: float
    currency: str
    mcc: str | None = None
    category: Category
    status: Status
    labels: list[Label] = []

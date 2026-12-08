from enum import Enum

from pydantic import BaseModel


class Category(str, Enum):
    GROCERIES = "groceries"
    DINING = "dining"
    CLOTHING = "clothing"
    HOME_GOODS = "home_goods"
    ELECTRONICS = "electronics"
    GENERAL_RETAIL = "general_retail"
    MARKETPLACES = "marketplaces"
    TRANSPORT = "transport"
    TRAVEL = "travel"
    HOUSING = "housing"
    UTILITIES = "utilities"
    HEALTH = "health"
    ENTERTAINMENT = "entertainment"
    ONLINE_SERVICES = "online_services"
    SALARY = "salary"
    OTHER_INCOME = "other_income"
    TRANSFERS = "transfers"
    CASH = "cash"
    FINANCIAL_SERVICES = "financial_services"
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

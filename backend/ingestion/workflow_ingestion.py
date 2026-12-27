import asyncio
import json
import logging
import re
from collections import defaultdict
from decimal import Decimal
from hashlib import blake2b
from itertools import groupby
from pathlib import Path
from statistics import median
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from openai import APIError
from pydantic import BaseModel

from core.llm import LLM, StructuredOutputError
from core.prompts import PromptReader
from core.schemas import Category, Label, Status, Transaction
from core.settings import Settings
from ingestion.statement_categories import INCOME_CATEGORIES, category_by_rules
from ingestion.statement_parsing import Row, StatementError, normalized, read_statement
from orchestrator.interfaces import Ingestion

SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "system_prompt.md"
logger = logging.getLogger(__name__)

NON_MERCHANT = re.compile(
    r"^(?:перевод|внешний перевод|пополнение|зачисление|зарплат|(?:снятие|внесение) наличных|"
    r"withdrawal|atm\b|salary\b|payroll\b|transfer\b|zelle\b|xfer\b|direct dep(?:osit)?\b)", re.I,
)
MASKED_REFERENCE = re.compile(r"(?:операция\s+по\s+(?:карте|счету|счёту)\b.*|\b(?:rrn|utr|auth|ref)\s*[:#]?\s*\w+|\*{2,}\d+)", re.I)
SUBSCRIPTION = re.compile(r"подписк|subscription|netflix|spotify|яндекс плюс|yandex\*plus|\bokko\b|(?:fit24|фитнес).*(?:абонемент|клуб)", re.I)
MODEL_BATCH_SIZE = 30
NON_MERCHANT_CATEGORIES = {Category.CASH, Category.TRANSFERS, *INCOME_CATEGORIES}


class CategoryBatch(BaseModel):
    categories: dict[str, Category]


def merchant_name(description: str) -> str | None:
    text = MASKED_REFERENCE.sub("", description).strip(" .,:;-–—")
    if not text or NON_MERCHANT.match(text):
        return None
    text = re.sub(r"^(?:покупка\s+в|оплата\s+(?:в|у)|возврат\s+(?:товара|покупки))\s*[.:]?\s*", "", text, flags=re.I)
    text = re.sub(r"\s+(?:zakaz|terminal|order)\s+\d+.*$|\s+\d{2,}\s+[A-Z][A-Z .-]+\bRUS$|\s+[A-Z -]+\bRUS$", "", text)
    return text.strip(" .,:;-–—") or None


def model_hint(row: Row) -> str:
    text = MASKED_REFERENCE.sub("", row.description)
    text = re.sub(r"https?://\S+|\S+@\S+|\b[A-Z]{2}\d{2}[A-Z0-9]{10,}\b|\+?\d[\d ()-]{3,}\d", "", text)
    return " ".join(text.split())[:160]


def transaction_ids(rows: list[Row]) -> list[str]:
    ids = []
    seen = set()
    for row in rows:
        key = row.external_id
        if key is None:
            encoded = json.dumps(row.identity, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            key = blake2b(encoded, digest_size=16).hexdigest()
        if key in seen:
            raise StatementError("В выписке один идентификатор указан у разных операций.")
        seen.add(key)
        ids.append(key)
    return ids


def transaction_labels(rows: list[Row], merchants: list[str | None], categories: list[Category]) -> list[list[Label]]:
    labels: list[set[Label]] = [set() for _ in rows]
    purchases: dict[str, list[int]] = defaultdict(list)
    same_day: dict[tuple, list[int]] = defaultdict(list)
    expenses: list[int] = []
    for index, (row, merchant) in enumerate(zip(rows, merchants, strict=True)):
        if row.status is not Status.COMPLETED or row.amount == 0:
            continue
        merchant_key = normalized(merchant or row.description)
        if merchant_key:
            same_day[row.moment.date(), merchant_key, row.amount].append(index)
        if row.amount < 0 and merchant:
            purchases[merchant_key].append(index)
            expenses.append(index)
        if row.amount < 0 and categories[index] is not Category.FINANCIAL_SERVICES and SUBSCRIPTION.search(row.description):
            labels[index].add(Label.SUBSCRIPTION)

    for indexes in same_day.values():
        for index in sorted(indexes, key=lambda i: rows[i].moment)[1:]:
            labels[index].add(Label.DUPLICATE)

    for indexes in purchases.values():
        ordered = sorted(indexes, key=lambda i: rows[i].moment)
        # Evaluate nearby distinct payment dates to avoid mistaking a retry for a periodic payment.
        dates = [next(group) for _, group in groupby(ordered, key=lambda i: rows[i].moment.date())]
        for first, second, third in zip(dates, dates[1:], dates[2:]):
            gaps = [(rows[second].moment.date() - rows[first].moment.date()).days,
                    (rows[third].moment.date() - rows[second].moment.date()).days]
            if not any(all(low <= gap <= high for gap in gaps) for low, high in ((6, 9), (20, 42))):
                continue
            amounts = [abs(rows[ix].amount) for ix in (first, second, third)]
            if max(amounts) <= min(amounts) * Decimal("1.20"):
                for index in (first, second, third):
                    labels[index].add(Label.RECURRING)

    by_category: dict[Category, list[Decimal]] = defaultdict(list)
    for index in expenses:
        by_category[categories[index]].append(-rows[index].amount)
    all_expenses = [-rows[index].amount for index in expenses]
    thresholds = {}
    for category, amounts in by_category.items():
        comparison = amounts if len(amounts) >= 6 else all_expenses
        if len(comparison) >= 6:
            baseline = median(comparison)
            spread = median(abs(value - baseline) for value in comparison)
            thresholds[category] = max(baseline * 5, baseline + 8 * spread)
    for index in expenses:
        threshold = thresholds.get(categories[index])
        if threshold is not None and -rows[index].amount > threshold:
            labels[index].add(Label.ANOMALY)

    return [[label for label in Label if label in row_labels] for row_labels in labels]


class _ImportState(TypedDict, total=False):
    file_bytes: bytes
    filename: str
    rows: list[Row]
    ids: list[str]
    categories: list[Category | None]
    unknown: dict[tuple[str, str], list[int]]
    transactions: list[Transaction]


class WorkflowIngestion(Ingestion):
    """Parse a CSV/PDF statement into normalized transactions with category and labels."""

    def __init__(self, llm: LLM, prompt_reader: PromptReader, settings: Settings):
        self._llm = llm
        self._settings = settings
        self._system_prompt = prompt_reader.read(SYSTEM_PROMPT_PATH)

        graph = StateGraph(_ImportState)
        graph.add_node("read", self._read)
        graph.add_node("rules", self._rules)
        graph.add_node("classify", self._classify)
        graph.add_node("assemble", self._assemble)
        graph.add_edge(START, "read")
        graph.add_edge("read", "rules")
        graph.add_conditional_edges("rules", lambda state: "classify" if state["unknown"] else "assemble",
                                    ["classify", "assemble"])
        graph.add_edge("classify", "assemble")
        graph.add_edge("assemble", END)
        self._graph = graph.compile()

    @staticmethod
    async def _read(state: _ImportState) -> _ImportState:
        rows = await asyncio.to_thread(read_statement, state["file_bytes"], state["filename"])
        return {"rows": rows, "ids": transaction_ids(rows)}

    @staticmethod
    def _rules(state: _ImportState) -> _ImportState:
        rows = state["rows"]
        categories = [category_by_rules(row) for row in rows]
        unknown: dict[tuple[str, str], list[int]] = defaultdict(list)
        for index, (row, category) in enumerate(zip(rows, categories, strict=True)):
            if category is None and row.status is Status.COMPLETED and row.amount != 0:
                hint = model_hint(row)
                if hint:
                    direction = "credit" if row.amount > 0 else "debit"
                    unknown[hint, direction].append(index)
        return {"categories": categories, "unknown": dict(unknown)}

    async def _classify(self, state: _ImportState) -> _ImportState:
        categories = state["categories"].copy()
        unknown = state["unknown"]
        hints = list(unknown)
        for start in range(0, len(hints), MODEL_BATCH_SIZE):
            batch = dict(enumerate(hints[start:start + MODEL_BATCH_SIZE]))
            payload = {key: {"description": description, "direction": direction}
                       for key, (description, direction) in batch.items()}
            try:
                async with asyncio.timeout(12):
                    result = await self._llm.complete(
                        [{"role": "system", "content": self._system_prompt},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                        response_format=CategoryBatch,
                    )
            except (APIError, StructuredOutputError, TimeoutError) as exc:
                logger.warning("Не удалось классифицировать операции выписки: %s", type(exc).__name__)
                break
            if isinstance(result, CategoryBatch):
                for key, hint in batch.items():
                    category = result.categories.get(str(key))
                    if category is None or (category in INCOME_CATEGORIES and hint[1] != "credit"):
                        continue
                    for index in unknown[hint]:
                        categories[index] = category
        return {"categories": categories}

    @staticmethod
    def _assemble(state: _ImportState) -> _ImportState:
        rows, ids = state["rows"], state["ids"]
        categories = [category or Category.OTHER for category in state["categories"]]
        merchants = [None if category in NON_MERCHANT_CATEGORIES else merchant_name(row.description)
                     for row, category in zip(rows, categories, strict=True)]
        labels = transaction_labels(rows, merchants, categories)
        transactions = [
            Transaction(id=identifier, date=row.moment.date().isoformat(), description=row.description,
                        merchant=merchant, amount=float(row.amount), currency=row.currency, mcc=row.mcc,
                        category=category, status=row.status, labels=row_labels)
            for row, identifier, merchant, category, row_labels in zip(rows, ids, merchants, categories, labels, strict=True)
        ]
        return {"transactions": transactions}

    async def parse(self, file_bytes: bytes, filename: str) -> list[Transaction]:
        result = await self._graph.ainvoke({"file_bytes": file_bytes, "filename": filename})
        return result["transactions"]

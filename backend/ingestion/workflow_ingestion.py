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

from openai import APIError
from pydantic import BaseModel

from core.llm import LLM, StructuredOutputError
from core.prompts import PromptReader
from core.schemas import Category, Label, Status, Transaction
from core.settings import Settings
from ingestion.statement_parsing import Row, StatementError, normalized, read_statement
from orchestrator.interfaces import Ingestion

SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "system_prompt.md"
logger = logging.getLogger(__name__)

MCC_CATEGORIES = {
    **dict.fromkeys(("5411", "5422", "5441", "5451", "5462", "5499"), Category.GROCERIES),
    **dict.fromkeys(("4111", "4112", "4121", "4131", "4214", "4784", "5541", "5542", "7523"), Category.TRANSPORT),
    **dict.fromkeys(("5812", "5813", "5814", "5815", "7832", "7922", "7991", "7996"), Category.ENTERTAINMENT),
    **dict.fromkeys(("4814", "4816", "4899", "4900"), Category.UTILITIES),
    **dict.fromkeys(("5912", "5975", "5976", "5977", "7997", "8011", "8021", "8041", "8062", "8099"), Category.HEALTH),
}

CATEGORY_RULES = (
    (Category.GROCERIES, r"супермаркет|продукт|пят[её]роч|перекр[её]ст|вкусвилл|магнит|grocer|supermarket|perekrestok|pyaterochka|magnit|costco|kroger|safeway|trader joe|whole foods|walmart"),
    (Category.TRANSPORT, r"транспорт|проезд|такси|метро|ржд|парковк|азс| taxi|taxi|metro|parking|uber (?!eats)|\blyft\b|shell|railway"),
    (Category.ENTERTAINMENT, r"развлечен|ресторан|кафе|фастфуд|пицц|кино|цифровые товары|streaming|coffee|bakery|dining|doordash|uber eats|mcdonald|netflix|spotify|starbucks|cinema|subscription.*plus|яндекс плюс|yandex\*plus|\bokko\b"),
    (Category.UTILITIES, r"жкх|жку|электрич|коммуналь|интернет|телеком|связь|ростелеком|\bмтс\b|dom\.ru|utilities|utility|electric|gas bill|verizon|comcast|at&t"),
    (Category.HEALTH, r"аптек|медицин|здоров|стоматолог|фитнес|pharma|apteka|zdravsiti|\bcvs\b|walgreens|dentist|medical|insurance.*health|blue cross|\bgym\b"),
    (Category.OTHER, r"перевод|зачислен|пополн|зарплат|наличн|маркетплейс|электроник|одежд|\b(?:sbp|atm|salary|payroll|transfer|zelle|mortgage|insurance|loan|fee|rent|ozon|wildberries|amazon|target|ebay|etsy|shopping|overdraft)\b"),
)
NON_MERCHANT = re.compile(r"^(?:перевод|внешний перевод|пополнение|зачисление|зарплат|снятие наличных|withdrawal|atm\b|salary\b|payroll\b|transfer\b|zelle\b)", re.I)
MASKED_REFERENCE = re.compile(r"(?:операция\s+по\s+(?:карте|счету|счёту)\b.*|\b(?:rrn|utr|auth|ref)\s*[:#]?\s*\w+|\*{2,}\d+)", re.I)
SUBSCRIPTION = re.compile(r"подписк|subscription|netflix|spotify|яндекс плюс|yandex\*plus|\bokko\b|(?:fit24|фитнес).*(?:абонемент|клуб)", re.I)
MODEL_BATCH_SIZE = 30


class CategoryBatch(BaseModel):
    categories: dict[str, Category]


def merchant_name(description: str) -> str | None:
    text = MASKED_REFERENCE.sub("", description).strip(" .,:;-–—")
    if not text or NON_MERCHANT.match(text):
        return None
    text = re.sub(r"^(?:покупка\s+в|оплата\s+(?:в|у)|возврат\s+(?:товара|покупки))\s*[.:]?\s*", "", text, flags=re.I)
    text = re.sub(r"\s+(?:zakaz|terminal|order)\s+\d+.*$|\s+\d{2,}\s+[A-Z][A-Z .-]+\bRUS$|\s+[A-Z -]+\bRUS$", "", text)
    return text.strip(" .,:;-–—") or None


def category_by_rules(row: Row) -> Category | None:
    mapped = MCC_CATEGORIES.get(row.mcc)
    if mapped is not None:
        return mapped
    for hint in (row.bank_category, row.description):
        for category, pattern in CATEGORY_RULES:
            if re.search(pattern, normalized(hint)):
                return category
    return None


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
        if row.amount < 0 and SUBSCRIPTION.search(row.description):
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


class WorkflowIngestion(Ingestion):
    """Разбор CSV/PDF → нормализованные операции с категорией и метками."""

    def __init__(self, llm: LLM, prompt_reader: PromptReader, settings: Settings):
        self._llm = llm
        self._settings = settings
        self._system_prompt = prompt_reader.read(SYSTEM_PROMPT_PATH)

    async def _categories(self, rows: list[Row]) -> list[Category]:
        categories = [category_by_rules(row) for row in rows]
        unknown: dict[str, list[int]] = defaultdict(list)
        for index, (row, category) in enumerate(zip(rows, categories, strict=True)):
            if category is None and not row.mcc and row.status is Status.COMPLETED:
                hint = model_hint(row)
                if hint:
                    unknown[hint].append(index)
        hints = list(unknown)
        for start in range(0, len(hints), MODEL_BATCH_SIZE):
            batch = dict(enumerate(hints[start:start + MODEL_BATCH_SIZE]))
            try:
                async with asyncio.timeout(12):
                    result = await self._llm.complete(
                        [{"role": "system", "content": self._system_prompt},
                         {"role": "user", "content": json.dumps(batch, ensure_ascii=False)}],
                        response_format=CategoryBatch,
                    )
            except (APIError, StructuredOutputError, TimeoutError) as exc:
                logger.warning("Не удалось классифицировать операции выписки: %s", type(exc).__name__)
                break
            if isinstance(result, CategoryBatch):
                for key, hint in batch.items():
                    category = result.categories.get(str(key))
                    if category is not None:
                        for index in unknown[hint]:
                            categories[index] = category
        return [category or Category.OTHER for category in categories]

    async def parse(self, file_bytes: bytes, filename: str) -> list[Transaction]:
        rows = await asyncio.to_thread(read_statement, file_bytes, filename)
        ids = transaction_ids(rows)
        merchants = [merchant_name(row.description) for row in rows]
        categories = await self._categories(rows)
        labels = transaction_labels(rows, merchants, categories)
        return [
            Transaction(id=identifier, date=row.moment.date().isoformat(), description=row.description,
                        merchant=merchant, amount=float(row.amount), currency=row.currency, mcc=row.mcc,
                        category=category, status=row.status, labels=row_labels)
            for row, identifier, merchant, category, row_labels in zip(rows, ids, merchants, categories, labels, strict=True)
        ]

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_orchestrator
from app.main import create_app
from core.llm import ToolCall, ToolCallArgumentsError, ToolCallResult
from core.prompts import PromptReader
from core.schemas import Category, Label, Status
from ingestion.statement_parsing import StatementError
from ingestion.workflow_ingestion import WorkflowIngestion
from orchestrator.orchestrator import Orchestrator


SAMPLES = Path(__file__).resolve().parents[2] / "ingestion" / "statement_samples"
CASES = [case for manifest in (SAMPLES / "manifest.json", SAMPLES / "russian_extended" / "manifest.json",
                               SAMPLES / "holdout" / "manifest.json", SAMPLES / "bank_reference" / "manifest.json")
         for case in json.loads(manifest.read_text(encoding="utf-8"))["files"]]
REJECTED_CASES = {"closing_mismatch": "Итоги выписки расходятся",
                  "running_balance_mismatch": "Остатки по операциям выписки не сходятся",
                  "no_text_layer": "Нужен PDF с текстовым слоем"}


class CategoryLLM:
    def __init__(self, category=Category.OTHER):
        self.category = category
        self.requests = []

    async def complete_with_tools(self, messages, tools):
        self.requests.append(messages)
        categories = {key: self.category.value for key in json.loads(messages[-1]["content"])}
        return ToolCallResult(tool_call=ToolCall(tools[0]["function"]["name"], {"categories": categories}))


def workflow(llm=None):
    return WorkflowIngestion(llm or CategoryLLM(), PromptReader(), None)


def read_reference(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_operations(transactions, expected):
    distinct = [row for row in expected["operations"] if not row.get("is_exact_repeat")]
    assert len(transactions) == len(distinct)
    assert len({op.id for op in transactions}) == len(distinct)
    for op, row in zip(transactions, distinct, strict=True):
        assert op.date == (row.get("operation_date") or row["date"])
        assert " ".join(op.description.split()) == " ".join(row["description"].split())
        assert Decimal(str(op.amount)) == Decimal(row["account_amount"])
        assert op.currency == expected.get("currency", "RUB")
        assert op.status == Status(row.get("status", "completed"))
        assert op.mcc == row.get("mcc")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["input"])
def test_corpus(case):
    upload = SAMPLES / case["input"]
    expected = read_reference(SAMPLES / case["expected"])
    if case["scenario"] in REJECTED_CASES:
        with pytest.raises(StatementError, match=REJECTED_CASES[case["scenario"]]):
            asyncio.run(workflow().parse(upload.read_bytes(), upload.name))
        return

    operations = asyncio.run(workflow().parse(upload.read_bytes(), upload.name))
    check_operations(operations, expected)
    if case["scenario"] == "same_day":
        pair = [op for op in operations if op.amount in {-349.9, -12.75}]
        assert len(pair) >= 2
        assert all(Label.DUPLICATE not in op.labels for op in pair[-2:])


def test_reference_pdf_marks_subscriptions_and_anomaly():
    path = SAMPLES / "bank_reference" / "inputs" / "sber-multipage.pdf"
    operations = asyncio.run(workflow().parse(path.read_bytes(), path.name))
    subscriptions = [op for op in operations if "YANDEX*PLUS" in op.description]
    assert len(subscriptions) >= 3
    assert all(Label.SUBSCRIPTION in op.labels for op in subscriptions)
    assert sum(Label.RECURRING in op.labels for op in subscriptions) >= 3
    assert any(Label.ANOMALY in op.labels for op in operations if "TECHNOSKLAD" in op.description)


def test_tbank_csv_mcc_status_and_llm_fallback():
    text = (
        'Дата операции;Дата платежа;Номер карты;Статус;Сумма операции;Валюта операции;'
        'Сумма платежа;Валюта платежа;MCC;Описание\n'
        '01.02.2026 12:31:14;02.02.2026;*4417;OK;-2100,00;RUB;-2100,00;RUB;5411;Торговая точка\n'
        '02.02.2026 13:01:10;;*4417;FAILED;-810,20;RUB;-810,20;RUB;;Терминал\n'
        '03.02.2026 09:00:00;03.02.2026;*4417;OK;-15,00;USD;-1350,00;RUB;;Неизвестный поставщик\n'
    )
    llm = CategoryLLM(Category.HEALTH)
    ingestion = workflow(llm)
    operations = asyncio.run(ingestion.parse(text.encode("cp1251"), "card.csv"))
    assert [op.status for op in operations] == [Status.COMPLETED, Status.FAILED, Status.COMPLETED]
    assert [op.category for op in operations] == [Category.GROCERIES, Category.OTHER, Category.HEALTH]
    assert [(op.amount, op.currency) for op in operations] == [(-2100, "RUB"), (-810.2, "RUB"), (-1350, "RUB")]
    assert operations[0].mcc == "5411"
    assert len(llm.requests) == 1
    assert json.loads(llm.requests[0][-1]["content"]) == {
        "0": {"description": "Неизвестный поставщик", "direction": "debit"},
    }
    assert asyncio.run(ingestion.parse(text.encode("cp1251"), "again.csv"))[0].id == operations[0].id


@pytest.mark.parametrize(("description", "amount", "mcc", "bank_category", "expected"), [
    ("WAL-MART", "-100,00", "", "", Category.GENERAL_RETAIL),
    ("COSTCO GAS", "-100,00", "5300", "", Category.TRANSPORT),
    ("UBER *EATS", "-100,00", "4121", "", Category.DINING),
    ("Торговая точка", "-100,00", "5812", "", Category.DINING),
    ("OZON — телевизор", "-100,00", "5399", "Маркетплейсы", Category.ELECTRONICS),
    ("OZON Банк — перевод", "-100,00", "5399", "Маркетплейсы", Category.TRANSFERS),
    ("OZON*MARKETPLACE", "12,00", "5399", "Маркетплейсы", Category.MARKETPLACES),
    ("PAYROLL ACME", "100,00", "", "", Category.SALARY),
    ("DIRECT DEPOSIT ACME LTD PAYROLL", "100,00", "", "", Category.SALARY),
    ("DIRECT DEP GOVERNMENT BENEFITS", "100,00", "", "", Category.OTHER_INCOME),
    ("DIRECT DEP EMPLOYER LLC 252", "100,00", "", "", Category.OTHER_INCOME),
    ("DIRECT DEP", "100,00", "", "", Category.OTHER),
    ("СБП", "-100,00", "", "", Category.OTHER),
    ("NSF FEE NETFLIX", "-100,00", "5815", "Развлечения", Category.FINANCIAL_SERVICES),
    ("ATM WITHDRAWAL LAS VEGAS", "-100,00", "", "", Category.CASH),
    ("ATM CASH DEPOSIT MAIN STREET", "100,00", "", "", Category.CASH),
    ("ONLINE XFER FROM SAVINGS", "100,00", "", "", Category.TRANSFERS),
    ("ACH RENT", "-100,00", "", "", Category.HOUSING),
    ("BOOKING.COM", "-100,00", "", "", Category.TRAVEL),
    ("APPLE ICLOUD+", "-100,00", "", "", Category.ONLINE_SERVICES),
    ("HOME DEPOT", "-100,00", "", "", Category.HOME_GOODS),
    ("H&M", "-100,00", "", "", Category.CLOTHING),
])
def test_category_precedence(description, amount, mcc, bank_category, expected):
    text = (
        "Дата операции;Сумма операции;Валюта операции;Описание;MCC;Категория\n"
        f"04.09.2026 09:00:00;{amount};RUB;{description};{mcc};{bank_category}\n"
    )
    llm = CategoryLLM(Category.OTHER)
    [operation] = asyncio.run(workflow(llm).parse(text.encode(), "card.csv"))
    assert operation.category is expected
    assert not llm.requests
    if expected in {Category.TRANSFERS, Category.CASH, Category.SALARY, Category.OTHER_INCOME}:
        assert operation.merchant is None
    if expected is Category.FINANCIAL_SERVICES:
        assert Label.SUBSCRIPTION not in operation.labels


def test_category_fallback_can_use_new_category_only_for_matching_direction():
    text = (
        "Дата операции;Сумма операции;Валюта операции;Описание;MCC\n"
        "04.09.2026 09:00:00;100,00;RUB;Выплата ООО Север;9999\n"
        "05.09.2026 09:00:00;-100,00;RUB;Выплата ООО Север;9999\n"
    )
    llm = CategoryLLM(Category.OTHER_INCOME)
    credit, debit = asyncio.run(workflow(llm).parse(text.encode(), "card.csv"))
    assert (credit.category, debit.category) == (Category.OTHER_INCOME, Category.OTHER)
    assert [hint["direction"] for hint in json.loads(llm.requests[0][-1]["content"]).values()] == ["credit", "debit"]


@pytest.mark.parametrize("reply", [
    ToolCallResult(text='{"0": "health"}'),
    ToolCallResult(tool_call=ToolCall("submit_categories", {"0": "health"})),
    ToolCallResult(tool_call=ToolCall("submit_categories", {"categories": {"0": "нет такой"}})),
    ToolCallArgumentsError("submit_categories", "{"),
], ids=["text", "wrong_shape", "unknown_category", "broken_json"])
def test_import_survives_malformed_model_reply(reply):
    class BrokenLLM:
        async def complete_with_tools(self, messages, tools):
            if isinstance(reply, Exception):
                raise reply
            return reply

    text = "Дата операции;Сумма операции;Валюта операции;Описание\n04.09.2026;-500,00;RUB;Ветклиника Лапа\n"
    [operation] = asyncio.run(workflow(BrokenLLM()).parse(text.encode(), "card.csv"))
    assert operation.category == Category.OTHER


def test_malformed_model_reply_is_retried_once():
    class FlakyLLM(CategoryLLM):
        async def complete_with_tools(self, messages, tools):
            reply = await super().complete_with_tools(messages, tools)
            return ToolCallResult(text="health") if len(self.requests) == 1 else reply

    llm = FlakyLLM(Category.HEALTH)
    text = "Дата операции;Сумма операции;Валюта операции;Описание\n04.09.2026;-500,00;RUB;Ветклиника Лапа\n"
    [operation] = asyncio.run(workflow(llm).parse(text.encode(), "card.csv"))
    assert operation.category == Category.HEALTH
    assert len(llm.requests) == 2


def test_two_similar_payments_remain_and_receive_duplicate_label():
    text = (
        "Дата операции;Сумма операции;Валюта операции;Описание;MCC\n"
        "04.09.2026 09:00:00;-500,00;RUB;Магнит;5411\n"
        "04.09.2026 09:05:00;-500,00;RUB;Магнит;5411\n"
    )
    first, second = asyncio.run(workflow().parse(text.encode(), "card.csv"))
    assert first.id != second.id
    assert Label.DUPLICATE not in first.labels
    assert Label.DUPLICATE in second.labels


def test_tbank_csv_uses_account_currency_and_cyrillic_status():
    text = (
        'Дата операции;Сумма операции;Валюта операции;Сумма в валюте счёта;Валюта счёта;Статус;Описание\n'
        '01.09.2026 09:00:00;-10,00;EUR;-955,20;RUB;Ок;Магнит\n'
    )
    [op] = asyncio.run(workflow().parse(text.encode("utf-8-sig"), "card.csv"))
    assert (op.amount, op.currency, op.status) == (-955.2, "RUB", Status.COMPLETED)


def test_import_endpoint_returns_operations_and_handles_invalid_file():
    saved = []
    orchestrator = Orchestrator(workflow(), SimpleNamespace(save=saved.append), None)
    app = create_app()
    app.dependency_overrides[get_orchestrator] = lambda: orchestrator
    client = TestClient(app)
    case = next(case for case in CASES if case["input"] == "bank_reference/inputs/sber-short.pdf")
    upload = SAMPLES / case["input"]
    response = client.post("/statements/import", files={"file": (upload.name, upload.read_bytes(), "application/pdf")})
    assert response.status_code == 200
    assert len(response.json()) == case["unique_rows"]
    invalid = client.post("/statements/import", files={"file": ("broken.pdf", b"%PDF-not-a-pdf", "application/pdf")})
    assert invalid.status_code == 422
    assert len(saved) == 1

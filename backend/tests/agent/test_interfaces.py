import inspect
import sys
from pathlib import Path

# Нет backend/tests/conftest.py и pytest-конфига с pythonpath в репозитории (ещё не
# заведены) — добавляем корень backend в sys.path прямо здесь, чтобы `from agent...`/
# `from core...` разрешались так же, как при запуске приложения из backend/.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.schemas import Status  # noqa: E402

from agent.interfaces import (  # noqa: E402
    AgentSummaryResult,
    GuardrailResult,
    GuardrailViolation,
    SummaryQuery,
    Tools,
    TransactionFilter,
)


def test_transaction_filter_extended():
    # дефолт — пустой фильтр, обратная совместимость с одиночным status
    empty = TransactionFilter()
    assert empty.status is None
    assert empty.statuses is None
    assert empty.direction is None
    assert empty.order_by is None
    assert empty.limit is None

    # старый способ (одиночный status) продолжает работать и сериализуется как раньше
    single = TransactionFilter(status=Status.FAILED)
    dumped = single.model_dump(by_alias=True, exclude_none=True)
    assert dumped == {"status": "failed"}

    # multi-value status — новое поле, не ломающее одиночное
    multi = TransactionFilter(statuses=[Status.FAILED, Status.REVERSED])
    assert multi.statuses == [Status.FAILED, Status.REVERSED]
    assert multi.status is None

    # direction (доход/расход)
    income = TransactionFilter(direction="income")
    assert income.direction == "income"

    # order_by/limit для топ-N/«самая дорогая операция»
    top1 = TransactionFilter(order_by="amount", order_dir="desc", limit=1)
    assert top1.order_by == "amount"
    assert top1.order_dir == "desc"
    assert top1.limit == 1

    # amount_abs — сортировка по модулю суммы, без ловушки знака у "amount"
    # (расходы отрицательны, "самая крупная трата" на amount+desc отдала бы
    # самую мелкую — см. frontend/storage/index-tool-runner.test.ts)
    top_abs = TransactionFilter(order_by="amount_abs", order_dir="desc", limit=1)
    assert top_abs.order_by == "amount_abs"

    # alias dateFrom/dateTo по-прежнему работает (populate_by_name + by_alias dump)
    dated = TransactionFilter(date_from="2026-01-01", date_to="2026-01-31")
    dumped_dates = dated.model_dump(by_alias=True, exclude_none=True)
    assert dumped_dates == {"dateFrom": "2026-01-01", "dateTo": "2026-01-31"}


def test_get_summary_uses_agent_query_type():
    signature = inspect.signature(Tools.get_summary)
    params = list(signature.parameters.values())

    # (self, filter, query) -> AgentSummaryResult
    assert [p.name for p in params] == ["self", "filter", "query"]
    assert params[1].annotation is TransactionFilter
    assert params[2].annotation is SummaryQuery
    assert signature.return_annotation is AgentSummaryResult

    # новый тип запроса — не orchestrator.SummaryResult
    query = SummaryQuery(group_by="category", metric="sum")
    assert query.group_by == "category"
    assert query.metric == "sum"

    result = AgentSummaryResult(group_by="category", metric="sum", values={"groceries": 100.0})
    assert result.values == {"groceries": 100.0}
    # новый тип определён локально в agent.interfaces, а не импортирован/унаследован
    # из orchestrator.interfaces.SummaryResult
    assert AgentSummaryResult.__module__ == "agent.interfaces"
    from orchestrator.interfaces import SummaryResult

    assert AgentSummaryResult is not SummaryResult
    assert not issubclass(AgentSummaryResult, SummaryResult)


def test_guardrail_contract_importable():
    # типы импортируемы и инстанцируемы
    violation = GuardrailViolation(guardrail_id="G1", message="число не найдено среди tool call результатов")
    result = GuardrailResult(passed=False, violations=[violation])
    assert result.passed is False
    assert result.violations == [violation]

    ok = GuardrailResult(passed=True, violations=[])
    assert ok.violations == []

    # докстринги покрывают все G1-G10 из tools-and-guardrails.md
    docs = "\n".join(
        filter(
            None,
            [
                GuardrailResult.__doc__,
                GuardrailViolation.__doc__,
            ],
        )
    )
    for i in range(1, 11):
        assert f"G{i}" in docs, f"G{i} не описан в докстрингах гардрейл-контракта"

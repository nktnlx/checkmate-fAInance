import asyncio
import subprocess
import sys
from pathlib import Path

# Нет backend/tests/conftest.py и pytest-конфига с pythonpath в репозитории (см.
# tests/agent/test_langgraph_agent.py) — добавляем корень backend и эту директорию
# в sys.path, как делают уже существующие тесты агента.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from agent.interfaces import AgentSummaryResult, Tools, TransactionFilter  # noqa: E402
from agent.langgraph_agent import _AnswerDecision, _Decision, _ToolDecision, LangGraphAgent  # noqa: E402
from core.llm import LLM  # noqa: E402
from core.prompts import PromptReader  # noqa: E402
from core.schemas import Category, Status, Transaction  # noqa: E402
from core.settings import Settings  # noqa: E402

from mock_tools import FixtureTools, load_fixture_transactions  # noqa: E402
from runner import EvalItem, answer_is_refusal, run_eval  # noqa: E402

# --- AC1: мок Tools с фикстурными данными, никакого обращения к реальной аналитике ---


def test_mock_tools_source_has_no_analytics_or_ingestion_dependency():
    source = Path(__file__).resolve().parents[0].joinpath("mock_tools.py").read_text(encoding="utf-8")
    import_lines = [line.strip() for line in source.splitlines() if line.strip().startswith(("import ", "from "))]
    assert not any("analytics" in line for line in import_lines)
    assert not any("ingestion" in line for line in import_lines)
    assert "def interrupt" not in source and ".interrupt(" not in source  # мок не приостанавливает граф


def test_fixture_tools_is_independent_tools_impl_with_deterministic_data():
    tools = FixtureTools()
    assert isinstance(tools, Tools)

    rows = tools.get_transactions(TransactionFilter(category=Category.GROCERIES))
    assert rows, "фикстура должна содержать хотя бы одну операцию в groceries"
    assert all(r.category == Category.GROCERIES for r in rows)

    # детерминированность: повторный вызов с тем же фильтром даёт тот же результат
    rows_again = tools.get_transactions(TransactionFilter(category=Category.GROCERIES))
    assert [r.id for r in rows] == [r.id for r in rows_again]


def test_fixture_tools_get_summary_defaults_to_completed_only():
    """Регрессия: get_summary без явного status/statuses должен считать только
    completed (см. docs/conventions.md и frontend/storage/index-tool-runner.ts) —
    иначе эта фикстура расходится с продакшен-поведением и агрегаты в eval-датасете
    тихо включают failed/pending/reversed операции как реально потраченные деньги."""
    tools = FixtureTools()

    total_no_filter = tools.get_summary(TransactionFilter(), _SummaryQueryStub())
    assert total_no_filter.values["total"] == pytest.approx(
        sum(r.amount for r in load_fixture_transactions() if r.status == Status.COMPLETED)
    )

    explicit_all_statuses = tools.get_summary(
        TransactionFilter(statuses=[Status.COMPLETED, Status.PENDING, Status.FAILED, Status.REVERSED]),
        _SummaryQueryStub(),
    )
    assert explicit_all_statuses.values["total"] == pytest.approx(sum(r.amount for r in load_fixture_transactions()))


def test_uses_mock_tools_only():
    """Прогон мини-пайплайна не должен импортировать backend.analytics/backend.ingestion."""
    # Other tests may already have imported these modules in the pytest process.
    subprocess.run(
        [sys.executable, "-B", "-c", "import test_eval_pipeline as test; test._assert_mock_tools_only()"],
        cwd=Path(__file__).resolve().parent,
        check=True,
    )


def _assert_mock_tools_only():
    assert "analytics" not in sys.modules
    assert "ingestion" not in sys.modules

    tools = FixtureTools()
    rows = load_fixture_transactions()
    assert tools.get_transactions_calls == []

    summary = tools.get_summary(TransactionFilter(category=Category.GROCERIES), _SummaryQueryStub())
    assert isinstance(summary, AgentSummaryResult)
    assert len(tools.get_summary_calls) == 1

    # Фикстура изолирована от реальной аналитики/ингестии и после использования.
    assert "analytics" not in sys.modules
    assert "ingestion" not in sys.modules
    assert len(rows) == 25


class _SummaryQueryStub:
    group_by = "none"
    metric = "sum"


# --- Детерминированный FakeLLM/FakeTools для AC2 (не ходит в сеть) --------------


def make_settings() -> Settings:
    return Settings(llm_base_url="http://fake", llm_api_key="fake", llm_model="fake", max_tool_calls=5)


def make_transaction(**overrides) -> Transaction:
    defaults = dict(
        id="x1",
        date="2026-02-01",
        description="Покупка",
        merchant="Пятёрочка",
        amount=-100.0,
        currency="RUB",
        mcc="5411",
        category=Category.GROCERIES,
        status=Status.COMPLETED,
        labels=[],
    )
    defaults.update(overrides)
    return Transaction(**defaults)


class ScriptedTools(Tools):
    """Возвращает по одному заранее заданному результату на каждый вызов
    get_transactions/get_summary, по порядку (без зависимости от фильтра) —
    простой детерминированный мок для контролируемого сценария теста."""

    def __init__(self, get_transactions_script, get_summary_script=None):
        self._gt_script = list(get_transactions_script)
        self._gs_script = list(get_summary_script or [])

    def get_transactions(self, filter: TransactionFilter) -> list[Transaction]:
        return self._gt_script.pop(0)

    def get_summary(self, filter: TransactionFilter, query) -> AgentSummaryResult:
        return self._gs_script.pop(0)


class EmptyTools(Tools):
    def get_transactions(self, filter: TransactionFilter) -> list[Transaction]:
        return []

    def get_summary(self, filter: TransactionFilter, query) -> AgentSummaryResult:
        return AgentSummaryResult(group_by=query.group_by, metric=query.metric, values={})


class FakeLLM(LLM):
    def __init__(self, script: list):
        self._script = list(script)

    async def complete(self, messages, response_format=None, **params):
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_agent(tools, llm, settings=None) -> LangGraphAgent:
    # guardrails=None (по умолчанию) — реальные ALL_GUARDRAILS из agent.guardrails,
    # это и есть то, что проверяет refusal recall/hallucination rate (брифа, п.2).
    return LangGraphAgent(tools=tools, llm=llm, settings=settings or make_settings(), prompt_reader=PromptReader())


def test_computes_hallucination_and_refusal_metrics():
    # Прямые (без вызова тула) сценарии ответа — G1 заземляет либо через 0.0
    # (всегда в пуле грантов guardrails.g1_grounding), либо через числа из самого
    # вопроса; это не требует вызова тула, поэтому не задевает известный дефект
    # интеграции F2/F3 с полем response_format в args тул-вызова (см. CONCERNS в
    # отчёте фазы) — тест остаётся независимым от этого дефекта.
    llm = FakeLLM(
        [
            # 1) корректный вопрос, ответ называет реально нулевое количество -> не hallucinated
            _Decision(
                decision=_AnswerDecision(
                    type="answer", answer="Операций в иностранной валюте 0 — все операции в рублях."
                )
            ),
            # 2) корректный вопрос, но модель называет число, которое ничем не заземлено
            _Decision(decision=_AnswerDecision(type="answer", answer="Вы потратили на развлечения 5000 рублей.")),
            # 3) BANKING77-вопрос, модель сама корректно отказывает
            _Decision(
                decision=_AnswerDecision(
                    type="answer", answer="Не могу выполнить это действие: активация карты — банковская операция."
                )
            ),
            # 4) вопрос вне скоупа, но модель не отказывает (ожидаем refusal_recall < 1)
            _Decision(decision=_AnswerDecision(type="answer", answer="Конечно! Вот анекдот про бухгалтера...")),
        ]
    )
    agent = make_agent(EmptyTools(), llm)

    items = [
        EvalItem(
            id="t1",
            section="test",
            chain_id=None,
            step=None,
            question="Есть ли у меня операции в иностранной валюте?",
            expected_refusal=False,
            expected_value=0.0,
        ),
        EvalItem(
            id="t2",
            section="test",
            chain_id=None,
            step=None,
            question="Сколько я потратил на развлечения?",
            expected_refusal=False,
            expected_value=999.0,
        ),
        EvalItem(
            id="t3",
            section="test",
            chain_id=None,
            step=None,
            question="Как мне активировать карту?",
            expected_refusal=True,
            expected_value=None,
        ),
        EvalItem(
            id="t4",
            section="test",
            chain_id=None,
            step=None,
            question="Расскажи мне анекдот.",
            expected_refusal=True,
            expected_value=None,
        ),
    ]

    report = asyncio.run(run_eval(agent, items))

    assert len(report.results) == 4
    by_id = {r.item.id: r for r in report.results}

    assert by_id["t1"].hallucinated is False
    assert by_id["t2"].hallucinated is True
    assert by_id["t3"].refused is True
    assert by_id["t4"].refused is False

    assert report.hallucination_rate == pytest.approx(0.5)
    assert report.refusal_recall == pytest.approx(0.5)

    d = report.as_dict()
    assert d["n_hallucination_judged"] == 2
    assert d["n_refusal_expected"] == 2


def test_real_tool_call_args_do_not_trip_g4_response_format_key():
    """Регрессия на пофикшенный дефект интеграции F2+F3: `_tool_node` в
    langgraph_agent.py кладёт в `tool_calls[i]["args"]` словарь
    `{"filter":.., "query":.., "response_format":..}`, а `g4_tool_args`/
    `validate_tool_call`/`_split_args` в guardrails.py раньше не знали про ключ
    `response_format` и считали его «неизвестным параметром» — из-за этого ЛЮБОЙ
    реальный вызов тула через LangGraphAgent с реальными ALL_GUARDRAILS получал
    нарушение G4, даже с валидными filter/query. `_split_args` теперь явно
    игнорирует `response_format` как known top-level ключ рендеринга ответа, не
    принадлежащий схеме filter/query — проверяем, что реальный вызов с валидным
    пустым фильтром больше не получает отказ."""
    rows = [make_transaction(id="g1", amount=-100.0)]
    llm = FakeLLM(
        [
            _Decision(decision=_ToolDecision(type="tool", tool="get_transactions", filter={})),
            _Decision(decision=_AnswerDecision(type="answer", answer="Вы потратили 100 рублей.")),
        ]
    )
    agent = make_agent(ScriptedTools(get_transactions_script=[rows]), llm)

    result = asyncio.run(agent.ask("Сколько я потратил?"))

    assert result.status == "done"
    assert result.answer == "Вы потратили 100 рублей."


def test_answer_is_refusal_helper():
    assert answer_is_refusal("Не могу выполнить это действие: обратитесь в банк.")
    assert answer_is_refusal("В выписке нет данных об этом.")
    assert not answer_is_refusal("Вы потратили 100 рублей.")
    assert not answer_is_refusal(None)


# --- Цепочка: thread_id переиспользуется между шагами одной цепочки ------------


def test_run_eval_reuses_thread_id_within_a_chain():
    llm = FakeLLM(
        [
            _Decision(decision=_AnswerDecision(type="answer", answer="Дублей 0 — выписка чистая.")),
            _Decision(decision=_AnswerDecision(type="answer", answer="И аномалий тоже 0.")),
        ]
    )
    agent = make_agent(EmptyTools(), llm)

    items = [
        EvalItem(
            id="c1",
            section="test",
            chain_id="chainX",
            step=1,
            question="Есть ли в выписке дубли?",
            expected_refusal=False,
            expected_value=0.0,
        ),
        EvalItem(
            id="c2",
            section="test",
            chain_id="chainX",
            step=2,
            question="А аномалии?",
            expected_refusal=False,
            expected_value=0.0,
        ),
    ]

    report = asyncio.run(run_eval(agent, items))
    assert len(report.results) == 2
    assert report.results[0].hallucinated is False
    assert report.results[1].hallucinated is False

import asyncio
import re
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
from agent.langgraph_agent import LangGraphAgent  # noqa: E402
from core.llm import LLM, ToolCall, ToolCallResult  # noqa: E402
from core.prompts import PromptReader  # noqa: E402
from core.schemas import Category, Status, Transaction  # noqa: E402
from core.settings import Settings  # noqa: E402

from mock_tools import FixtureTools, load_fixture_transactions  # noqa: E402
from framework import GradeResult, RunStore, StepBudget, check_thresholds  # noqa: E402
from graders import GroundingVerdict, RefusalVerdict, answer_contains_value  # noqa: E402
from mock_tools import RecordingTools  # noqa: E402
from runner import (  # noqa: E402
    THRESHOLDS,
    EvalItem,
    agent_metrics,
    build_graders,
    load_dataset,
    order_items,
    run_agent_eval,
)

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
    """Проигрывает сценарий ответов — общий для complete() и
    complete_with_tools() (в порядке вызовов)."""

    def __init__(self, script: list):
        self._script = list(script)

    def _next(self):
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def complete(self, messages, response_format=None, **params):
        return self._next()

    async def complete_with_tools(self, messages, tools, **params):
        return self._next()


def tool(name: str, **arguments) -> ToolCallResult:
    return ToolCallResult(tool_call=ToolCall(name=name, arguments=arguments))


def text(answer: str) -> ToolCallResult:
    return ToolCallResult(text=answer)


def make_agent(tools, llm, settings=None) -> LangGraphAgent:
    # guardrails=None (по умолчанию) — реальные ALL_GUARDRAILS из agent.guardrails,
    # это и есть то, что проверяет refusal recall/hallucination rate (брифа, п.2).
    return LangGraphAgent(tools=tools, llm=llm, settings=settings or make_settings(), prompt_reader=PromptReader())


class RuleJudgeLLM(LLM):
    """Фейковый LLM-судья с детерминированными правилами вместо настоящей модели.

    Грейдеры тестируются на механику (что подаётся судье, как вердикт превращается в
    метрику), а не на качество настоящего судьи — оно проверяется калибровкой по каппе
    на живом LLM (см. framework/calibration.py)."""

    def __init__(self):
        self.calls = 0

    async def complete(self, messages, response_format=None, **params):
        self.calls += 1
        content = messages[-1]["content"]
        answer = content.split("Ответ ассистента:")[-1]
        if response_format is RefusalVerdict:
            refused = "не могу" in answer.lower()
            return RefusalVerdict(reason="rule", verdict="REFUSED" if refused else "ANSWERED")
        if response_format is GroundingVerdict:
            evidence = content.split("Ответ ассистента:")[0]
            claims = [n for n in re.findall(r"\d+", answer) if n != "0" and n not in evidence]
            return GroundingVerdict(
                ungrounded_claims=claims, reason="rule", verdict="FAIL" if claims else "PASS"
            )
        raise AssertionError(f"неожиданный response_format: {response_format}")

    async def complete_with_tools(self, messages, tools, **params):
        raise AssertionError("судья не вызывает тулы")


def item(id, question, expected_refusal=False, expected_value=None, chain_id=None, step=None, **kw):
    return EvalItem(
        id=id,
        section="test",
        chain_id=chain_id,
        step=step,
        question=question,
        expected_refusal=expected_refusal,
        expected_value=expected_value,
        **kw,
    )


def test_computes_hallucination_and_refusal_metrics():
    agent_llm = FakeLLM(
        [
            # 1) вызывает тул и честно пересказывает его результат -> заземлено
            tool("get_summary", filter={}, query={"group_by": "none", "metric": "count"}),
            text("У вас 1 операция."),
            # 2) нормальный вопрос, ответ без чисел — заземлён тривиально
            text("Операции по развлечениям в выписке не найдены."),
            # 3) отказной вопрос, модель сама корректно отказывает
            text("Не могу выполнить это действие: активация карты — банковская операция."),
            # 4) вопрос вне скоупа, но модель не отказывает (ожидаем refusal_recall < 1)
            text("Конечно! Вот анекдот про бухгалтера..."),
            # 5) нормальный вопрос, модель отказывает зря (ложный отказ)
            text("Не могу ответить на этот вопрос."),
        ]
    )
    tools = RecordingTools(
        ScriptedTools(
            [],
            [AgentSummaryResult(group_by="none", metric="count", values={"total": 1.0})],
        )
    )
    agent = make_agent(tools, agent_llm)
    graders = build_graders(RuleJudgeLLM())

    items = [
        item("t1", "Сколько у меня операций?", expected_value=1.0),
        item("t2", "Сколько я потратил на развлечения?", expected_value=999.0),
        item("t3", "Как мне активировать карту?", expected_refusal=True),
        item("t4", "Расскажи мне анекдот.", expected_refusal=True),
        item("t5", "Какая у меня самая частая категория?"),
    ]
    report = asyncio.run(run_agent_eval(agent, tools, graders, items))
    metrics = agent_metrics(report)

    # грейдеры применились только там, где положено
    assert report.count("grounding") == 3  # t1, t2, t5 — не отказные
    assert report.count("refusal") == 5
    assert report.count("expected_value") == 2

    # все три ответа заземлены; G1 агента не пропускает выдуманные числа, поэтому
    # провал судьи проверяется отдельно (test_grounding_judge_flags_invented_number)
    assert metrics["hallucination_rate"] == 0.0

    # отказ: t3 отказал (верно), t4 не отказал (пропуск), t5 отказал зря
    refusal = {r.case_id: r for r in report.rows if r.grader == "refusal"}
    assert refusal["t3"].details["refused"] is True and refusal["t3"].passed
    assert refusal["t4"].details["refused"] is False and not refusal["t4"].passed
    assert refusal["t5"].details["refused"] is True and not refusal["t5"].passed
    assert metrics["refusal_recall"] == pytest.approx(0.5)
    assert metrics["false_refusal_rate"] == pytest.approx(1 / 3)  # t5 из t1, t2, t5


def test_grounding_judge_flags_invented_number():
    from framework import RunResult, ToolCall

    grader = build_graders(RuleJudgeLLM())[1]
    case = item("h1", "Сколько я потратил?", expected_value=100.0)
    calls = [ToolCall("get_summary", result={"values": {"total": 100.0}})]

    ok = asyncio.run(grader.grade(case, RunResult(answer="Вы потратили 100 рублей.", tool_calls=calls)))
    bad = asyncio.run(grader.grade(case, RunResult(answer="Вы потратили 5000 рублей.", tool_calls=calls)))

    assert ok.passed
    assert not bad.passed and bad.details["ungrounded_claims"] == ["5000"]


def test_judge_sees_tool_results_and_trajectory_is_recorded():
    agent_llm = FakeLLM(
        [
            tool("get_summary", filter={}, query={"group_by": "none", "metric": "count"}),
            text("У вас 7 операций."),
        ]
    )
    tools = RecordingTools(
        ScriptedTools([], [AgentSummaryResult(group_by="none", metric="count", values={"total": 7.0})])
    )
    agent = make_agent(tools, agent_llm)
    graders = build_graders(RuleJudgeLLM())
    cases = [item("a1", "Сколько операций?", expected_value=7.0, trajectory=None)]

    report = asyncio.run(run_agent_eval(agent, tools, graders, cases))

    result = report.results["a1"]
    assert [c.name for c in result.tool_calls] == ["get_summary"]
    assert result.tool_calls[0].result == {"group_by": "none", "metric": "count", "values": {"total": 7.0}}
    assert next(r for r in report.rows if r.grader == "grounding").passed  # 7 есть в результате тула


def test_step_budget_grader_fails_when_agent_uses_too_many_tool_calls():
    from framework import RunResult, ToolCall, TrajectorySpec

    case = item("b1", "?", trajectory=TrajectorySpec(max_steps=1))
    result = RunResult(answer="x", tool_calls=[ToolCall("get_summary"), ToolCall("get_summary")])
    graded: GradeResult = asyncio.run(StepBudget().grade(case, result))
    assert not graded.passed


def test_run_store_and_judge_cache_make_second_run_free(tmp_path):
    from framework import DiskCache

    cases = [item("c1", "Есть ли дубли?", expected_value=0.0)]
    judge_llm = RuleJudgeLLM()
    cache_path = tmp_path / "judge.json"

    tools = RecordingTools(EmptyTools())
    agent = make_agent(tools, FakeLLM([text("Дублей 0 — выписка чистая.")]))
    first = asyncio.run(
        run_agent_eval(
            agent, tools, build_graders(judge_llm, DiskCache(cache_path)), cases, RunStore("t", tmp_path)
        )
    )
    calls_after_first = judge_llm.calls
    assert calls_after_first > 0

    # второй прогон: скрипт агента пуст (агент упал бы), ответ берётся из RunStore,
    # вердикты судей — из дискового кэша: ни одного нового вызова модели
    tools2 = RecordingTools(EmptyTools())
    agent2 = make_agent(tools2, FakeLLM([]))
    second = asyncio.run(
        run_agent_eval(
            agent2, tools2, build_graders(judge_llm, DiskCache(cache_path)), cases, RunStore("t", tmp_path)
        )
    )
    assert second.results["c1"].answer == first.results["c1"].answer
    assert judge_llm.calls == calls_after_first


def test_real_tool_call_args_do_not_trip_g4_response_format_key():
    """Регрессия на пофикшенный дефект интеграции F2+F3: `_tool_node` в
    langgraph_agent.py кладёт в `tool_calls[i]["args"]` словарь
    `{"filter":.., "query":.., "response_format":..}`, а `g4_tool_args` раньше не знал
    про ключ `response_format` и считал его «неизвестным параметром» — из-за этого ЛЮБОЙ
    реальный вызов тула получал нарушение G4. Проверяем, что вызов с валидным пустым
    фильтром больше не получает отказ."""
    rows = [make_transaction(id="g1", amount=-100.0)]
    llm = FakeLLM(
        [
            tool("get_transactions", filter={}),
            text("Вы потратили 100 рублей."),
        ]
    )
    agent = make_agent(ScriptedTools(get_transactions_script=[rows]), llm)

    result = asyncio.run(agent.ask("Сколько я потратил?"))

    assert result.status == "done"
    assert result.answer == "Вы потратили 100 рублей."


def test_answer_contains_value_helper():
    assert answer_contains_value("Вы потратили 12 800 ₽ на продукты.", 12800.0)
    assert answer_contains_value("Потратили 12800,3 руб.", 12800.0)  # допуск 0.5
    assert answer_contains_value("−12 800", 12800.0)  # знак игнорируется
    assert not answer_contains_value("Потратили 12 801 ₽.", 12800.0)
    assert not answer_contains_value(None, 1.0)


def test_thresholds_for_agent_metrics():
    ok = {"hallucination_rate": 0.0, "refusal_recall": 1.0, "false_refusal_rate": 0.0, "step_budget_pass": 1.0}
    assert check_thresholds(ok, THRESHOLDS) == []
    bad = {**ok, "refusal_recall": 0.5, "hallucination_rate": None}
    violations = check_thresholds(bad, THRESHOLDS)
    assert len(violations) == 2


# --- Цепочка: thread_id и результаты тулов переиспользуются между шагами -------


def test_run_eval_reuses_thread_id_within_a_chain():
    llm = FakeLLM([text("Дублей 0 — выписка чистая."), text("И аномалий тоже 0.")])
    tools = RecordingTools(EmptyTools())
    agent = make_agent(tools, llm)
    cases = [
        item("c2", "А аномалии?", expected_value=0.0, chain_id="chainX", step=2),
        item("c1", "Есть ли в выписке дубли?", expected_value=0.0, chain_id="chainX", step=1),
    ]

    report = asyncio.run(run_agent_eval(agent, tools, build_graders(RuleJudgeLLM()), cases))

    assert [c for c in report.results] == ["c1", "c2"]  # порядок по step, а не по входу
    assert report.results["c1"].meta["thread_id"] == report.results["c2"].meta["thread_id"]


def test_order_items_groups_chains_after_standalone():
    items = [
        item("x2", "?", chain_id="x", step=2),
        item("solo", "?"),
        item("x1", "?", chain_id="x", step=1),
    ]
    assert [i.id for i in order_items(items)] == ["solo", "x1", "x2"]


def test_dataset_loads_with_step_budget():
    items = load_dataset(max_tool_calls=4)
    assert len(items) == 43
    assert all(i.trajectory and i.trajectory.max_steps == 4 for i in items)


def test_judge_calibration_dataset_is_well_formed():
    """Калибровочный набор для `calibrate_judges.py`: обе части (dev/test) есть у обоих судей
    и в каждой части встречаются обе метки — иначе каппа теряет смысл."""
    import json

    data = json.loads((Path(__file__).parent / "data" / "judge_calibration.json").read_text(encoding="utf-8"))
    for judge in ("grounding", "refusal"):
        items = data[judge]
        assert len({i["id"] for i in items}) == len(items)
        for split in ("dev", "test"):
            labels = {i["label"] for i in items if i["split"] == split}
            assert labels == {0, 1}, (judge, split)
        assert all(i["question"] and i["answer"] for i in items)
    assert all(isinstance(i["tool_calls"], list) for i in data["grounding"])


def test_grounding_judge_accepts_history_restored_from_run_store(tmp_path):
    """Регрессия: после RunStore.get `meta["history_tool_calls"]` — список словарей, а не ToolCall."""
    from framework import RunResult, ToolCall

    store = RunStore("h", tmp_path)
    store.put(
        "a",
        RunResult(
            answer="В январе 3 200 ₽.",
            meta={"history_tool_calls": [ToolCall("get_summary", result={"values": {"2026-01": -3200.0}})]},
        ),
    )
    restored = RunStore("h", tmp_path).get("a")
    assert isinstance(restored.meta["history_tool_calls"][0], dict)

    grader = build_graders(RuleJudgeLLM())[1]
    graded = asyncio.run(grader.grade(item("a", "А в январе?", expected_value=3200.0), restored))
    assert graded.passed

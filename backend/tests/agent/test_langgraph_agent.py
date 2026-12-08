import asyncio
import sys
from pathlib import Path

# Нет backend/tests/conftest.py и pytest-конфига с pythonpath в репозитории (ещё не
# заведены) — добавляем корень backend в sys.path прямо здесь, как в test_interfaces.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402
from agent.interfaces import (  # noqa: E402
    AgentSummaryResult,
    GuardrailResult,
    GuardrailViolation,
    Tools,
    TransactionFilter,
)
import agent.langgraph_agent as langgraph_agent_module  # noqa: E402
from agent.langgraph_agent import (  # noqa: E402
    _REFUSAL_TEXT,
    _TOOLS_SCHEMA,
    LangGraphAgent,
)
from core.llm import LLM, ToolCall, ToolCallArgumentsError, ToolCallResult  # noqa: E402
from core.prompts import PromptReader  # noqa: E402
from core.schemas import Category, Status, Transaction  # noqa: E402
from core.settings import Settings  # noqa: E402
from agent.guardrails import ALL_GUARDRAILS  # noqa: E402


def make_settings(max_tool_calls: int = 5) -> Settings:
    return Settings(llm_base_url="http://fake", llm_api_key="fake", llm_model="fake", max_tool_calls=max_tool_calls)


def make_transaction(**overrides) -> Transaction:
    defaults = dict(
        id="t1",
        date="2026-01-05",
        description="Оплата",
        merchant="Пятёрочка",
        amount=-123.45,
        currency="RUB",
        mcc="5411",
        category=Category.GROCERIES,
        status=Status.COMPLETED,
        labels=[],
    )
    defaults.update(overrides)
    return Transaction(**defaults)


class FakeTools(Tools):
    def __init__(self, rows: list[Transaction]):
        self._rows = rows
        self.calls: list[tuple] = []

    def get_transactions(self, filter: TransactionFilter) -> list[Transaction]:
        self.calls.append(("get_transactions", filter))
        return self._rows

    def get_summary(self, filter: TransactionFilter, query) -> AgentSummaryResult:
        self.calls.append(("get_summary", filter, query))
        total = sum(row.amount for row in self._rows)
        return AgentSummaryResult(group_by=query.group_by, metric=query.metric, values={"total": total})


class FakeLLM(LLM):
    """Проигрывает заранее заданный сценарий ответов — общий для complete() и
    complete_with_tools() (в порядке вызовов); если очередной элемент
    сценария — исключение (экземпляр), кидает его вместо возврата значения."""

    def __init__(self, script: list):
        self._script = list(script)
        self.calls: list[dict] = []

    def _next(self):
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def complete(self, messages, response_format=None, **params):
        self.calls.append({"method": "complete", "messages": messages, "response_format": response_format, "tools": None})
        return self._next()

    async def complete_with_tools(self, messages, tools, **params):
        self.calls.append({"method": "complete_with_tools", "messages": messages, "response_format": None, "tools": tools})
        return self._next()


def tool(name: str, **arguments) -> ToolCallResult:
    """Сценарный ответ модели «вызвать тул» (нативный tool_call)."""
    return ToolCallResult(tool_call=ToolCall(name=name, arguments=arguments))


def text(answer: str) -> ToolCallResult:
    """Сценарный ответ модели текстом, без вызова тула."""
    return ToolCallResult(text=answer)


def contents(messages: list[dict]) -> list[str]:
    # assistant-сообщение с tool_calls несёт content=None (формат OpenAI chat API)
    return [m.get("content") or "" for m in messages]


def make_agent(tools, llm, settings=None, guardrails=None) -> LangGraphAgent:
    return LangGraphAgent(
        tools=tools,
        llm=llm,
        settings=settings or make_settings(),
        prompt_reader=PromptReader(),
        guardrails=guardrails if guardrails is not None else [],
    )


# --- AC2: решение модели — нативный tool-calling, без ручного JSON-протокола ---


def test_old_decision_protocol_removed():
    for name in ("_Decision", "_ToolDecision", "_AnswerDecision"):
        assert not hasattr(langgraph_agent_module, name)


def test_tools_schema_describes_three_native_tools():
    by_name = {t["function"]["name"]: t for t in _TOOLS_SCHEMA}
    assert set(by_name) == {"get_transactions", "get_summary", "calculate"}
    assert all(t["type"] == "function" for t in _TOOLS_SCHEMA)

    for name in ("get_transactions", "get_summary"):
        props = by_name[name]["function"]["parameters"]["properties"]
        assert "filter" in props
        assert props["response_format"]["enum"] == ["DETAILED", "CONCISE"]
        assert props["response_format"]["default"] == "CONCISE"
        # $ref-ы enum-ов фильтра резолвятся от корня parameters
        assert "Category" in by_name[name]["function"]["parameters"]["$defs"]
    assert "query" in by_name["get_summary"]["function"]["parameters"]["properties"]

    calc = by_name["calculate"]["function"]["parameters"]
    assert set(calc["required"]) == {"operation", "operands"}
    assert "percent_change" in calc["properties"]["operation"]["enum"]


def test_llm_receives_native_tools_schema():
    llm = FakeLLM([text("ответ")])
    agent = make_agent(FakeTools([]), llm, make_settings())

    asyncio.run(agent.ask("привет"))

    assert llm.calls[0]["method"] == "complete_with_tools"
    assert llm.calls[0]["tools"] is _TOOLS_SCHEMA


# --- AC1: невалидные аргументы тула не роняют агента, а дают исправимую ошибку ---


def test_invalid_tool_args_recoverable():
    rows = [make_transaction()]
    tools = FakeTools(rows)
    llm = FakeLLM(
        [
            tool("get_transactions", filter={"category": "not-a-real-category"}),
            tool("get_transactions", filter={}),
            text("Вот операции"),
        ]
    )
    agent = make_agent(tools, llm, make_settings(max_tool_calls=5))

    result = asyncio.run(agent.ask("покажи операции в категории 'путешествия'"))

    assert result.status == "done"
    assert result.answer == "Вот операции"
    # тул реально был вызван один раз успешно (первая, невалидная попытка не дошла до Tools)
    assert len(tools.calls) == 1


def test_misplaced_query_field_is_recoverable_not_silently_ignored():
    """Регрессия: direction — поле filter, а не query. Раньше SummaryQuery не
    запрещал лишние поля, поэтому `query: {"direction": "expense", ...}`
    молча игнорировался (агрегат считался БЕЗ фильтра по направлению —
    неверный ответ), а G4 ловил это только постфактум в _finalize, без шанса
    на повтор (жёсткий отказ). TransactionFilter/SummaryQuery теперь
    extra="forbid" — это превращается в исправимую ошибку ValidationError в
    _tool_node (F2.3), модель может повторить попытку, разместив direction
    в filter."""
    rows = [make_transaction(amount=-100.0)]
    tools = FakeTools(rows)
    llm = FakeLLM(
        [
            tool("get_summary", filter={}, query={"direction": "expense", "group_by": "none", "metric": "sum"}),
            tool("get_summary", filter={"direction": "expense"}, query={"group_by": "none", "metric": "sum"}),
            text("Вы потратили 100 рублей"),
        ]
    )
    agent = make_agent(tools, llm, make_settings(max_tool_calls=5))

    result = asyncio.run(agent.ask("сколько я всего потратил?"))

    assert result.status == "done"
    assert result.answer == "Вы потратили 100 рублей"
    # тул реально был вызван один раз успешно (первая, невалидная попытка не дошла до Tools)
    assert len(tools.calls) == 1
    assert tools.calls[0][2].group_by == "none"


def test_invalid_tool_args_do_not_raise_unhandled_exception():
    rows = [make_transaction()]
    tools = FakeTools(rows)
    llm = FakeLLM(
        [
            tool("get_transactions", filter={"status": "not-a-status"}),
            "окончательный ответ по уже полученным данным",
        ]
    )
    agent = make_agent(tools, llm, make_settings(max_tool_calls=1))

    # Бюджет кончается после единственного (невалидного) раунда — агент должен
    # вернуть явный ответ, а не упасть ValidationError'ом наружу.
    result = asyncio.run(agent.ask("какой-то вопрос"))
    assert result.status == "done"


# --- AC3: модель получает явное сообщение об оставшемся бюджете вызовов тулов ---


def test_tool_budget_signaled():
    rows = [make_transaction()]
    tools = FakeTools(rows)
    llm = FakeLLM(
        [
            tool("get_transactions", filter={}),
            text("готово"),
        ]
    )
    agent = make_agent(tools, llm, make_settings(max_tool_calls=2))

    result = asyncio.run(agent.ask("вопрос"))
    assert result.status == "done"

    # Первый вызов модели: budget не исчерпан (0 из 2 использовано, остался не последний)
    first_messages = llm.calls[0]["messages"]
    first_budget_texts = [m["content"] for m in first_messages if m["role"] == "system" and "Бюджет" in m["content"]]
    assert any("осталось 2" in text for text in first_budget_texts)

    # Второй вызов модели (после одного раунда): остался последний вызов тула —
    # сообщение должно явно это подчёркивать, до того как бюджет будет исчерпан.
    second_messages = llm.calls[1]["messages"]
    second_budget_texts = [m["content"] for m in second_messages if m["role"] == "system" and "Бюджет" in m["content"]]
    assert any("осталось 1" in text for text in second_budget_texts)
    assert any("последний доступный вызов" in text for text in second_budget_texts)


def test_tool_budget_exhausted_message_is_explicit():
    rows = [make_transaction()]
    tools = FakeTools(rows)
    llm = FakeLLM(
        [
            tool("get_transactions", filter={}),
            "окончательный ответ по уже полученным данным",
        ]
    )
    agent = make_agent(tools, llm, make_settings(max_tool_calls=1))

    result = asyncio.run(agent.ask("вопрос"))
    assert result.status == "done"
    assert result.answer == "окончательный ответ по уже полученным данным"

    # Второй вызов LLM (после исчерпания бюджета) — обычный complete без
    # response_format, но с явным сообщением об исчерпанном бюджете.
    second_call = llm.calls[1]
    assert second_call["method"] == "complete"
    assert second_call["tools"] is None
    assert second_call["response_format"] is None
    exhausted_texts = [m["content"] for m in second_call["messages"] if m["role"] == "system" and "исчерпан" in m["content"]]
    assert exhausted_texts


# --- AC4: CONCISE заметно короче DETAILED для одного и того же результата ---


def test_concise_shorter_than_detailed():
    rows = [make_transaction(id=f"t{i}", labels=[]) for i in range(5)]
    agent = make_agent(FakeTools(rows), FakeLLM([]), make_settings())

    detailed = agent._render_transactions(rows, "DETAILED")
    concise = agent._render_transactions(rows, "CONCISE")

    # Порог ослаблен с /2 до *0.7 после добавления status в CONCISE (живой баг:
    # без status агент не видит, отклонена ли операция, и считает её потраченными
    # деньгами) — CONCISE всё ещё заметно короче DETAILED, просто не вдвое.
    assert len(concise) <= len(detailed) * 0.7


def test_summary_concise_shorter_than_detailed():
    agent = make_agent(FakeTools([]), FakeLLM([]), make_settings())
    summary = AgentSummaryResult(group_by="category", metric="sum", values={"groceries": 100.0, "transport": 50.0})

    detailed = agent._render_summary(summary, "DETAILED")
    concise = agent._render_summary(summary, "CONCISE")

    assert len(concise) < len(detailed)


# --- Общий цикл: обычный ответ без вызова тулов ---


def test_ask_returns_direct_answer_without_tool_call():
    """Тул не нужен — нативный tool-calling выражает это ответом текстом
    (tool_call is None): агент сразу финализирует этот текст как ответ, ни
    один тул не вызывается, LLM вызвана ровно один раз."""
    tools = FakeTools([make_transaction()])
    llm = FakeLLM([text("прямой ответ")])
    agent = make_agent(tools, llm, make_settings())

    result = asyncio.run(agent.ask("привет"))

    assert result.status == "done"
    assert result.answer == "прямой ответ"
    assert tools.calls == []
    assert len(llm.calls) == 1
    assert llm.calls[0]["method"] == "complete_with_tools"


def test_tool_call_with_native_history_format():
    """Вызов тула записывается в LLM-транскрипт в формате OpenAI chat API:
    assistant-сообщение с tool_calls, затем role="tool" с тем же tool_call_id."""
    llm = FakeLLM([tool("get_transactions", filter={}), text("готово")])
    agent = make_agent(FakeTools([make_transaction()]), llm, make_settings())

    asyncio.run(agent.ask("покажи операции"))

    second_messages = llm.calls[1]["messages"]
    assistant_turn = next(m for m in second_messages if m.get("tool_calls"))
    tool_turn = next(m for m in second_messages if m["role"] == "tool")
    call = assistant_turn["tool_calls"][0]
    assert call["function"]["name"] == "get_transactions"
    assert tool_turn["tool_call_id"] == call["id"]
    assert "Результат тула" in tool_turn["content"]


def test_response_format_detailed_passed_through_tool_args():
    llm = FakeLLM([tool("get_transactions", filter={}, response_format="DETAILED"), text("готово")])
    agent = make_agent(FakeTools([make_transaction(mcc="5411")]), llm, make_settings())

    asyncio.run(agent.ask("покажи операции"))

    tool_turn = next(m for m in llm.calls[1]["messages"] if m["role"] == "tool")
    assert '"mcc"' in tool_turn["content"]  # DETAILED — полная запись, mcc есть только в ней


def test_response_format_defaults_to_concise():
    llm = FakeLLM([tool("get_transactions", filter={}), text("готово")])
    agent = make_agent(FakeTools([make_transaction(mcc="5411")]), llm, make_settings())

    asyncio.run(agent.ask("покажи операции"))

    tool_turn = next(m for m in llm.calls[1]["messages"] if m["role"] == "tool")
    assert '"mcc"' not in tool_turn["content"]


def test_malformed_tool_call_arguments_are_recoverable():
    """ToolCallArgumentsError (невалидный JSON в arguments от провайдера) не
    роняет запрос: модели сообщается об ошибке, раунд бюджета списывается,
    шаг LLM повторяется."""
    tools = FakeTools([make_transaction()])
    llm = FakeLLM(
        [
            ToolCallArgumentsError("get_transactions", "{not json"),
            tool("get_transactions", filter={}),
            text("Вот операции"),
        ]
    )
    agent = make_agent(tools, llm, make_settings(max_tool_calls=5))

    result = asyncio.run(agent.ask("покажи операции"))

    assert result.status == "done"
    assert result.answer == "Вот операции"
    assert len(tools.calls) == 1
    assert any("невалидным JSON" in c or "валидным JSON" in c for c in contents(llm.calls[1]["messages"]))
    budget_texts = [m["content"] for m in llm.calls[1]["messages"] if m["role"] == "system" and "Бюджет" in m["content"]]
    assert any("использовано 1" in t for t in budget_texts)


def test_malformed_tool_call_arguments_respect_budget():
    llm = FakeLLM([ToolCallArgumentsError("get_transactions", "{"), "ответ по имеющимся данным"])
    agent = make_agent(FakeTools([]), llm, make_settings(max_tool_calls=1))

    result = asyncio.run(agent.ask("вопрос"))

    assert result.status == "done"
    assert result.answer == "ответ по имеющимся данным"
    assert llm.calls[1]["method"] == "complete"


def test_unknown_tool_name_is_recoverable():
    tools = FakeTools([make_transaction()])
    llm = FakeLLM([tool("transfer_money", amount=100), tool("get_transactions", filter={}), text("Вот операции")])
    agent = make_agent(tools, llm, make_settings(max_tool_calls=5))

    result = asyncio.run(agent.ask("покажи операции"))

    assert result.status == "done"
    assert result.answer == "Вот операции"
    assert len(tools.calls) == 1
    tool_turns = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert tool_turns and "неизвестный тул" in tool_turns[0]["content"]


# --- Гардрейлы: generic точка вызова (F3 реализует сами проверки, не эта фаза) ---


def _fake_guardrail_always_passes(context: dict) -> GuardrailResult:
    return GuardrailResult(passed=True, violations=[])


def _fake_guardrail_always_fails(context: dict) -> GuardrailResult:
    return GuardrailResult(
        passed=False,
        violations=[GuardrailViolation(guardrail_id="G2", message="запрошено реальное банковское действие")],
    )


def test_guardrails_are_called_with_expected_context():
    seen_contexts = []

    def recording_guardrail(context: dict) -> GuardrailResult:
        seen_contexts.append(context)
        return GuardrailResult(passed=True, violations=[])

    rows = [make_transaction()]
    llm = FakeLLM(
        [
            tool("get_transactions", filter={}),
            text("вот твои операции"),
        ]
    )
    agent = make_agent(FakeTools(rows), llm, make_settings(), guardrails=[recording_guardrail])

    result = asyncio.run(agent.ask("покажи операции"))

    assert result.status == "done"
    assert len(seen_contexts) == 1
    context = seen_contexts[0]
    assert context["question"] == "покажи операции"
    assert context["draft_answer"] == "вот твои операции"
    assert len(context["tool_calls"]) == 1
    assert context["tool_calls"][0]["tool"] == "get_transactions"


def test_failing_guardrail_replaces_draft_answer():
    llm = FakeLLM([text("перевод выполнен")])
    agent = make_agent(
        FakeTools([]), llm, make_settings(), guardrails=[_fake_guardrail_always_passes, _fake_guardrail_always_fails]
    )

    result = asyncio.run(agent.ask("верни мне деньги за последнюю покупку"))

    assert result.status == "done"
    assert result.answer != "перевод выполнен"
    # Внутренний текст GuardrailViolation.message ("для логов/отладки", см.
    # agent/interfaces.py) наружу клиенту уходить не должен — только
    # человекочитаемый отказ по guardrail_id (_REFUSAL_TEXT).
    assert "запрошено реальное банковское действие" not in result.answer
    assert result.answer == _REFUSAL_TEXT["G2"]


def test_g4_semantic_arg_error_is_recoverable_before_tool_call():
    """date_from > date_to — ошибка, которую ловит только семантическая
    проверка guardrails.validate_tool_call (G4), а не типизация pydantic (даты
    по отдельности корректны). Раньше такой вызов реально уходил в Tools с
    противоречивыми аргументами и либо возвращал мусор, либо долетал до G4
    только в _finalize — жёстким отказом без права на повтор. Теперь G4
    проверяется в _tool_node ДО вызова Tools — это исправимая ошибка (F2.3),
    модель повторяет попытку в рамках бюджета, пользователь вообще не видит
    отказа."""
    rows = [make_transaction()]
    tools = FakeTools(rows)
    llm = FakeLLM(
        [
            tool("get_transactions", filter={"date_from": "2026-03-01", "date_to": "2026-01-01"}),
            tool("get_transactions", filter={}),
            text("Вот операции"),
        ]
    )
    agent = make_agent(tools, llm, make_settings(max_tool_calls=5))

    result = asyncio.run(agent.ask("покажи операции за период"))

    assert result.status == "done"
    assert result.answer == "Вот операции"
    # первая, противоречивая попытка не дошла до Tools — реально вызван один раз
    assert len(tools.calls) == 1


def test_same_thread_id_continues_conversation_history():
    """Многоходовой диалог: повторное ask() с тем же thread_id не начинает
    разговор с чистого листа — модель видит и предыдущий вопрос, и реально
    показанный пользователю финальный ответ (а не сырой JSON решения)."""
    llm = FakeLLM(
        [
            text("Ответ 1"),
            text("Ответ 2"),
        ]
    )
    agent = make_agent(FakeTools([]), llm)

    result1 = asyncio.run(agent.ask("Вопрос 1"))
    assert result1.status == "done"
    assert result1.answer == "Ответ 1"

    result2 = asyncio.run(agent.ask("Вопрос 2", thread_id=result1.thread_id))
    assert result2.status == "done"
    assert result2.answer == "Ответ 2"

    second_call_contents = contents(llm.calls[1]["messages"])
    assert any("Вопрос 1" in c for c in second_call_contents)
    assert any("Ответ 1" in c for c in second_call_contents)
    assert any("Вопрос 2" in c for c in second_call_contents)


def test_new_thread_id_starts_fresh_conversation():
    """Разные thread_id (как и None по умолчанию) не делят историю — второй
    вопрос без указания треда не должен видеть первый."""
    llm = FakeLLM(
        [
            text("Ответ 1"),
            text("Ответ 2"),
        ]
    )
    agent = make_agent(FakeTools([]), llm)

    asyncio.run(agent.ask("Вопрос 1"))
    asyncio.run(agent.ask("Вопрос 2"))

    second_call_contents = contents(llm.calls[1]["messages"])
    assert not any("Вопрос 1" in c for c in second_call_contents)


def test_followup_without_new_tool_call_is_grounded_by_prior_turn_in_same_thread():
    """Живая находка: второй вопрос того же треда без нового вызова тула,
    отвеченный по числу из ПРЕДЫДУЩЕГО хода (861,00 — реально пришло из тула в
    первом ходе), ложно считался G1 незаземлённым — context гардрейлов видел
    tool_calls только текущего хода. turn_summaries несёт это число через
    _GraphState.turn_summaries в context['history'] следующего хода (см.
    _finalize/ask()), используем здесь РЕАЛЬНЫЕ ALL_GUARDRAILS, а не фейки,
    чтобы проверить саму G1-проверку, а не только сантехнику треда."""
    rows = [make_transaction(amount=-861.0)]
    tools = FakeTools(rows)
    llm = FakeLLM(
        [
            tool("get_summary", filter={}, query={}),
            text("Вы потратили 861,00."),
            text("Да, верно, именно 861,00, как я и говорил."),
        ]
    )
    agent = make_agent(tools, llm, guardrails=ALL_GUARDRAILS)

    result1 = asyncio.run(agent.ask("Сколько я потратил?"))
    assert result1.status == "done"
    assert result1.answer == "Вы потратили 861,00."

    result2 = asyncio.run(agent.ask("Точно именно столько?", thread_id=result1.thread_id))

    assert result2.status == "done"
    assert result2.answer == "Да, верно, именно 861,00, как я и говорил."


# --- calculate: арифметика над уже полученными числами, без хождения в Tools ---


def test_calculate_tool_sums_operands_without_calling_tools():
    tools = FakeTools([])
    llm = FakeLLM(
        [
            tool("calculate", operation="sum", operands=[100.0, 250.5, 49.5]),
            text("Сумма — 400,00."),
        ]
    )
    agent = make_agent(tools, llm, guardrails=ALL_GUARDRAILS)

    result = asyncio.run(agent.ask("Сложи три числа"))

    assert result.status == "done"
    assert result.answer == "Сумма — 400,00."
    assert tools.calls == []  # calculate не трогает Tools/IndexAnalytics


def test_calculate_invalid_args_is_recoverable():
    tools = FakeTools([])
    llm = FakeLLM(
        [
            tool("calculate", operation="ratio", operands=[1.0, 0.0]),
            tool("calculate", operation="sum", operands=[1.0, 2.0]),
            text("Готово: 3,00."),
        ]
    )
    agent = make_agent(tools, llm, guardrails=ALL_GUARDRAILS)

    result = asyncio.run(agent.ask("Раздели на ноль"))

    assert result.status == "done"
    assert result.answer == "Готово: 3,00."
    # Ошибка возвращается модели как ответ на её tool_call (role="tool"), не как исключение.
    error_messages = [m["content"] for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert any("Ошибка вызова тула" in c for c in error_messages)

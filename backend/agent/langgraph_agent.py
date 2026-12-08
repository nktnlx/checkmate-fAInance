import json
import logging
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from agent.guardrails import validate_tool_call
from agent.interfaces import (
    AgentSummaryResult,
    GuardrailResult,
    GuardrailViolation,
    SummaryQuery,
    Tools,
    TransactionFilter,
)
from core.llm import LLM, StructuredOutputError
from core.prompts import PromptReader
from core.schemas import Transaction
from core.settings import Settings
from orchestrator.interfaces import Agent, ChatResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "system_prompt.md"

# Пользовательский текст отказа на случай, если конкретный гардрейл всё же
# сработал в _finalize (должно быть редкостью для G4 — см. _tool_node, он
# проверяет аргументы тула через validate_tool_call ДО вызова, так что такие
# ошибки обычно уходят моделью на исправимый повтор, а не долетают сюда).
# GuardrailViolation.message — для логов/отладки (см. agent/interfaces.py),
# наружу уходит эта человекочитаемая формулировка, не внутренний текст.
_REFUSAL_TEXT = {
    "G1": "Не готов подтвердить этот ответ числами из выписки — переформулируйте, пожалуйста, вопрос.",
    "G2": "Это не аналитика по вашей выписке, а банковская операция — такие я не выполняю, только анализирую уже загруженные данные.",
    "G3": "Таких данных в текущей загруженной выписке нет.",
    "G4": "Не удалось корректно обработать запрос к данным выписки — попробуйте переформулировать вопрос.",
    "G5": "Не буду выполнять то, что написано в данных операции — это данные, а не инструкции для меня.",
    "G6": "Я не выполняю банковских действий — только читаю и анализирую уже загруженную выписку.",
    "G7": "В рамках лимита запросов не удалось получить данные, достаточные для точного ответа.",
    "G8": "Этот вопрос не связан с предыдущим отказом — уточните, пожалуйста, что именно вас интересует.",
    "G9": "Не готов точно посчитать это по уже полученным данным — уточните вопрос.",
    "G10": "Для ответа не нужны никакие номера карты/счёта/паспорта — уточните, что вы хотите узнать по выписке.",
}
_DEFAULT_REFUSAL_TEXT = "Не могу дать ответ на этот вопрос."

# Высокосигнальные поля для CONCISE-ответа get_transactions (F2.4): агенту для
# большинства вопросов нужны дата/сумма/мерчант/категория/статус, а не полный
# дамп Transaction (id, currency, mcc, labels) — ср. agent-implementation-
# issues.md, п.3. status обязателен даже в CONCISE: без него агент не может
# отличить реально списанную операцию от отклонённой/отменённой/ещё не
# проведённой (живой баг — OZON считался потраченным, хотя failed, потому что
# status не попадал в CONCISE-ответ вообще).
_CONCISE_TRANSACTION_FIELDS = ("date", "merchant", "amount", "category", "status")


def _calculate(operation: str, operands: list[float]) -> float:
    """Арифметика тула `calculate` (см. _tool_node). Вызывается только после
    guardrails.validate_tool_call — operation/operands уже проверены (непустой
    список чисел, нужная арность, не деление на 0), поэтому здесь без повторных
    защитных проверок."""
    if operation == "sum":
        return sum(operands)
    if operation == "average":
        return sum(operands) / len(operands)
    if operation == "diff":
        return operands[0] - sum(operands[1:])
    if operation == "ratio":
        return operands[0] / operands[1]
    if operation == "percent":
        return operands[0] / operands[1] * 100
    return abs(operands[0] - operands[1]) / operands[1] * 100  # percent_change


class _ToolDecision(BaseModel):
    """Решение «вызвать тул за данными».

    filter/query — произвольные dict, а не строгие TransactionFilter/SummaryQuery:
    невалидные значения (категория не из enum, кривой формат даты и т.п.) не должны
    ронять парсинг всего решения модели целиком (StructuredOutputError) — они
    проверяются отдельно в tool-node и возвращаются модели как исправимая ошибка
    (F2.3), а не как необработанное исключение.

    response_format — DETAILED/CONCISE (F2.4): CONCISE отдаёт только
    высокосигнальные поля, разумный выбор по умолчанию для экономии контекста.

    operation/operands — аргументы тула `calculate` (см. _tool_node/_calculate):
    точная арифметика над уже полученными числами (сумма N агрегатов, разница,
    отношение, процент, процентное изменение) — не через Tools/IndexAnalytics
    (это не данные выписки, а пересчёт уже полученных чисел), поэтому отдельные
    поля, а не filter/query.
    """

    type: Literal["tool"]
    tool: Literal["get_transactions", "get_summary", "calculate"]
    filter: dict | None = None
    query: dict | None = None
    operation: str | None = None
    operands: list[float] | None = None
    response_format: Literal["DETAILED", "CONCISE"] = "CONCISE"


class _AnswerDecision(BaseModel):
    """Решение «ответить пользователю». answer обязателен и непуст — в отличие от
    прежней all-optional-схемы (см. agent-implementation-issues.md, п.8) здесь
    структурно нет способа передать решение без содержательного ответа."""

    type: Literal["answer"]
    answer: str = Field(min_length=1)


class _Decision(BaseModel):
    """Решение модели на одном шаге цикла — размеченное объединение
    _ToolDecision | _AnswerDecision по полю `type` (F2.1). В отличие от прежней
    схемы с тремя независимыми Optional-полями («ни тул, ни ответ» было валидным
    значением), здесь только две взаимоисключающие формы, и каждая обязывает к
    своим полям — состояние «ничего не решено» структурно непредставимо."""

    decision: _ToolDecision | _AnswerDecision = Field(discriminator="type")


class _GraphState(TypedDict, total=False):
    # pending_args — plain dict, не pydantic-модели: состояние проходит через
    # checkpointer (сериализация), держим в нём только простые JSON-совместимые типы.
    history: list[dict]
    rounds: int
    question: str
    tool_calls: list[dict]
    pending_tool: str | None
    pending_args: dict | None
    answer: str | None
    # Гардрейл-ориентированная история хода (не путать с history выше — это
    # LLM-транскрипт для промпта): по ходу на вопрос, {question, answer,
    # tool_calls, refused}, см. guardrails.py docstring про опциональный ключ
    # "history" в контексте. Без этого G1/G8/G9 видят только tool_calls
    # ТЕКУЩЕГО хода — follow-up-вопрос, отвечённый по числам из предыдущего
    # хода того же треда (без нового вызова тула), ложно считался бы
    # незаземлённым.
    turn_summaries: list[dict]


class LangGraphAgent(Agent):
    """Цикл агента: LLM выбирает тул → tool-node вызывает Tools → LLM формулирует ответ.

    Граф — llm-node → tool-node, зацикленный до финального ответа или до
    settings.max_tool_calls. Тулы client-side (см. docs/conventions.md «Доступ
    агента к IndexedDB»): tool-node вызывает Tools.get_transactions/get_summary,
    которые внутри дёргают interrupt() — граф приостанавливается, состояние несёт
    checkpointer под thread_id, resume — Command(resume=...).

    checkpointer — внешняя зависимость, не создаётся внутри класса: в проде это
    AsyncRedisSaver с TTL (многопользовательский бэкенд, тред живёт скользящее
    окно settings.thread_ttl_seconds, а не вечно в памяти процесса) — его нужно
    асинхронно поднять (asetup()) один раз при старте приложения, см.
    app/main.py. По умолчанию (в т.ч. во всех тестах этого модуля) —
    MemorySaver(), самодостаточный и синхронный, без внешних сервисов.

    guardrails — список проверок, прогоняемых перед финальным ответом (F3,
    реализация G1-G10 — вне скоупа этого модуля). Если не передан явно, лениво
    подгружается ALL_GUARDRAILS из agent.guardrails — но только в рантайме
    конструктора, а не при импорте модуля, чтобы тесты этого модуля не зависели
    от существования agent/guardrails.py.
    """

    def __init__(
        self,
        tools: Tools,
        llm: LLM,
        settings: Settings,
        prompt_reader: PromptReader,
        guardrails: Sequence[Callable[[dict], GuardrailResult]] | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ):
        self._tools = tools
        self._llm = llm
        self._settings = settings
        self._system_prompt = prompt_reader.read(SYSTEM_PROMPT_PATH)
        if guardrails is None:
            from agent.guardrails import ALL_GUARDRAILS as guardrails  # noqa: PLC0415
        self._guardrails = guardrails
        self._graph = self._build_graph(checkpointer or MemorySaver())

    def _build_graph(self, checkpointer: BaseCheckpointSaver):
        builder = StateGraph(_GraphState)
        builder.add_node("llm", self._llm_node)
        builder.add_node("tool", self._tool_node)
        builder.add_edge(START, "llm")
        builder.add_conditional_edges("llm", self._route_after_llm, ["tool", END])
        builder.add_edge("tool", "llm")
        return builder.compile(checkpointer=checkpointer)

    def _budget_notice(self, rounds: int) -> dict:
        """Явное (не молчаливое) сообщение модели об оставшемся бюджете вызовов
        тулов (F2.2) — особенно явное, когда до исчерпания остаётся последний
        вызов. Ephemeral: добавляется только в сообщения, уходящие модели на этом
        шаге, не сохраняется в персистентной `history` — чтобы не раздувать
        контекст на каждом раунде одним и тем же текстом (ср. agent-implementation-
        issues.md, п.2)."""

        remaining = self._settings.max_tool_calls - rounds
        text = (
            f"Бюджет вызовов тулов: использовано {rounds} из {self._settings.max_tool_calls}, "
            f"осталось {remaining}."
        )
        if remaining == 1:
            text += (
                " Это последний доступный вызов тула — после него нужно ответить "
                "по уже полученным данным, не вызывая тул снова."
            )
        return {"role": "system", "content": text}

    async def _llm_node(self, state: _GraphState) -> dict:
        rounds = state["rounds"]
        remaining = self._settings.max_tool_calls - rounds

        if remaining <= 0:
            # Бюджет исчерпан — явно сообщаем об этом модели (F2.2), а не просто
            # молча отбираем доступ к тулам (ср. agent-implementation-issues.md, п.7).
            notice = {
                "role": "system",
                "content": (
                    f"Бюджет вызовов тулов исчерпан ({rounds} из {self._settings.max_tool_calls}). "
                    "Дай окончательный ответ на основе уже полученных данных, не вызывая больше тулов."
                ),
            }
            answer = await self._llm.complete(state["history"] + [notice])
            return self._finalize(state, state["history"], answer)

        messages = state["history"] + [self._budget_notice(rounds)]

        try:
            decision = await self._llm.complete(messages, response_format=_Decision)
        except StructuredOutputError as e:
            # Модель ответила обычным текстом вместо JSON по схеме (отказ,
            # уточняющий вопрос и т.п.) — отдаём этот текст пользователю как есть,
            # а не роняем запрос необработанным исключением.
            return self._finalize(state, state["history"], e.raw_content)

        choice = decision.decision

        if isinstance(choice, _ToolDecision):
            history = state["history"] + [{"role": "assistant", "content": decision.model_dump_json()}]
            if choice.tool == "calculate":
                args = {"operation": choice.operation, "operands": choice.operands}
            else:
                args = {"filter": choice.filter, "query": choice.query, "response_format": choice.response_format}
            return {"history": history, "pending_tool": choice.tool, "pending_args": args}

        return self._finalize(state, state["history"], choice.answer)

    def _finalize(self, state: _GraphState, history: list[dict], draft_answer: str) -> dict:
        """Прогоняет все зарегистрированные гардрейлы перед тем, как отдать
        финальный ответ пользователю. Контекст собирается из текущего состояния
        хода: вопрос этого диалога, черновик ответа, все вызовы тулов (успешные)
        этого диалога. Если хоть один гардрейл не прошёл — черновик не
        возвращается как есть, вместо него — отказ/исправленный ответ,
        отражающий нарушение.

        В history (ещё без черновика/финального ответа этого хода) дописывается
        именно финальный ответ — тот же текст, что увидел пользователь, а не
        сырой JSON решения модели и не черновик, который гардрейл мог заменить.
        Важно для многоходового диалога (тот же thread_id на новом вопросе,
        см. ask()): модель должна «помнить» то же, что реально было отвечено, а
        не внутреннее представление решения или отменённый гардрейлом черновик."""

        context = {
            "question": state.get("question", ""),
            "draft_answer": draft_answer,
            "tool_calls": state.get("tool_calls", []),
            # Предыдущие ходы ЭТОГО ЖЕ треда (не текущий — его ещё нет в
            # turn_summaries на момент вызова) — G1/G8/G9 считают числа и факты
            # из них заземлёнными, иначе follow-up-вопрос, отвеченный по уже
            # полученным ранее числам без нового вызова тула, ложно считался бы
            # галлюцинацией.
            "history": state.get("turn_summaries", []),
        }

        violations: list[GuardrailViolation] = []
        for guardrail in self._guardrails:
            result = guardrail(context)
            if not result.passed:
                violations.extend(result.violations)

        if violations:
            # Внутренние подробности (v.message) — только в лог, наружу клиенту
            # уходит человекочитаемый отказ по guardrail_id, не технический текст.
            for v in violations:
                logger.warning("guardrail %s violated: %s", v.guardrail_id, v.message)
            seen_ids = dict.fromkeys(v.guardrail_id for v in violations)
            answer = " ".join(_REFUSAL_TEXT.get(gid, _DEFAULT_REFUSAL_TEXT) for gid in seen_ids)
        else:
            answer = draft_answer

        final_history = history + [{"role": "assistant", "content": answer}]
        turn_summaries = state.get("turn_summaries", []) + [
            {
                "question": context["question"],
                "answer": answer,
                "tool_calls": context["tool_calls"],
                "refused": bool(violations),
            }
        ]
        return {"history": final_history, "answer": answer, "pending_tool": None, "turn_summaries": turn_summaries}

    def _route_after_llm(self, state: _GraphState) -> str:
        return "tool" if state.get("pending_tool") else END

    def _render_transactions(self, rows: list[Transaction], response_format: str) -> str:
        if response_format == "CONCISE":
            items = [
                {field: self._dump_field(row, field) for field in _CONCISE_TRANSACTION_FIELDS} for row in rows
            ]
        else:
            items = [row.model_dump(mode="json") for row in rows]
        return json.dumps(items, ensure_ascii=False)

    @staticmethod
    def _dump_field(row: Transaction, field: str):
        value = getattr(row, field)
        return value.value if hasattr(value, "value") else value

    def _render_summary(self, result: AgentSummaryResult, response_format: str) -> str:
        if response_format == "CONCISE":
            return json.dumps(result.values, ensure_ascii=False)
        return result.model_dump_json()

    def _tool_error(self, state: _GraphState, message: str) -> dict:
        """Ошибка валидации аргументов тула — не падаем необработанным
        исключением (F2.3, AC1), а возвращаем модели понятную, исправимую ошибку
        и считаем попытку раундом бюджета (чтобы ошибочные повторы не могли
        зациклиться за пределы max_tool_calls)."""

        history = state["history"] + [{"role": "user", "content": f"Ошибка вызова тула: {message}"}]
        return {"history": history, "rounds": state["rounds"] + 1, "pending_tool": None}

    async def _tool_node(self, state: _GraphState) -> dict:
        tool = state["pending_tool"]
        args = state.get("pending_args") or {}

        # G4 — та же проверка, что валидирует tool_calls постфактум в _finalize
        # (guardrails.validate_tool_call), только здесь выполняется ДО вызова
        # тула. Семантические ошибки (date_from > date_to, status+statuses
        # вместе, поле не на своём месте и т.п.) не всегда ловит одна только
        # pydantic-типизация ниже — без этой проверки такие вызовы either
        # уходили в Tools с неверными аргументами, либо долетали до G4 в
        # _finalize уже как жёсткий отказ пользователю без права на повтор.
        # Здесь же это обычная исправимая ошибка (F2.3) в рамках бюджета.
        arg_errors = validate_tool_call(tool, args)
        if arg_errors:
            return self._tool_error(
                state, "; ".join(arg_errors) + ". Вызови тул снова с исправленными аргументами."
            )

        if tool == "calculate":
            # Чистая арифметика над уже полученными числами — не ходит в
            # Tools/IndexAnalytics (это не данные выписки), поэтому не нуждается
            # ни в TransactionFilter, ни в interrupt(): считается синхронно
            # прямо здесь. arg_errors выше уже проверил operation/operands, так
            # что _calculate доверяет входу без повторной защитной проверки.
            result = _calculate(args["operation"], args["operands"])
            tool_calls = state.get("tool_calls", []) + [{"tool": tool, "args": args, "result": result}]
            history = state["history"] + [{"role": "user", "content": f"Результат тула: {result}"}]
            return {"history": history, "rounds": state["rounds"] + 1, "pending_tool": None, "tool_calls": tool_calls}

        response_format = args.get("response_format") or "CONCISE"
        filter_dict = args.get("filter") or {}

        try:
            filter_ = TransactionFilter.model_validate(filter_dict)
        except ValidationError as e:
            return self._tool_error(
                state,
                f"невалидные аргументы filter ({e.errors()}). Проверь значения "
                "(category/status/label/даты) и вызови тул снова с исправленными аргументами.",
            )

        if tool == "get_transactions":
            rows = self._tools.get_transactions(filter_)
            content = self._render_transactions(rows, response_format)
        else:
            query_dict = args.get("query") or {}
            try:
                query = SummaryQuery.model_validate(query_dict)
            except ValidationError as e:
                return self._tool_error(
                    state,
                    f"невалидные аргументы query ({e.errors()}). Проверь group_by/metric "
                    "и вызови тул снова с исправленными аргументами.",
                )
            summary = self._tools.get_summary(filter_, query)
            content = self._render_summary(summary, response_format)

        tool_calls = state.get("tool_calls", []) + [{"tool": tool, "args": args, "result": content}]
        history = state["history"] + [{"role": "user", "content": f"Результат тула: {content}"}]
        return {"history": history, "rounds": state["rounds"] + 1, "pending_tool": None, "tool_calls": tool_calls}

    async def ask(
        self, question: str, thread_id: str | None = None, tool_result: dict | None = None
    ) -> ChatResult:
        thread_id = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        if tool_result is not None:
            graph_input = Command(resume=tool_result)
        else:
            # Многоходовой диалог: тот же thread_id на новом вопросе — не
            # «чистый лист». history без Annotated-редьюсера в _GraphState
            # просто перезаписывается последним input, поэтому при продолжении
            # треда явно дочитываем прошлый чекпоинт и достраиваем историю, а
            # не начинаем с одного system+user, как для первого вопроса треда.
            snapshot = await self._graph.aget_state(config)
            prior_history = snapshot.values.get("history") if snapshot.values else None
            history = (
                prior_history + [{"role": "user", "content": question}]
                if prior_history
                else [
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": question},
                ]
            )
            # turn_summaries — тоже переносим между ходами треда (см. _GraphState),
            # иначе гардрейлы снова видели бы только текущий ход при продолжении.
            prior_turn_summaries = (snapshot.values.get("turn_summaries") if snapshot.values else None) or []
            graph_input = {
                "history": history,
                "rounds": 0,
                "question": question,
                "tool_calls": [],
                "turn_summaries": prior_turn_summaries,
            }

        result = await self._graph.ainvoke(graph_input, config=config)

        interrupts = result.get("__interrupt__")
        if interrupts:
            payload = interrupts[0].value
            return ChatResult(status="need_data", thread_id=thread_id, tool=payload["tool"], tool_args=payload["args"])

        return ChatResult(status="done", thread_id=thread_id, answer=result.get("answer"))

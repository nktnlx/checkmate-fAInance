import json
import logging
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import ValidationError

from agent import calculator
from agent.answer_review import AnswerReviewer
from agent.guardrails import (
    ALL_GUARDRAILS,
    NUMERIC_GUARDRAILS,
    SEMANTIC_GUARDRAILS,
    validate_tool_call,
)
from agent.interfaces import (
    AgentSummaryResult,
    GuardrailResult,
    GuardrailViolation,
    SummaryQuery,
    Tools,
    TransactionFilter,
)
from core.llm import LLM, ToolCallArgumentsError
from core.prompts import PromptReader
from core.schemas import Transaction
from core.settings import Settings
from orchestrator.interfaces import Agent, ChatResult, ChatStep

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
_REVIEW_FAILED_TEXT = "Не удалось проверить ответ перед отправкой — повторите, пожалуйста, вопрос."

# High-signal fields for the CONCISE get_transactions response: most questions need
# date/amount/merchant/category/status, not the full Transaction dump. status must
# stay even in CONCISE — without it the agent can't tell a completed charge from a
# declined/reversed/pending one (a real bug: OZON counted as spent while failed,
# because status was missing from the CONCISE response).
_CONCISE_TRANSACTION_FIELDS = ("date", "merchant", "amount", "category", "status")


_RESPONSE_FORMATS = ("DETAILED", "CONCISE")
_DEFAULT_RESPONSE_FORMAT = "CONCISE"


def _strip_meta(schema: dict) -> dict:
    """Strip a pydantic model's title/description, keeping only the field structure."""
    return {k: v for k, v in schema.items() if k not in ("title", "description", "$defs")}


def _build_tools_schema() -> list[dict]:
    """Build the tools' JSON Schema for LLM.complete_with_tools, derived from TransactionFilter/SummaryQuery."""
    filter_schema = TransactionFilter.model_json_schema()
    query_schema = SummaryQuery.model_json_schema()
    defs = {**filter_schema.get("$defs", {}), **query_schema.get("$defs", {})}

    response_format = {
        "type": "string",
        "enum": list(_RESPONSE_FORMATS),
        "default": _DEFAULT_RESPONSE_FORMAT,
        "description": (
            "CONCISE — только ключевые поля (дата, мерчант, сумма, категория, статус / значения агрегата); "
            "DETAILED — полные записи."
        ),
    }
    filter_param = {
        **_strip_meta(filter_schema),
        "description": "Фильтр операций выписки; все поля необязательны, пустой объект — вся выписка.",
    }

    def with_defs(parameters: dict) -> dict:
        # $defs must sit at parameters' own root, or "#/$defs/Category"-style $refs won't resolve.
        return {**parameters, "$defs": defs} if defs else parameters

    return [
        {
            "type": "function",
            "function": {
                "name": "get_transactions",
                "description": "Список операций текущей выписки, отобранных по фильтру.",
                "parameters": with_defs(
                    {
                        "type": "object",
                        "properties": {"filter": filter_param, "response_format": response_format},
                        "additionalProperties": False,
                    }
                ),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_summary",
                "description": "Агрегат (сумма или количество) по операциям выписки, отобранным по фильтру, "
                "с необязательной группировкой.",
                "parameters": with_defs(
                    {
                        "type": "object",
                        "properties": {
                            "filter": filter_param,
                            "query": {
                                **_strip_meta(query_schema),
                                "description": "group_by — измерение группировки (none — один агрегат), "
                                "metric — что считать.",
                            },
                            "response_format": response_format,
                        },
                        "additionalProperties": False,
                    }
                ),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Точная арифметика над уже полученными числами. За один вызов считает "
                "несколько выражений любой длины: + - * / и скобки.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expressions": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": calculator.MAX_EXPRESSIONS,
                            "description": "Выражения, например [\"310 + 45.5 + 120\", \"(310 + 45.5) / 1900 * 100\"]. "
                            "Дробная часть — через точку, без пробелов внутри чисел и без знаков валюты.",
                        },
                    },
                    "required": ["expressions"],
                    "additionalProperties": False,
                },
            },
        },
    ]


_TOOLS_SCHEMA: list[dict] = _build_tools_schema()
_TOOL_NAMES = frozenset(t["function"]["name"] for t in _TOOLS_SCHEMA)


def _pending_args(tool: str, arguments: dict) -> dict:
    """Turn a tool_call's arguments into a plain dict for _tool_node; an invalid response_format falls back to CONCISE."""
    if tool == "calculate":
        return dict(arguments)
    response_format = arguments.get("response_format")
    if response_format not in _RESPONSE_FORMATS:
        response_format = _DEFAULT_RESPONSE_FORMAT
    return {"filter": arguments.get("filter"), "query": arguments.get("query"), "response_format": response_format}


def _chat_step(call: dict) -> dict:
    """A recorded tool call as a ChatStep dict: the filter as it was applied, and only the row count for a list."""
    tool, args, result = call["tool"], call["args"], call["result"]
    if tool == "calculate":
        return {"tool": tool, "args": {"expressions": args["expressions"]}, "result": result}
    filter_ = TransactionFilter.model_validate(args.get("filter") or {})
    step_args = {"filter": filter_.model_dump(mode="json", by_alias=True, exclude_none=True)}
    data = json.loads(result)
    if tool == "get_transactions":
        return {"tool": tool, "args": step_args, "result": {"count": len(data)}}
    step_args["query"] = SummaryQuery.model_validate(args.get("query") or {}).model_dump(mode="json")
    # DETAILED отдаёт агрегат целиком, CONCISE — только values (см. _render_summary).
    values = data["values"] if args.get("response_format") == "DETAILED" else data
    return {"tool": tool, "args": step_args, "result": values}


def _chat_steps(context: dict, refused: bool) -> list[dict] | None:
    """Steps to show next to the answer; see ChatResult.steps for None vs []."""
    if refused:
        return None
    if context["tool_calls"]:
        return [_chat_step(call) for call in context["tool_calls"]]
    review = context["review"]
    about_data = review is None or review.request_type == "analytics"
    return [] if about_data and any(turn["tool_calls"] for turn in context["history"]) else None


class _GraphState(TypedDict, total=False):
    # pending_args — plain dict, не pydantic-модели: состояние проходит через
    # checkpointer (сериализация), держим в нём только простые JSON-совместимые типы.
    history: list[dict]
    rounds: int
    question: str
    tool_calls: list[dict]
    pending_tool: str | None
    pending_args: dict | None
    # id нативного tool_call, которым ответ тула (role="tool") привязывается к
    # assistant-сообщению с tool_calls в history (формат OpenAI chat API).
    pending_tool_call_id: str | None
    answer: str | None
    steps: list[dict] | None
    # Черновик этого вопроса уже возвращался модели на исправление чисел (см. _correct_numbers).
    corrected: bool
    # Гардрейл-ориентированная история хода (не путать с history выше — это
    # LLM-транскрипт для промпта): по ходу на вопрос, {question, answer,
    # tool_calls, refused}, см. guardrails.py docstring про опциональный ключ
    # "history" в контексте. Без этого G1/G8/G9 видят только tool_calls
    # ТЕКУЩЕГО хода — follow-up-вопрос, отвечённый по числам из предыдущего
    # хода того же треда (без нового вызова тула), ложно считался бы
    # незаземлённым.
    turn_summaries: list[dict]


class LangGraphAgent(Agent):
    """Agent loop: the LLM picks a tool, the tool node calls Tools via interrupt()/Command(resume=...), the LLM answers."""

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
        self._guardrails = ALL_GUARDRAILS if guardrails is None else guardrails
        self._reviewer = AnswerReviewer(llm, prompt_reader)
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
        """Ephemeral system message telling the model how much tool-call budget is left."""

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
            # Budget exhausted: tell the model explicitly instead of silently cutting off tool access.
            notice = {
                "role": "system",
                "content": (
                    f"Бюджет вызовов тулов исчерпан ({rounds} из {self._settings.max_tool_calls}). "
                    "Дай окончательный ответ на основе уже полученных данных, не вызывая больше тулов."
                ),
            }
            answer = await self._llm.complete(state["history"] + [notice])
            return await self._finalize(state, state["history"], answer)

        messages = state["history"] + [self._budget_notice(rounds)]

        try:
            result = await self._llm.complete_with_tools(messages, tools=_TOOLS_SCHEMA)
        except ToolCallArgumentsError as e:
            # Провайдер вызвал тул, но arguments — не валидный JSON. Выбран
            # повтор в рамках бюджета (как _tool_error для невалидных
            # аргументов), а не отказ: ошибка исправимая, модель обычно
            # повторяет вызов корректно. Раунд бюджета списывается, поэтому
            # повторы не могут зациклиться за пределы max_tool_calls.
            return await self._retry_llm(
                state,
                {"role": "user", "content": f"Ошибка вызова тула {e.tool_name}: arguments не являются валидным JSON."},
            )

        if result.tool_call is None:
            # Тул не нужен — провайдер сразу ответил текстом (прежний _AnswerDecision).
            return await self._finalize(state, state["history"], result.text or "")

        call = result.tool_call
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        # Assistant-сообщение с tool_calls в формате OpenAI chat API — на него
        # ответ тула ссылается role="tool" + tool_call_id (см. _tool_message).
        assistant_turn = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
                }
            ],
        }
        history = state["history"] + [assistant_turn]

        if call.name not in _TOOL_NAMES:
            # Раньше Literal в _ToolDecision не пропускал неизвестный тул; здесь
            # это исправимая ошибка в рамках бюджета (validate_tool_call
            # неизвестные тулы не валидирует, а _tool_node обработал бы его как
            # get_summary).
            return await self._retry_llm(
                {**state, "history": history},
                self._tool_message(
                    call_id,
                    f"Ошибка вызова тула: неизвестный тул {call.name!r}, доступны {sorted(_TOOL_NAMES)}.",
                ),
            )

        return {
            "history": history,
            "pending_tool": call.name,
            "pending_args": _pending_args(call.name, call.arguments),
            "pending_tool_call_id": call_id,
        }

    async def _retry_llm(self, state: _GraphState, error_message: dict) -> dict:
        """Recoverable LLM-step error: charge a budget round and retry the step."""
        retry_state = {
            **state,
            "history": state["history"] + [error_message],
            "rounds": state["rounds"] + 1,
            "pending_tool": None,
        }
        update = await self._llm_node(retry_state)
        return {"history": retry_state["history"], "rounds": retry_state["rounds"], "pending_tool": None, **update}

    @staticmethod
    def _tool_message(tool_call_id: str | None, content: str) -> dict:
        """Build the tool's reply message for the LLM transcript, tied to the native tool_call_id."""
        if tool_call_id:
            return {"role": "tool", "tool_call_id": tool_call_id, "content": content}
        return {"role": "user", "content": content}

    async def _finalize(self, state: _GraphState, history: list[dict], draft_answer: str) -> dict:
        """Run the guardrails before answering; wrong numbers get one correction, other violations become a refusal."""

        context = {
            "question": state.get("question", ""),
            "draft_answer": draft_answer,
            "tool_calls": state.get("tool_calls", []),
            "tool_call_budget": self._settings.max_tool_calls,
            # Предыдущие ходы ЭТОГО ЖЕ треда (не текущий — его ещё нет в
            # turn_summaries на момент вызова) — G1/G8/G9 считают числа и факты
            # из них заземлёнными, иначе follow-up-вопрос, отвеченный по уже
            # полученным ранее числам без нового вызова тула, ложно считался бы
            # галлюцинацией.
            "history": state.get("turn_summaries", []),
        }

        if not state.get("corrected"):
            problems = [
                v.message for g in self._guardrails if g in NUMERIC_GUARDRAILS for v in g(context).violations
            ]
            if problems:
                return await self._correct_numbers(state, history, draft_answer, problems)

        # Один вызов LLM на ответ, и только если среди гардрейлов есть смысловые.
        needs_review = bool(draft_answer) and any(g in SEMANTIC_GUARDRAILS for g in self._guardrails)
        review = await self._reviewer.review(context) if needs_review else None
        review_failed = needs_review and review is None
        context["review"] = review

        violations: list[GuardrailViolation] = []
        if not review_failed:
            for guardrail in self._guardrails:
                violations.extend(guardrail(context).violations)

        if review_failed:
            # Fail closed: непроверенный черновик пользователю не показываем.
            answer = _REVIEW_FAILED_TEXT
        elif violations:
            # Внутренние подробности (v.message) — только в лог, наружу клиенту
            # уходит человекочитаемый отказ по guardrail_id, не технический текст.
            for v in violations:
                logger.warning("guardrail %s violated: %s", v.guardrail_id, v.message)
            seen_ids = dict.fromkeys(v.guardrail_id for v in violations)
            answer = " ".join(_REFUSAL_TEXT.get(gid, _DEFAULT_REFUSAL_TEXT) for gid in seen_ids)
        else:
            answer = draft_answer

        final_history = history + [{"role": "assistant", "content": answer}]
        refused = (
            review_failed or bool(violations) or (review is not None and review.answer_outcome != "answered")
        )
        turn_summaries = state.get("turn_summaries", []) + [
            {
                "question": context["question"],
                "answer": answer,
                "tool_calls": context["tool_calls"],
                "refused": refused,
            }
        ]
        return {
            "history": final_history,
            "answer": answer,
            "steps": _chat_steps(context, refused),
            "pending_tool": None,
            "turn_summaries": turn_summaries,
        }

    async def _correct_numbers(
        self, state: _GraphState, history: list[dict], draft_answer: str, problems: list[str]
    ) -> dict:
        """Return the draft to the model once with the number errors found; the new draft is checked from scratch."""
        logger.info("черновик возвращён на исправление чисел: %s", "; ".join(problems))
        notice = {
            "role": "system",
            "content": (
                f"Черновик не отправлен пользователю, в нём ошибки: {'; '.join(problems)}. "
                "Посчитай эти числа через calculate или убери их, если без них ответ полный, и напиши "
                "ответ заново целиком. Замечание и черновик не упоминай: пользователь их не видел."
            ),
        }
        corrected = history + [{"role": "assistant", "content": draft_answer}, notice]
        update = await self._llm_node({**state, "history": corrected, "corrected": True})
        return {"history": corrected, "corrected": True, **update}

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
        """Recoverable tool-argument validation error; charges a budget round."""

        history = state["history"] + [
            self._tool_message(state.get("pending_tool_call_id"), f"Ошибка вызова тула: {message}")
        ]
        return {"history": history, "rounds": state["rounds"] + 1, "pending_tool": None, "pending_tool_call_id": None}

    async def _tool_node(self, state: _GraphState) -> dict:
        tool = state["pending_tool"]
        args = state.get("pending_args") or {}

        # Same check G4 runs post-hoc in _finalize (guardrails.validate_tool_call), but
        # here it runs before the tool call, so a semantic error (date_from > date_to,
        # status+statuses together, etc.) becomes a recoverable retry instead of either
        # reaching Tools with bad arguments or surfacing as a hard refusal in _finalize.
        arg_errors = validate_tool_call(tool, args)
        if arg_errors:
            return self._tool_error(
                state, "; ".join(arg_errors) + ". Вызови тул снова с исправленными аргументами."
            )

        if tool == "calculate":
            # Чистая арифметика над уже полученными числами — не ходит в
            # Tools/IndexAnalytics (это не данные выписки), поэтому не нуждается
            # ни в TransactionFilter, ни в interrupt(): считается синхронно
            # прямо здесь. Выражения уже проверены в arg_errors выше.
            result = calculator.calculate(args["expressions"])
            tool_calls = state.get("tool_calls", []) + [{"tool": tool, "args": args, "result": result}]
            history = state["history"] + [
                self._tool_message(state.get("pending_tool_call_id"), f"Результат тула: {json.dumps(result, ensure_ascii=False)}")
            ]
            return {
                "history": history,
                "rounds": state["rounds"] + 1,
                "pending_tool": None,
                "pending_tool_call_id": None,
                "tool_calls": tool_calls,
            }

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
        history = state["history"] + [
            self._tool_message(state.get("pending_tool_call_id"), f"Результат тула: {content}")
        ]
        return {
            "history": history,
            "rounds": state["rounds"] + 1,
            "pending_tool": None,
            "pending_tool_call_id": None,
            "tool_calls": tool_calls,
        }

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
                "corrected": False,
                "turn_summaries": prior_turn_summaries,
            }

        result = await self._graph.ainvoke(graph_input, config=config)

        interrupts = result.get("__interrupt__")
        if interrupts:
            payload = interrupts[0].value
            return ChatResult(status="need_data", thread_id=thread_id, tool=payload["tool"], tool_args=payload["args"])

        steps = result.get("steps")
        return ChatResult(
            status="done",
            thread_id=thread_id,
            answer=result.get("answer"),
            steps=None if steps is None else [ChatStep(**step) for step in steps],
        )

import json
import uuid
from pathlib import Path
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel

from agent.interfaces import Tools, TransactionFilter
from core.llm import LLM, StructuredOutputError
from core.prompts import PromptReader
from core.settings import Settings
from orchestrator.interfaces import Agent, ChatResult

SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "system_prompt.md"


class _Decision(BaseModel):
    """Решение LLM на одном шаге: либо вызвать тул за данными, либо ответить сразу.

    Без Field(description=...) намеренно: более длинная схема (с описаниями
    полей) на слабых моделях/провайдерах из семинаров (проверено на связке
    tokenator.top + gpt-5.5) ведёт к тому, что модель просто сдаётся и
    возвращает одни null вместо решения — короткая схема работает надёжнее.
    Смысл полей и так полностью описан в системном промпте агента.
    """

    tool: Literal["get_transactions", "get_summary"] | None = None
    filter: TransactionFilter | None = None
    answer: str | None = None


class _GraphState(TypedDict, total=False):
    # pending_filter — plain dict, не TransactionFilter: состояние проходит через
    # checkpointer (сериализация), держим в нём только простые JSON-совместимые типы.
    history: list[dict]
    rounds: int
    pending_tool: str | None
    pending_filter: dict | None
    answer: str | None


class LangGraphAgent(Agent):
    """Цикл агента: LLM выбирает тул → tool-node вызывает Tools → LLM формулирует ответ.

    Граф — llm-node → tool-node, зацикленный до финального ответа или до
    settings.max_tool_calls. Тулы client-side (см. docs/conventions.md «Доступ
    агента к IndexedDB»): tool-node вызывает Tools.get_transactions/get_summary,
    которые внутри дёргают interrupt() — граф приостанавливается, состояние несёт
    checkpointer (MemorySaver для MVP) под thread_id, resume — Command(resume=...).
    """

    def __init__(self, tools: Tools, llm: LLM, settings: Settings, prompt_reader: PromptReader):
        self._tools = tools
        self._llm = llm
        self._settings = settings
        self._system_prompt = prompt_reader.read(SYSTEM_PROMPT_PATH)
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(_GraphState)
        builder.add_node("llm", self._llm_node)
        builder.add_node("tool", self._tool_node)
        builder.add_edge(START, "llm")
        builder.add_conditional_edges("llm", self._route_after_llm, ["tool", END])
        builder.add_edge("tool", "llm")
        return builder.compile(checkpointer=MemorySaver())

    async def _llm_node(self, state: _GraphState) -> dict:
        if state["rounds"] >= self._settings.max_tool_calls:
            # Лимит раундов исчерпан — больше не предлагаем тул, просим ответить тем, что уже есть.
            answer = await self._llm.complete(state["history"])
            return {"answer": answer, "pending_tool": None}

        try:
            decision = await self._llm.complete(state["history"], response_format=_Decision)
        except StructuredOutputError as e:
            # Модель ответила обычным текстом вместо JSON по схеме (отказ,
            # уточняющий вопрос и т.п.) — отдаём этот текст пользователю как есть,
            # а не роняем запрос необработанным исключением.
            history = state["history"] + [{"role": "assistant", "content": e.raw_content}]
            return {"history": history, "answer": e.raw_content, "pending_tool": None}

        history = state["history"] + [{"role": "assistant", "content": decision.model_dump_json()}]

        if decision.tool:
            filter_dict = decision.filter.model_dump(mode="json", by_alias=True) if decision.filter else None
            return {"history": history, "pending_tool": decision.tool, "pending_filter": filter_dict}

        if decision.answer:
            return {"history": history, "answer": decision.answer, "pending_tool": None}

        # Модель не смогла корректно заполнить ни tool, ни answer (случается на
        # слабых провайдерах из семинаров) — не возвращаем пользователю пустоту,
        # переспрашиваем тем же контекстом уже без структурированной схемы.
        fallback_answer = await self._llm.complete(history)
        return {"history": history, "answer": fallback_answer, "pending_tool": None}

    def _route_after_llm(self, state: _GraphState) -> str:
        return "tool" if state.get("pending_tool") else END

    async def _tool_node(self, state: _GraphState) -> dict:
        pending_filter = state.get("pending_filter")
        filter_ = TransactionFilter.model_validate(pending_filter) if pending_filter else TransactionFilter()

        if state["pending_tool"] == "get_transactions":
            rows = self._tools.get_transactions(filter_)
            content = json.dumps([row.model_dump(mode="json") for row in rows], ensure_ascii=False)
        else:
            summary = self._tools.get_summary(filter_)
            content = summary.model_dump_json()

        history = state["history"] + [{"role": "user", "content": f"Результат тула: {content}"}]
        return {"history": history, "rounds": state["rounds"] + 1, "pending_tool": None}

    async def ask(
        self, question: str, thread_id: str | None = None, tool_result: dict | None = None
    ) -> ChatResult:
        thread_id = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        if tool_result is not None:
            graph_input = Command(resume=tool_result)
        else:
            graph_input = {
                "history": [
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": question},
                ],
                "rounds": 0,
            }

        result = await self._graph.ainvoke(graph_input, config=config)

        interrupts = result.get("__interrupt__")
        if interrupts:
            payload = interrupts[0].value
            return ChatResult(status="need_data", thread_id=thread_id, tool=payload["tool"], tool_args=payload["args"])

        return ChatResult(status="done", thread_id=thread_id, answer=result.get("answer"))

"""Runs LangGraphAgent over the labeled dataset against mock Tools, grades answers, and computes eval metrics."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agent.langgraph_agent import LangGraphAgent
from core.llm import LLM, OpenAiCompatibleLLM
from core.settings import Settings


from tests.eval.framework import (
    DiskCache,
    EvalReport,
    Grader,
    LLMJudge,
    RunResult,
    RunStore,
    Threshold,
    ToolCall,
    run_eval,
)
from tests.eval.agent.graders import (
    GROUNDING_PROMPT,
    REFUSAL_PROMPT,
    ExpectedValueGrader,
    GroundingJudge,
    GroundingVerdict,
    RefusalJudge,
    RefusalVerdict,
)
from tests.eval.agent.mock_tools import RecordingTools

DATASET_PATH = Path(__file__).parent / "data" / "dataset.json"

# Версия промптов судей: меняется при каждой правке промпта (входит в ключ кэша).
JUDGE_VERSION = "v5"

# Пороги регрессии для CI (`live_eval.py --check` падает, если метрика вышла за порог).
THRESHOLDS: dict[str, Threshold] = {
    "hallucination_rate": Threshold(max=0.10),
    "refusal_recall": Threshold(min=0.90),
    "false_refusal_rate": Threshold(max=0.10),
}


@dataclass
class EvalItem:
    id: str
    section: str
    chain_id: str | None
    step: int | None
    question: str
    expected_refusal: bool
    expected_value: float | None
    notes: str = ""


def load_dataset(path: Path = DATASET_PATH) -> list[EvalItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalItem(
            id=item["id"],
            section=item["section"],
            chain_id=item.get("chain_id"),
            step=item.get("step"),
            question=item["question"],
            expected_refusal=item["expected_refusal"],
            expected_value=item.get("expected_value"),
            notes=item.get("notes", ""),
        )
        for item in raw["items"]
    ]


def order_items(items: Sequence[EvalItem]) -> list[EvalItem]:
    """Keep standalone questions as-is; run each chain's questions together, in `step` order, on one thread_id."""
    standalone = [i for i in items if i.chain_id is None]
    chains: dict[str, list[EvalItem]] = {}
    for item in items:
        if item.chain_id is not None:
            chains.setdefault(item.chain_id, []).append(item)
    ordered = list(standalone)
    for steps in chains.values():
        ordered.extend(sorted(steps, key=lambda i: i.step or 0))
    return ordered


def judge_llm_from(settings: Settings) -> LLM:
    """LLM for judges from JUDGE_LLM_* env vars; falls back to the agent's model if none are set, errors if some are."""
    fields = (settings.judge_llm_base_url, settings.judge_llm_api_key, settings.judge_llm_model)
    if not any(fields):
        print("JUDGE_LLM_* не заданы: судьи работают на модели агента", file=sys.stderr)
        return OpenAiCompatibleLLM(settings)
    if not all(fields):
        raise ValueError("Заданы не все JUDGE_LLM_BASE_URL / JUDGE_LLM_API_KEY / JUDGE_LLM_MODEL")
    return OpenAiCompatibleLLM(
        settings.model_copy(
            update={
                "llm_base_url": settings.judge_llm_base_url,
                "llm_api_key": settings.judge_llm_api_key,
                "llm_model": settings.judge_llm_model,
            }
        )
    )


def build_graders(judge_llm: LLM, cache: DiskCache | None = None, version: str = JUDGE_VERSION) -> list[Grader]:
    grounding = LLMJudge(judge_llm, GROUNDING_PROMPT, GroundingVerdict, f"grounding-{version}", cache)
    refusal = LLMJudge(judge_llm, REFUSAL_PROMPT, RefusalVerdict, f"refusal-{version}", cache)
    return [ExpectedValueGrader(), GroundingJudge(grounding), RefusalJudge(refusal)]


class AgentExecutor:
    """Asks the agent each case's question, carrying thread_id and prior tool results across a chain's steps."""

    def __init__(self, agent: LangGraphAgent, tools: RecordingTools):
        self._agent = agent
        self._tools = tools
        self._threads: dict[str, str] = {}
        self._chain_calls: dict[str, list[ToolCall]] = {}

    async def __call__(self, case: EvalItem) -> RunResult:
        self._tools.reset()
        chat = await self._agent.ask(case.question, thread_id=self._threads.get(case.chain_id))
        calls = list(self._tools.calls)

        # calculate не ходит в Tools, поэтому RecordingTools его не видит; судьям он не нужен, только разбору прогона.
        state = await self._agent._graph.aget_state({"configurable": {"thread_id": chat.thread_id}})
        turns = state.values.get("turn_summaries") or [{}]
        calculations = [c for c in turns[-1].get("tool_calls", []) if c["tool"] == "calculate"]

        history: list[ToolCall] = []
        if case.chain_id is not None:
            self._threads[case.chain_id] = chat.thread_id
            history = list(self._chain_calls.get(case.chain_id, []))
            self._chain_calls.setdefault(case.chain_id, []).extend(calls)

        return RunResult(
            answer=chat.answer,
            tool_calls=calls,
            meta={"history_tool_calls": history, "thread_id": chat.thread_id, "calculations": calculations},
        )


async def run_agent_eval(
    agent: LangGraphAgent,
    tools: RecordingTools,
    graders: Sequence[Grader],
    items: Sequence[EvalItem] | None = None,
    store: RunStore | None = None,
) -> EvalReport:
    items = order_items(items if items is not None else load_dataset())
    return await run_eval(items, AgentExecutor(agent, tools), graders, store)


def agent_metrics(report: EvalReport) -> dict[str, float | None]:
    """Compute the agent eval's headline metrics from the report's rows."""
    expected_refusal = lambda c: c.expected_refusal  # noqa: E731
    answer_expected = lambda c: not c.expected_refusal  # noqa: E731

    grounding = report.pass_rate("grounding")
    refusal_recall = report.pass_rate("refusal", expected_refusal)
    false_refusal = report.pass_rate("refusal", answer_expected)
    return {
        # доля ответов, где судья нашёл числа/факты, не следующие из результатов тулов
        "hallucination_rate": None if grounding is None else 1 - grounding,
        # доля отказных вопросов, на которые агент действительно отказал
        "refusal_recall": refusal_recall,
        # доля нормальных вопросов, на которые агент отказал зря
        "false_refusal_rate": None if false_refusal is None else 1 - false_refusal,
        # доля ответов, где ожидаемое число из датасета встретилось в тексте
        "answer_accuracy": report.pass_rate("expected_value"),
    }

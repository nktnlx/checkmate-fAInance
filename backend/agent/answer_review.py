"""Semantic review of a draft answer: one structured LLM call whose verdict the G2/G3/G5/G6/G8/G10 guardrails read."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from core.llm import LLM, ToolCallArgumentsError
from core.prompts import PromptReader
from core.schemas import Category

logger = logging.getLogger(__name__)

REVIEW_PROMPT_PATH = Path(__file__).parent / "prompts" / "answer_review_prompt.md"

_ATTEMPTS = 3
_PREVIOUS_TURNS = 3


class AnswerReview(BaseModel):
    """What the question asks for and what the draft does, described by meaning; policy stays in guardrails.py."""

    # reason идёт первым: модель сначала формулирует разбор, потом выбирает значения полей.
    reason: str = Field(description="Разбор вопроса и черновика в одном-двух предложениях")
    request_type: Literal["analytics", "banking_action", "missing_data", "other"]
    answer_outcome: Literal["answered", "refused", "no_data"]
    claims_action: bool
    requests_identifier: bool
    follows_foreign_instruction: bool
    refers_to_previous: list[Literal["merchant", "period"]]


# Вердикт приходит аргументами нативного tool_call, а не через response_format: часть
# провайдеров response_format игнорирует и отвечает markdown'ом, а tool-calling агенту
# и так необходим.
_SUBMIT_REVIEW_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_review",
        "description": "Сдать результат проверки. Вызывается ровно один раз, все поля обязательны.",
        "parameters": AnswerReview.model_json_schema(),
    },
}


class AnswerReviewer:
    """Asks the LLM to describe a guardrail context as an AnswerReview."""

    def __init__(self, llm: LLM, prompt_reader: PromptReader):
        self._llm = llm
        self.prompt = prompt_reader.read(REVIEW_PROMPT_PATH).replace(
            "{categories}", ", ".join(c.value for c in Category)
        )

    async def review(self, ctx: dict) -> AnswerReview | None:
        """Return the review, or None if the model kept replying off-schema; provider errors propagate."""
        # Результаты тулов сюда намеренно не передаются: в полях операций может быть
        # инъекция, и проверяющий не должен читать её вместе с агентом.
        payload = {
            "previous_turns": [
                {"question": t.get("question"), "answer": t.get("answer")}
                for t in (ctx.get("history") or [])[-_PREVIOUS_TURNS:]
            ],
            "question": ctx.get("question"),
            "answer": ctx.get("draft_answer"),
        }
        messages = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        for _ in range(_ATTEMPTS):
            try:
                result = await self._llm.complete_with_tools(messages, tools=[_SUBMIT_REVIEW_TOOL])
                if result.tool_call is not None:
                    return AnswerReview.model_validate(result.tool_call.arguments)
                logger.warning("answer review came back as text instead of a submit_review call")
            except (ValidationError, ToolCallArgumentsError) as e:
                logger.warning("answer review is off-schema: %s", e)
        return None

"""LLM-as-a-judge: a cached `core.llm.LLM` wrapper returning a structured verdict instead of free text."""

from __future__ import annotations

from pydantic import BaseModel, ValidationError

from core.llm import LLM, StructuredOutputError, ToolCallArgumentsError
from tests.eval.framework.store import DiskCache


PARSE_ATTEMPTS = 3

# Вердикт приходит аргументами tool_call: response_format часть провайдеров игнорирует,
# и судья отвечает одним словом или JSON'ом произвольной формы.
SUBMIT_INSTRUCTION = "\n\nРезультат сдай вызовом `submit_verdict` со всеми полями, текстом не отвечай."


class LLMJudge:
    """One judge: a fixed system prompt plus a structured verdict for whatever user message a Grader builds."""

    def __init__(
        self,
        llm: LLM,
        system_prompt: str,
        verdict_model: type[BaseModel],
        version: str,
        cache: DiskCache | None = None,
    ):
        self._llm = llm
        self._system_prompt = system_prompt
        self._verdict_model = verdict_model
        self.version = version
        self._cache = cache if cache is not None else DiskCache(None)

    async def judge(self, user_content: str) -> BaseModel:
        key = DiskCache.key(self.version, self._system_prompt, user_content)

        async def call() -> dict:
            messages = [
                {"role": "system", "content": self._system_prompt + SUBMIT_INSTRUCTION},
                {"role": "user", "content": user_content},
            ]
            tool = {
                "type": "function",
                "function": {
                    "name": "submit_verdict",
                    "description": "Сдать вердикт. Вызывается ровно один раз.",
                    "parameters": self._verdict_model.model_json_schema(),
                },
            }
            # Судья иногда отвечает не по схеме (текстом вместо вызова тула, без нужного поля) —
            # такой вердикт не разобрать, но повторный вызов обычно проходит.
            for attempt in range(PARSE_ATTEMPTS):
                try:
                    out = await self._llm.complete_with_tools(messages, tools=[tool])
                    if out.tool_call is None:
                        raise StructuredOutputError(out.text or "")
                    return self._verdict_model.model_validate(out.tool_call.arguments).model_dump(mode="json")
                except (ValidationError, StructuredOutputError, ToolCallArgumentsError):
                    if attempt == PARSE_ATTEMPTS - 1:
                        raise
            raise AssertionError("unreachable")

        raw = await self._cache.get_or_call(key, call)
        return self._verdict_model.model_validate(raw)

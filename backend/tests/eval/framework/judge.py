"""LLM-as-a-judge: обёртка над `core.llm.LLM` со структурным ответом и кэшем.

Судья — это тот же LLM, а значит он тоже ошибается. Поэтому (как в ДЗ 3, часть 1.2):
- вердикт — структурный (`verdict_model`, pydantic), а не текст, который надо разбирать;
- при каждой правке промпта меняют `version` — она входит в ключ кэша;
- согласие судьи с разметкой людей проверяют через каппу Коэна (`framework.calibration`).
"""

from __future__ import annotations

from pydantic import BaseModel

from core.llm import LLM
from framework.store import DiskCache


class LLMJudge:
    """Один «судья»: фиксированный системный промпт + структурный вердикт.

    Конкретный грейдер (`Grader`) собирает пользовательское сообщение из кейса и
    результата прогона, а судья отвечает на него вердиктом `verdict_model`.
    """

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
            out = await self._llm.complete(
                [
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_content},
                ],
                response_format=self._verdict_model,
            )
            return out.model_dump(mode="json")

        raw = await self._cache.get_or_call(key, call)
        return self._verdict_model.model_validate(raw)

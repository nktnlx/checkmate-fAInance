from abc import ABC, abstractmethod

from openai import AsyncOpenAI

from core.settings import Settings


class LLM(ABC):
    @abstractmethod
    async def complete(self, messages: list[dict]) -> str: ...


class OpenAiCompatibleLLM(LLM):
    """Работает с любым OpenAI-совместимым провайдером через base_url + api_key —
    как в семинарах курса (Neural Deep, llm7.io, Mistral и т.п.), а не конкретно
    с OpenAI или Anthropic.

    Асинхронный: вызов провайдера — сетевой I/O, под FastAPI/LangGraph должен быть
    await, а не блокировать event loop синхронным клиентом.

    Rate-limit (E.18) и логирование вызовов (D.14) — детали реализации, спрятаны внутри.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._client = AsyncOpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)

    async def _rate_limit(self) -> None:
        # TODO: ограничение частоты запросов к LLM-провайдеру
        pass

    async def _log_call(self, messages: list[dict], response: str) -> None:
        # TODO: логировать промпт, ответ, токены, латентность
        pass

    async def complete(self, messages: list[dict]) -> str:
        await self._rate_limit()
        # TODO: await self._client.chat.completions.create(model=self._settings.llm_model, messages=messages)
        response = "mock-llm-response"
        await self._log_call(messages, response)
        return response

import logging
import time
from abc import ABC, abstractmethod

from langchain_core.rate_limiters import InMemoryRateLimiter
from openai import AsyncOpenAI
from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel

from core.settings import Settings

logger = logging.getLogger(__name__)


class LLM(ABC):
    @abstractmethod
    async def complete(
        self,
        messages: list[dict],
        response_format: type[BaseModel] | None = None,
        **params,
    ) -> str | BaseModel: ...


class OpenAiCompatibleLLM(LLM):
    """Работает с любым OpenAI-совместимым провайдером через base_url + api_key —
    как в семинарах курса (Neural Deep, llm7.io, Mistral и т.п.), а не конкретно
    с OpenAI или Anthropic.

    complete() — единая точка входа и для чат-ответа строкой, и для structured
    output: если передан response_format (pydantic-класс), вызывается
    chat.completions.parse(...) и возвращается распарсенный объект этого класса,
    иначе — обычный chat.completions.create(...) и строка. Системный промпт — не
    отдельный параметр, а обычное сообщение с role="system" внутри messages.
    Нужно и агенту (выбор тула, формулировка ответа), и воркфлоу (категоризация)
    — оба зовут один и тот же LLM.complete(...).

    Асинхронный: вызов провайдера — сетевой I/O, под FastAPI/LangGraph должен быть
    await, а не блокировать event loop синхронным клиентом.

    Rate-limit (E.18) — InMemoryRateLimiter из семинаров (token bucket, общий на все
    вызовы через этот инстанс) и логирование вызовов (D.14) — детали реализации,
    спрятаны внутри.
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self._client = AsyncOpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
        self._rate_limiter = InMemoryRateLimiter(
            requests_per_second=settings.llm_requests_per_minute / 60,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        )

    async def _rate_limit(self) -> None:
        await self._rate_limiter.aacquire()

    def _log_call(
        self,
        messages: list[dict],
        response: str | BaseModel,
        *,
        latency_seconds: float,
        usage: CompletionUsage | None,
    ) -> None:
        logger.info(
            "llm call model=%s latency=%.2fs prompt_tokens=%s completion_tokens=%s",
            self._settings.llm_model,
            latency_seconds,
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
        )
        logger.debug("llm messages=%s response=%r", messages, response)

    async def complete(
        self,
        messages: list[dict],
        response_format: type[BaseModel] | None = None,
        **params,
    ) -> str | BaseModel:
        await self._rate_limit()
        started_at = time.monotonic()

        if response_format is not None:
            completion = await self._client.chat.completions.parse(
                model=self._settings.llm_model,
                messages=messages,
                response_format=response_format,
                **params,
            )
            response: str | BaseModel = completion.choices[0].message.parsed
        else:
            completion = await self._client.chat.completions.create(
                model=self._settings.llm_model,
                messages=messages,
                **params,
            )
            response = completion.choices[0].message.content

        self._log_call(
            messages,
            response,
            latency_seconds=time.monotonic() - started_at,
            usage=completion.usage,
        )
        return response

import json
import logging
import re
import time
from abc import ABC, abstractmethod

from langchain_core.rate_limiters import InMemoryRateLimiter
from openai import AsyncOpenAI
from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel, ValidationError

from core.settings import Settings

logger = logging.getLogger(__name__)


class StructuredOutputError(Exception):
    """response_format не распарсился из ответа провайдера — не любой провайдер
    реально соблюдает structured output, иногда модель просто пишет обычный
    текст вместо JSON (отказ, уточняющий вопрос и т.п.). raw_content — что он
    прислал, чтобы вызывающий код мог сам решить, что с этим делать, вместо
    необработанного исключения, роняющего запрос."""

    def __init__(self, raw_content: str):
        super().__init__(f"LLM не вернул валидный JSON по схеме: {raw_content!r}")
        self.raw_content = raw_content


class LLM(ABC):
    @abstractmethod
    async def complete(
        self,
        messages: list[dict],
        response_format: type[BaseModel] | None = None,
        **params,
    ) -> str | BaseModel: ...


def _extract_json(text: str) -> str:
    """Многие OpenAI-совместимые провайдеры (в т.ч. из семинаров) не поддерживают
    строгий structured output и просто пишут JSON как текст — иногда обёрнутым в
    ```markdown-забор``` или с комментарием рядом. Достаём первый JSON-объект
    из текста вместо того, чтобы требовать идеально чистый вывод (как
    get_json_from_result в семинаре 2)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


class OpenAiCompatibleLLM(LLM):
    """Работает с любым OpenAI-совместимым провайдером через base_url + api_key —
    как в семинарах курса (Neural Deep, llm7.io, Mistral и т.п.), а не конкретно
    с OpenAI или Anthropic.

    complete() — единая точка входа и для чат-ответа строкой, и для structured
    output. Для response_format (pydantic-класс) схема явно показывается модели
    текстом в промпте (как schema_in_prompt в семинаре 2), а не только через
    параметр response_format API — многие провайдеры из семинаров (например,
    через tokenator.top) не умеют в строгий structured output и просто пишут
    JSON как текст, иногда с markdown-разметкой вокруг; вызываем обычный
    chat.completions.create(...) и сами достаём и валидируем JSON из ответа
    (_extract_json), вместо chat.completions.parse(...), который на таких
    провайдерах падает или тихо не вызывает тул. Системный промпт — не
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
            schema = json.dumps(response_format.model_json_schema(), ensure_ascii=False)
            schema_messages = messages + [
                {
                    "role": "system",
                    "content": (
                        "Ответь строго одним JSON-объектом по этой JSON-схеме, без "
                        f"markdown-разметки (без ```) и без текста до или после JSON:\n{schema}"
                    ),
                }
            ]
            completion = await self._client.chat.completions.create(
                model=self._settings.llm_model,
                messages=schema_messages,
                **params,
            )
            content = completion.choices[0].message.content or ""
            try:
                response: str | BaseModel = response_format.model_validate_json(_extract_json(content))
            except ValidationError as e:
                logger.warning("llm вернул не-JSON при response_format=%s: %r", response_format.__name__, content)
                raise StructuredOutputError(content) from e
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

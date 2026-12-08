import json
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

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


class ToolCallArgumentsError(Exception):
    """Провайдер вызвал тул (нативный tool-calling, не ручной JSON-протокол), но
    arguments пришли не валидным JSON — на практике редкость, но не теоретическая
    (сетевой глюк/урезанный ответ по лимиту токенов), и в отличие от
    StructuredOutputError здесь нет текстового fallback-содержимого, которое
    можно отдать как есть: это сломанный вызов тула, а не обычный ответ.
    raw_arguments — сырая строка, чтобы вызывающий код мог залогировать/решить,
    что делать (например, вернуть модели исправимую ошибку), вместо
    необработанного json.JSONDecodeError."""

    def __init__(self, tool_name: str, raw_arguments: str):
        super().__init__(f"LLM вызвал тул {tool_name!r} с невалидным JSON в arguments: {raw_arguments!r}")
        self.tool_name = tool_name
        self.raw_arguments = raw_arguments


@dataclass
class ToolCall:
    """Один вызов тула, который попросил сделать провайдер: имя + уже
    распарсенные (не сырая JSON-строка) аргументы."""

    name: str
    arguments: dict


@dataclass
class ToolCallResult:
    """Результат complete_with_tools — размеченное объединение «провайдер хочет
    вызвать тул» (tool_call заполнен, text — None) и «провайдер ответил текстом,
    тул не нужен» (text заполнен, tool_call — None), ровно то, что реально можно
    получить от нативного OpenAI-совместимого tool-calling API за один ответ
    (message.tool_calls ИЛИ message.content, см. OpenAiCompatibleLLM.complete_with_tools).
    Датакласс, а не BaseModel: здесь не нужна JSON-(де)сериализация или валидация
    схемы, только структурная проверка на стороне вызывающего кода (if result.tool_call)."""

    tool_call: ToolCall | None = None
    text: str | None = None


class LLM(ABC):
    @abstractmethod
    async def complete(
        self,
        messages: list[dict],
        response_format: type[BaseModel] | None = None,
        **params,
    ) -> str | BaseModel: ...

    async def complete_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        **params,
    ) -> ToolCallResult:
        """Нативный tool-calling (в отличие от complete(response_format=...),
        который для structured output полагается на ручной JSON-в-тексте
        протокол, см. _extract_json) — провайдер сам решает, вызвать ли один из
        `tools` (JSON Schema тулов в формате OpenAI function-calling) или
        ответить обычным текстом, и в первом случае сразу отдаёт распарсенные
        аргументы, без regex-извлечения JSON из сырого текста ответа.

        Не @abstractmethod: это новая опциональная возможность `LLM`, а не
        обязательный контракт — существующие реализации/тестовые дублёры (см.
        FakeLLM в тестах `agent`/`eval`, другая фаза) переопределяют только
        `complete()` и не обязаны знать о tool-calling, пока сами его не
        используют. Реализация по умолчанию явно сигнализирует «не
        поддерживается» вместо того, чтобы автоматом (не глядя на какой
        LLM-дублёр попал) неправильно себя вести."""
        raise NotImplementedError("complete_with_tools не реализован для этого LLM")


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

    complete_with_tools() — отдельный метод для нативного OpenAI-совместимого
    tool-calling (`tools=`/`tool_choice="auto"`, `message.tool_calls`), а не
    перегрузка complete(): эмпирически подтверждено, что настроенный провайдер
    (glm-5.3-flash через api.tokenator.top) корректно поддерживает этот путь
    (в отличие от предположения, на котором раньше строился ручной JSON-протокол
    выбора тула) — не нуждается в _extract_json/ручной JSON-схеме в промпте.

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
        response: str | BaseModel | ToolCallResult,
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

    async def _create_completion(self, messages: list[dict], **params):
        """Общая часть complete()/complete_with_tools(): rate-limit (E.18) и
        замер латентности — один и тот же инстанс InMemoryRateLimiter и один и
        тот же способ мерить время для обоих путей вызова провайдера, вместо
        дублирования в каждом методе."""
        await self._rate_limit()
        started_at = time.monotonic()
        completion = await self._client.chat.completions.create(
            model=self._settings.llm_model,
            messages=messages,
            **params,
        )
        return completion, time.monotonic() - started_at

    async def complete(
        self,
        messages: list[dict],
        response_format: type[BaseModel] | None = None,
        **params,
    ) -> str | BaseModel:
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
            completion, latency_seconds = await self._create_completion(schema_messages, **params)
            content = completion.choices[0].message.content or ""
            try:
                response: str | BaseModel = response_format.model_validate_json(_extract_json(content))
            except ValidationError as e:
                logger.warning("llm вернул не-JSON при response_format=%s: %r", response_format.__name__, content)
                raise StructuredOutputError(content) from e
        else:
            completion, latency_seconds = await self._create_completion(messages, **params)
            response = completion.choices[0].message.content

        self._log_call(
            messages,
            response,
            latency_seconds=latency_seconds,
            usage=completion.usage,
        )
        return response

    async def complete_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        **params,
    ) -> ToolCallResult:
        # tool_choice="auto" (не "required"): провайдер должен иметь возможность
        # ответить обычным текстом, если ни один тул не нужен (например,
        # финальный ответ пользователю) — эмпирически подтверждено, что
        # настроенный провайдер (glm-5.3-flash через api.tokenator.top) делает
        # это корректно, не вызывая тул вхолостую.
        completion, latency_seconds = await self._create_completion(
            messages, tools=tools, tool_choice="auto", **params
        )
        message = completion.choices[0].message
        tool_calls = message.tool_calls or []

        if tool_calls:
            call = tool_calls[0]
            raw_arguments = call.function.arguments
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as e:
                logger.warning(
                    "llm вызвал тул %s с невалидным JSON в arguments: %r", call.function.name, raw_arguments
                )
                raise ToolCallArgumentsError(call.function.name, raw_arguments) from e
            result = ToolCallResult(tool_call=ToolCall(name=call.function.name, arguments=arguments))
        else:
            result = ToolCallResult(text=message.content or "")

        self._log_call(messages, result, latency_seconds=latency_seconds, usage=completion.usage)
        return result

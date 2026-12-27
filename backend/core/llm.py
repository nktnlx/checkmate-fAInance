import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from core.settings import Settings

logger = logging.getLogger(__name__)


class StructuredOutputError(Exception):
    """response_format failed to parse from the provider's reply; raw_content holds the raw response."""

    def __init__(self, raw_content: str):
        super().__init__(f"LLM не вернул валидный JSON по схеме: {raw_content!r}")
        self.raw_content = raw_content


class ToolCallArgumentsError(Exception):
    """The provider called a tool with invalid JSON in arguments; raw_arguments holds the raw string."""

    def __init__(self, tool_name: str, raw_arguments: str):
        super().__init__(f"LLM вызвал тул {tool_name!r} с невалидным JSON в arguments: {raw_arguments!r}")
        self.tool_name = tool_name
        self.raw_arguments = raw_arguments


@dataclass
class ToolCall:
    """A tool call: name plus already-parsed arguments."""

    name: str
    arguments: dict


@dataclass
class ToolCallResult:
    """Result of complete_with_tools: exactly one of tool_call or text is set."""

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

    @abstractmethod
    async def complete_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        **params,
    ) -> ToolCallResult:
        """Native tool-calling: the provider decides whether to call a tool or answer in text."""


class OpenAiCompatibleLLM(LLM):

    def __init__(self, settings: Settings):
        self._settings = settings
        self._rate_limiter = InMemoryRateLimiter(
            requests_per_second=settings.llm_requests_per_minute / 60,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        )
        self._model = ChatOpenAI(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            rate_limiter=self._rate_limiter,
            max_retries=settings.llm_max_retries,
        )

    def _log_call(
        self,
        messages: list[dict],
        response: str | BaseModel | ToolCallResult,
        *,
        latency_seconds: float,
        usage: dict | None,
    ) -> None:
        logger.info(
            "llm call model=%s latency=%.2fs prompt_tokens=%s completion_tokens=%s",
            self._settings.llm_model,
            latency_seconds,
            (usage or {}).get("input_tokens"),
            (usage or {}).get("output_tokens"),
        )
        logger.debug("llm messages=%s response=%r", messages, response)

    async def complete(
        self,
        messages: list[dict],
        response_format: type[BaseModel] | None = None,
        **params,
    ) -> str | BaseModel:
        started_at = time.monotonic()
        if response_format is not None:
            # include_raw=True — без него при неудачном парсинге долетает только
            # исключение парсера, без доступа к сырому ответу модели, который
            # нужен для StructuredOutputError.raw_content.
            try:
                outcome = await self._model.with_structured_output(response_format, include_raw=True).ainvoke(
                    messages, **params
                )
            except ValidationError as e:
                # Если провайдер игнорирует схему, openai SDK падает на разборе ещё внутри
                # запроса, мимо include_raw. Сырой ответ остаётся только в самой ошибке.
                content = str(e.errors()[0]["input"])
                logger.warning("llm вернул ответ не по схеме %s: %r", response_format.__name__, content)
                raise StructuredOutputError(content) from e
            raw = outcome["raw"]
            latency_seconds = time.monotonic() - started_at
            response: str | BaseModel = outcome["parsed"]
            self._log_call(messages, response, latency_seconds=latency_seconds, usage=raw.usage_metadata)
            if response is None:
                content = raw.content or ""
                logger.warning("llm вернул не-JSON при response_format=%s: %r", response_format.__name__, content)
                raise StructuredOutputError(content)
        else:
            raw = await self._model.ainvoke(messages, **params)
            latency_seconds = time.monotonic() - started_at
            response = raw.content
            self._log_call(messages, response, latency_seconds=latency_seconds, usage=raw.usage_metadata)
        return response

    async def complete_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        **params,
    ) -> ToolCallResult:
        started_at = time.monotonic()
        raw = await self._model.bind_tools(tools, tool_choice="auto").ainvoke(messages, **params)
        latency_seconds = time.monotonic() - started_at

        if raw.invalid_tool_calls:
            # args здесь — сырая (не распарсенная) строка: LangChain сам не
            # смог распарсить arguments как JSON и не роняет весь вызов, а
            # кладёт это сюда вместо tool_calls — то же самое исключение, что
            # раньше бросал ручной json.loads(raw_arguments).
            bad = raw.invalid_tool_calls[0]
            logger.warning(
                "llm вызвал тул %s с невалидным JSON в arguments: %r", bad.get("name"), bad.get("args")
            )
            raise ToolCallArgumentsError(bad.get("name") or "", bad.get("args") or "")

        if raw.tool_calls:
            call = raw.tool_calls[0]
            result = ToolCallResult(tool_call=ToolCall(name=call["name"], arguments=call["args"]))
        else:
            result = ToolCallResult(text=raw.content or "")

        self._log_call(messages, result, latency_seconds=latency_seconds, usage=raw.usage_metadata)
        return result

from abc import ABC, abstractmethod

from core.settings import Settings


class LLM(ABC):
    @abstractmethod
    def complete(self, messages: list[dict]) -> str: ...


class AnthropicLLM(LLM):
    """Rate-limit (E.18) и логирование вызовов (D.14) — детали реализации, спрятаны внутри."""

    def __init__(self, settings: Settings):
        self._settings = settings

    def _rate_limit(self) -> None:
        # TODO: ограничение частоты запросов к LLM-провайдеру
        pass

    def _log_call(self, messages: list[dict], response: str) -> None:
        # TODO: логировать промпт, ответ, токены, латентность
        pass

    def complete(self, messages: list[dict]) -> str:
        self._rate_limit()
        # TODO: вызвать Anthropic API с self._settings.llm_api_key / llm_model
        response = "mock-llm-response"
        self._log_call(messages, response)
        return response

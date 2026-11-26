import os
from abc import ABC, abstractmethod


class Settings(ABC):
    @property
    @abstractmethod
    def llm_api_key(self) -> str: ...

    @property
    @abstractmethod
    def llm_model(self) -> str: ...

    @property
    @abstractmethod
    def max_tool_calls(self) -> int: ...

    @property
    @abstractmethod
    def thread_ttl_seconds(self) -> int: ...

    @property
    @abstractmethod
    def checkpointer_path(self) -> str: ...


class EnvSettings(Settings):
    """Читает настройки из переменных окружения."""

    @property
    def llm_api_key(self) -> str:
        # TODO: читать ANTHROPIC_API_KEY из окружения
        return "mock-api-key"

    @property
    def llm_model(self) -> str:
        # TODO: читать LLM_MODEL из окружения
        return "mock-model"

    @property
    def max_tool_calls(self) -> int:
        # TODO: читать MAX_TOOL_CALLS из окружения
        return 5

    @property
    def thread_ttl_seconds(self) -> int:
        # TODO: читать THREAD_TTL_SECONDS из окружения
        return 300

    @property
    def checkpointer_path(self) -> str:
        # TODO: читать CHECKPOINTER_PATH из окружения
        return os.environ.get("CHECKPOINTER_PATH", "mock-checkpointer.db")

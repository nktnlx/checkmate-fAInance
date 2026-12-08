import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from core.llm import OpenAiCompatibleLLM, ToolCallArgumentsError
from core.settings import Settings


def _settings() -> Settings:
    # llm_requests_per_minute высокий — тесты не должны реально ждать
    # rate-limiter (InMemoryRateLimiter — настоящий, не мокается).
    return Settings(
        llm_base_url="http://example.invalid/v1",
        llm_api_key="test-key",
        llm_model="test-model",
        llm_requests_per_minute=1_000_000,
    )


def _fake_completion(*, content: str | None = None, tool_calls: list | None = None) -> SimpleNamespace:
    """Мок ответа провайдера в форме, которую реально возвращает
    AsyncOpenAI().chat.completions.create(...) — только поля, которые читает
    backend/core/llm.py (choices[0].message.content/tool_calls, usage)."""
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def _fake_tool_call(name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


def _llm_with_mocked_client(completion: SimpleNamespace) -> OpenAiCompatibleLLM:
    llm = OpenAiCompatibleLLM(_settings())
    llm._client.chat.completions.create = AsyncMock(return_value=completion)
    return llm


class _Category(BaseModel):
    category: str


def test_complete_without_tools_returns_plain_text():
    """Путь complete() без response_format и без тулов (например, обычный чат-
    ответ) не должен меняться этой фичей — остаётся строкой из message.content."""
    completion = _fake_completion(content="обычный текстовый ответ")
    llm = _llm_with_mocked_client(completion)

    result = asyncio.run(llm.complete([{"role": "user", "content": "привет"}]))

    assert result == "обычный текстовый ответ"
    llm._client.chat.completions.create.assert_awaited_once()
    _, kwargs = llm._client.chat.completions.create.call_args
    assert "tools" not in kwargs


def test_complete_with_response_format_still_uses_regex_json_extraction():
    """complete(response_format=...) (используется ingestion для категоризации)
    должен продолжать работать ровно как раньше — regex-извлечение JSON из
    текста, не нативный tool-calling путь."""
    completion = _fake_completion(content="вот твой ответ:\n```json\n{\"category\": \"еда\"}\n```")
    llm = _llm_with_mocked_client(completion)

    result = asyncio.run(llm.complete([{"role": "user", "content": "категоризируй"}], response_format=_Category))

    assert isinstance(result, _Category)
    assert result.category == "еда"


def test_complete_with_tools_returns_structured_tool_call():
    """Провайдер решил вызвать тул — ожидаем ToolCallResult.tool_call с именем и
    уже распарсенными (не сырой JSON-строкой) аргументами, без text."""
    tool_call = _fake_tool_call("get_summary", '{"filter": {}, "query": {"group_by": "category"}}')
    completion = _fake_completion(tool_calls=[tool_call])
    llm = _llm_with_mocked_client(completion)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_summary",
                "description": "Сводка по операциям",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    result = asyncio.run(llm.complete_with_tools([{"role": "user", "content": "сколько я потратил?"}], tools=tools))

    assert result.text is None
    assert result.tool_call is not None
    assert result.tool_call.name == "get_summary"
    assert result.tool_call.arguments == {"filter": {}, "query": {"group_by": "category"}}

    _, kwargs = llm._client.chat.completions.create.call_args
    assert kwargs["tools"] == tools
    assert kwargs["tool_choice"] == "auto"


def test_complete_with_tools_returns_plain_text_when_tool_not_needed():
    """Провайдер решил, что тул не нужен (эмпирически подтверждённое поведение
    настоящего провайдера) — ожидаем ToolCallResult.text, без tool_call."""
    completion = _fake_completion(content="Здравствуйте! Чем могу помочь?")
    llm = _llm_with_mocked_client(completion)

    result = asyncio.run(llm.complete_with_tools([{"role": "user", "content": "привет"}], tools=[]))

    assert result.tool_call is None
    assert result.text == "Здравствуйте! Чем могу помочь?"


def test_complete_with_tools_raises_on_malformed_arguments():
    """Невалидный JSON в arguments не должен ронять вызов необработанным
    json.JSONDecodeError — вместо этого понятное, catchable исключение."""
    tool_call = _fake_tool_call("get_summary", "{не валидный json")
    completion = _fake_completion(tool_calls=[tool_call])
    llm = _llm_with_mocked_client(completion)

    with pytest.raises(ToolCallArgumentsError) as exc_info:
        asyncio.run(llm.complete_with_tools([{"role": "user", "content": "вопрос"}], tools=[]))

    assert exc_info.value.tool_name == "get_summary"
    assert exc_info.value.raw_arguments == "{не валидный json"

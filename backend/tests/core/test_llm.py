import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage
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


_USAGE = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}


class _Category(BaseModel):
    category: str


class _StructuredRunnable:
    def __init__(self, ainvoke_mock: AsyncMock):
        self.ainvoke = ainvoke_mock


class _FakeChatModel:
    """A lightweight stand-in for ChatOpenAI, since its pydantic model won't let us patch attributes directly."""

    def __init__(self, *, ainvoke=None, bind_tools=None, with_structured_output=None):
        self.ainvoke = ainvoke
        self.bind_tools = bind_tools
        self.with_structured_output = with_structured_output


def _llm_with_mocked_ainvoke(ai_message: AIMessage) -> OpenAiCompatibleLLM:
    """Mock at ChatOpenAI.ainvoke, the public boundary our code uses; ChatOpenAI's own HTTP internals aren't our concern."""
    llm = OpenAiCompatibleLLM(_settings())
    llm._model = _FakeChatModel(ainvoke=AsyncMock(return_value=ai_message))
    return llm


def _llm_with_mocked_structured_output(outcome: dict) -> tuple[OpenAiCompatibleLLM, AsyncMock]:
    """Mock the with_structured_output factory itself, since it returns a fresh runnable on every call."""
    llm = OpenAiCompatibleLLM(_settings())
    structured_ainvoke = AsyncMock(return_value=outcome)
    # with_structured_output сам по себе синхронный (возвращает runnable, не
    # корутину) — MagicMock, не AsyncMock, иначе вызов вернёт корутину вместо
    # объекта с .ainvoke.
    factory = MagicMock(side_effect=lambda *a, **k: _StructuredRunnable(structured_ainvoke))
    llm._model = _FakeChatModel(with_structured_output=factory)
    return llm, factory


def _llm_with_mocked_bind_tools(ai_message: AIMessage) -> tuple[OpenAiCompatibleLLM, AsyncMock]:
    """Mock the bind_tools factory the same way as with_structured_output, and capture its tools/tool_choice args."""
    bound_ainvoke = AsyncMock(return_value=ai_message)
    # bind_tools тоже синхронный, не корутина — та же причина, что и выше.
    bind_tools_mock = MagicMock(side_effect=lambda *a, **k: _StructuredRunnable(bound_ainvoke))
    llm = OpenAiCompatibleLLM(_settings())
    llm._model = _FakeChatModel(bind_tools=bind_tools_mock)
    return llm, bind_tools_mock, bound_ainvoke


def test_complete_without_tools_returns_plain_text():
    """complete() without response_format is unaffected by structured output; it still returns content as a string."""
    llm = _llm_with_mocked_ainvoke(AIMessage(content="обычный текстовый ответ", usage_metadata=_USAGE))

    result = asyncio.run(llm.complete([{"role": "user", "content": "привет"}]))

    assert result == "обычный текстовый ответ"
    llm._model.ainvoke.assert_awaited_once()


def test_complete_with_response_format_uses_native_structured_output():
    """complete(response_format=...) goes through with_structured_output(..., include_raw=True), not manual JSON parsing."""
    parsed = _Category(category="еда")
    raw = AIMessage(content='{"category": "еда"}', usage_metadata=_USAGE)
    llm, factory = _llm_with_mocked_structured_output({"raw": raw, "parsed": parsed, "parsing_error": None})

    result = asyncio.run(llm.complete([{"role": "user", "content": "категоризируй"}], response_format=_Category))

    assert result is parsed
    factory.assert_called_once()
    args, kwargs = factory.call_args
    assert args[0] is _Category
    assert kwargs.get("include_raw") is True


def test_complete_with_response_format_raises_when_parsing_fails():
    """When parsed=None, StructuredOutputError.raw_content comes from the raw AIMessage.content include_raw=True kept."""
    raw = AIMessage(content="не могу ответить JSON-ом, уточните вопрос", usage_metadata=_USAGE)
    llm, _ = _llm_with_mocked_structured_output({"raw": raw, "parsed": None, "parsing_error": ValueError("x")})

    from core.llm import StructuredOutputError

    with pytest.raises(StructuredOutputError) as exc_info:
        asyncio.run(llm.complete([{"role": "user", "content": "категоризируй"}], response_format=_Category))

    assert exc_info.value.raw_content == "не могу ответить JSON-ом, уточните вопрос"


def test_complete_with_tools_returns_structured_tool_call():
    """When the provider calls a tool, ToolCallResult.tool_call has the name and already-parsed arguments, no text."""
    ai_message = AIMessage(
        content="",
        tool_calls=[{"name": "get_summary", "args": {"filter": {}, "query": {"group_by": "category"}}, "id": "call_1", "type": "tool_call"}],
        usage_metadata=_USAGE,
    )
    llm, bind_tools_mock, _ = _llm_with_mocked_bind_tools(ai_message)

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

    args, kwargs = bind_tools_mock.call_args
    assert args[0] == tools
    assert kwargs.get("tool_choice") == "auto"


def test_complete_with_tools_returns_plain_text_when_tool_not_needed():
    """When the provider decides no tool is needed, ToolCallResult.text is set and tool_call is None."""
    ai_message = AIMessage(content="Здравствуйте! Чем могу помочь?", tool_calls=[], usage_metadata=_USAGE)
    llm, _, _ = _llm_with_mocked_bind_tools(ai_message)

    result = asyncio.run(llm.complete_with_tools([{"role": "user", "content": "привет"}], tools=[]))

    assert result.tool_call is None
    assert result.text == "Здравствуйте! Чем могу помочь?"


def test_complete_with_tools_raises_on_malformed_arguments():
    """Invalid JSON in arguments lands in invalid_tool_calls; our code must turn that into a catchable ToolCallArgumentsError."""
    ai_message = AIMessage(
        content="",
        invalid_tool_calls=[
            {"name": "get_summary", "args": "{не валидный json", "id": "call_1", "error": "bad json", "type": "invalid_tool_call"}
        ],
        usage_metadata=_USAGE,
    )
    llm, _, _ = _llm_with_mocked_bind_tools(ai_message)

    with pytest.raises(ToolCallArgumentsError) as exc_info:
        asyncio.run(llm.complete_with_tools([{"role": "user", "content": "вопрос"}], tools=[]))

    assert exc_info.value.tool_name == "get_summary"
    assert exc_info.value.raw_arguments == "{не валидный json"


# --- Ретраи (llm_max_retries) --------------------------------------------------


class _FlakyProvider:
    """A local OpenAI-compatible server returning 500 for the first `failures` requests, then a normal response."""

    def __init__(self, failures: int, content: str = "ok"):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        self.requests = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.requests += 1
                if outer.requests <= failures:
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = json.dumps(
                    {
                        "id": "x",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "m",
                        "choices": [
                            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()


def _settings_for(url: str, retries: int) -> Settings:
    return Settings(
        llm_base_url=url,
        llm_api_key="test-key",
        llm_model="test-model",
        llm_requests_per_minute=1_000_000,
        llm_max_retries=retries,
    )


def test_llm_retries_transient_provider_errors():
    provider = _FlakyProvider(failures=2)
    try:
        llm = OpenAiCompatibleLLM(_settings_for(provider.url, retries=5))
        answer = asyncio.run(llm.complete([{"role": "user", "content": "hi"}]))
    finally:
        provider.close()

    assert answer == "ok"
    assert provider.requests == 3  # две неудачи + успешная попытка


def test_llm_gives_up_after_max_retries():
    import openai

    provider = _FlakyProvider(failures=100)
    try:
        llm = OpenAiCompatibleLLM(_settings_for(provider.url, retries=1))
        with pytest.raises(openai.InternalServerError):
            asyncio.run(llm.complete([{"role": "user", "content": "hi"}]))
    finally:
        provider.close()

    assert provider.requests == 2  # первая попытка + один повтор


def test_off_schema_reply_from_provider_raises_structured_output_error():
    """Regression: with a real ChatOpenAI, fenced JSON fails inside ainvoke itself, before parsed=None is ever returned."""
    from core.llm import StructuredOutputError

    reply = '```json\n{"category": "еда"}\n```'
    provider = _FlakyProvider(failures=0, content=reply)
    try:
        llm = OpenAiCompatibleLLM(_settings_for(provider.url, retries=0))
        with pytest.raises(StructuredOutputError) as exc_info:
            asyncio.run(llm.complete([{"role": "user", "content": "hi"}], response_format=_Category))
    finally:
        provider.close()

    assert exc_info.value.raw_content == reply


def test_llm_max_retries_defaults_to_five():
    assert _settings().llm_max_retries == 5

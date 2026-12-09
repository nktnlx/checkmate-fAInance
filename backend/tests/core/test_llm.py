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
    """ChatOpenAI — pydantic-модель с validate_assignment-подобным поведением
    (`extra` не allow), поэтому произвольные атрибуты (ainvoke/bind_tools/
    with_structured_output) на реальном инстансе не подменить обычным
    присваиванием — подменяем сам `OpenAiCompatibleLLM._model` целиком на
    лёгкий тестовый дублёр с теми же тремя методами, которыми пользуется наш
    код, а не настоящий ChatOpenAI."""

    def __init__(self, *, ainvoke=None, bind_tools=None, with_structured_output=None):
        self.ainvoke = ainvoke
        self.bind_tools = bind_tools
        self.with_structured_output = with_structured_output


def _llm_with_mocked_ainvoke(ai_message: AIMessage) -> OpenAiCompatibleLLM:
    """Мокаем на уровне ChatOpenAI.ainvoke (возвращает AIMessage) — это
    публичная граница langchain_openai, которой пользуется наш код; внутренняя
    механика HTTP-парсинга самого ChatOpenAI — забота его собственных тестов,
    не наших."""
    llm = OpenAiCompatibleLLM(_settings())
    llm._model = _FakeChatModel(ainvoke=AsyncMock(return_value=ai_message))
    return llm


def _llm_with_mocked_structured_output(outcome: dict) -> tuple[OpenAiCompatibleLLM, AsyncMock]:
    """with_structured_output(...) возвращает новый runnable при каждом
    вызове — мокаем саму фабрику, чтобы она отдавала объект с управляемым
    ainvoke, и ловим параметры вызова (схема/include_raw) через AsyncMock на
    самой фабрике."""
    llm = OpenAiCompatibleLLM(_settings())
    structured_ainvoke = AsyncMock(return_value=outcome)
    # with_structured_output сам по себе синхронный (возвращает runnable, не
    # корутину) — MagicMock, не AsyncMock, иначе вызов вернёт корутину вместо
    # объекта с .ainvoke.
    factory = MagicMock(side_effect=lambda *a, **k: _StructuredRunnable(structured_ainvoke))
    llm._model = _FakeChatModel(with_structured_output=factory)
    return llm, factory


def _llm_with_mocked_bind_tools(ai_message: AIMessage) -> tuple[OpenAiCompatibleLLM, AsyncMock]:
    """bind_tools(...) тоже возвращает новый runnable при каждом вызове —
    мокаем фабрику так же, как with_structured_output, и ловим tools/tool_choice,
    с которыми её вызвали."""
    bound_ainvoke = AsyncMock(return_value=ai_message)
    # bind_tools тоже синхронный, не корутина — та же причина, что и выше.
    bind_tools_mock = MagicMock(side_effect=lambda *a, **k: _StructuredRunnable(bound_ainvoke))
    llm = OpenAiCompatibleLLM(_settings())
    llm._model = _FakeChatModel(bind_tools=bind_tools_mock)
    return llm, bind_tools_mock, bound_ainvoke


def test_complete_without_tools_returns_plain_text():
    """Путь complete() без response_format (например, обычный чат-ответ) не
    должен меняться этой фичей — остаётся строкой из content."""
    llm = _llm_with_mocked_ainvoke(AIMessage(content="обычный текстовый ответ", usage_metadata=_USAGE))

    result = asyncio.run(llm.complete([{"role": "user", "content": "привет"}]))

    assert result == "обычный текстовый ответ"
    llm._model.ainvoke.assert_awaited_once()


def test_complete_with_response_format_uses_native_structured_output():
    """complete(response_format=...) (используется ingestion для категоризации)
    идёт через with_structured_output(..., include_raw=True) вместо ручного
    regex-извлечения JSON — outcome в форме, которую реально отдаёт LangChain
    при include_raw=True: {"raw", "parsed", "parsing_error"}."""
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
    """Провайдер не смог вернуть валидный JSON по схеме (parsed=None) —
    StructuredOutputError.raw_content берётся из AIMessage.content сырого
    ответа, который include_raw=True специально сохраняет для этого случая."""
    raw = AIMessage(content="не могу ответить JSON-ом, уточните вопрос", usage_metadata=_USAGE)
    llm, _ = _llm_with_mocked_structured_output({"raw": raw, "parsed": None, "parsing_error": ValueError("x")})

    from core.llm import StructuredOutputError

    with pytest.raises(StructuredOutputError) as exc_info:
        asyncio.run(llm.complete([{"role": "user", "content": "категоризируй"}], response_format=_Category))

    assert exc_info.value.raw_content == "не могу ответить JSON-ом, уточните вопрос"


def test_complete_with_tools_returns_structured_tool_call():
    """Провайдер решил вызвать тул — ожидаем ToolCallResult.tool_call с именем и
    уже распарсенными (не сырой JSON-строкой) аргументами, без text."""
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
    """Провайдер решил, что тул не нужен (эмпирически подтверждённое поведение
    настоящего провайдера) — ожидаем ToolCallResult.text, без tool_call."""
    ai_message = AIMessage(content="Здравствуйте! Чем могу помочь?", tool_calls=[], usage_metadata=_USAGE)
    llm, _, _ = _llm_with_mocked_bind_tools(ai_message)

    result = asyncio.run(llm.complete_with_tools([{"role": "user", "content": "привет"}], tools=[]))

    assert result.tool_call is None
    assert result.text == "Здравствуйте! Чем могу помочь?"


def test_complete_with_tools_raises_on_malformed_arguments():
    """Невалидный JSON в arguments: LangChain сам не смог распарсить и кладёт
    вызов в invalid_tool_calls (а не roняет исключением парсера) — наш код
    должен превратить это в понятное, catchable ToolCallArgumentsError."""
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
    """Локальный OpenAI-совместимый сервер: первые `failures` запросов отвечает 500,
    дальше — нормальным ответом. Проверяет настоящий ChatOpenAI без моков."""

    def __init__(self, failures: int):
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
                            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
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


def test_llm_max_retries_defaults_to_five():
    assert _settings().llm_max_retries == 5

import asyncio

from app.routes import chat as chat_routes
from app.routes.chat import ContinueRequest, MessageRequest, StopRequest, continue_chat, send_message, stop_chat
from orchestrator.interfaces import ChatResult


class _HangingOrchestrator:
    """ask_chat зависает, пока его не отменят — имитирует долгий вызов LLM."""

    def __init__(self):
        self.started = asyncio.Event()

    async def ask_chat(self, question, thread_id=None, tool_result=None):
        self.started.set()
        await asyncio.Event().wait()


class _ImmediateOrchestrator:
    def __init__(self, result: ChatResult):
        self._result = result

    async def ask_chat(self, question, thread_id=None, tool_result=None):
        return self._result


def test_stop_cancels_in_flight_request_for_known_thread():
    async def run():
        chat_routes._running_tasks.clear()
        orchestrator = _HangingOrchestrator()
        body = MessageRequest(question="q", thread_id="t1")

        task = asyncio.ensure_future(send_message(body, orchestrator=orchestrator))
        await orchestrator.started.wait()
        assert "t1" in chat_routes._running_tasks

        stop_result = await stop_chat(StopRequest(thread_id="t1"))
        response = await task

        assert stop_result == {}
        assert response == ChatResult(status="done", thread_id="t1", answer="")
        assert "t1" not in chat_routes._running_tasks

    asyncio.run(run())


def test_stop_unknown_thread_is_noop():
    async def run():
        chat_routes._running_tasks.clear()
        result = await stop_chat(StopRequest(thread_id="unknown"))
        assert result == {}

    asyncio.run(run())


def test_new_thread_is_not_registered_and_not_cancellable():
    # thread_id=None (первый вопрос нового треда) — клиент не может прислать
    # /chat/stop на id, которого у него ещё нет, поэтому нечего регистрировать.
    async def run():
        chat_routes._running_tasks.clear()
        expected = ChatResult(status="done", thread_id="new-id", answer="ok")
        body = MessageRequest(question="q", thread_id=None)

        response = await send_message(body, orchestrator=_ImmediateOrchestrator(expected))

        assert response == expected
        assert chat_routes._running_tasks == {}

    asyncio.run(run())


def test_continue_chat_registers_and_completes_normally():
    async def run():
        chat_routes._running_tasks.clear()
        expected = ChatResult(status="done", thread_id="t2", answer="ok")
        body = ContinueRequest(thread_id="t2", result={})

        response = await continue_chat(body, orchestrator=_ImmediateOrchestrator(expected))

        assert response == expected
        assert chat_routes._running_tasks == {}

    asyncio.run(run())

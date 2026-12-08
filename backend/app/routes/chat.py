import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.dependencies import get_orchestrator
from orchestrator.interfaces import ChatResult
from orchestrator.orchestrator import Orchestrator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

# thread_id -> ещё не завершённая задача агента по этому треду — поддерживает
# /chat/stop (клиент загрузил новую выписку, пока обрабатывался старый вопрос,
# и ответ на него больше никому не нужен). Простой dict процесса, не Redis:
# процесс один (без мультивокера), переживать рестарт ему не нужно.
_running_tasks: dict[str, asyncio.Task] = {}


class MessageRequest(BaseModel):
    question: str
    thread_id: str | None = None


class ContinueRequest(BaseModel):
    thread_id: str
    result: dict


class StopRequest(BaseModel):
    thread_id: str


async def _run_cancellable(thread_id: str | None, coro: Coroutine[Any, Any, ChatResult]) -> ChatResult:
    """Для нового треда (thread_id=None, клиент ещё не видел его) просто ждёт
    coro — отменять нечего, клиент не может прислать /chat/stop на id, которого
    у него ещё нет. Для продолжения уже известного треда регистрирует задачу в
    _running_tasks, чтобы /chat/stop мог её отменить."""
    if thread_id is None:
        return await coro
    task = asyncio.ensure_future(coro)
    _running_tasks[thread_id] = task
    try:
        return await task
    except asyncio.CancelledError:
        logger.info("chat thread %s: запрос отменён клиентом (/chat/stop)", thread_id)
        return ChatResult(status="done", thread_id=thread_id, answer="")
    finally:
        if _running_tasks.get(thread_id) is task:
            _running_tasks.pop(thread_id, None)


@router.post("/message", response_model=ChatResult)
async def send_message(
    body: MessageRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> ChatResult:
    return await _run_cancellable(body.thread_id, orchestrator.ask_chat(body.question, thread_id=body.thread_id))


@router.post("/continue", response_model=ChatResult)
async def continue_chat(
    body: ContinueRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> ChatResult:
    return await _run_cancellable(
        body.thread_id,
        orchestrator.ask_chat("", thread_id=body.thread_id, tool_result=body.result),
    )


@router.post("/stop")
async def stop_chat(body: StopRequest) -> dict:
    task = _running_tasks.get(body.thread_id)
    if task and not task.done():
        task.cancel()
    return {}

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.dependencies import get_orchestrator
from orchestrator.interfaces import ChatResult
from orchestrator.orchestrator import Orchestrator

router = APIRouter(prefix="/chat", tags=["chat"])


class MessageRequest(BaseModel):
    question: str


class ContinueRequest(BaseModel):
    thread_id: str
    result: dict


@router.post("/message", response_model=ChatResult)
async def send_message(
    body: MessageRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> ChatResult:
    return await orchestrator.ask_chat(body.question)


@router.post("/continue", response_model=ChatResult)
async def continue_chat(
    body: ContinueRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> ChatResult:
    return await orchestrator.ask_chat("", thread_id=body.thread_id, tool_result=body.result)

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.dependencies import get_orchestrator
from core.schemas import Label, Transaction
from orchestrator.interfaces import SummaryResult
from orchestrator.orchestrator import Orchestrator

router = APIRouter(prefix="/analytics", tags=["analytics"])


class SummaryRequest(BaseModel):
    transactions: list[Transaction]


class LabeledRequest(BaseModel):
    transactions: list[Transaction]
    label: Label


@router.post("/summary", response_model=SummaryResult)
async def get_summary(
    body: SummaryRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> SummaryResult:
    return orchestrator.get_summary(body.transactions)


@router.post("/labeled", response_model=list[Transaction])
async def get_labeled(
    body: LabeledRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> list[Transaction]:
    return orchestrator.get_labeled(body.transactions, body.label)

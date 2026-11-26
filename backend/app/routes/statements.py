from fastapi import APIRouter, Depends, UploadFile

from app.dependencies import get_orchestrator
from core.schemas import Transaction
from orchestrator.orchestrator import Orchestrator

router = APIRouter(prefix="/statements", tags=["statements"])


@router.post("/import", response_model=list[Transaction])
async def import_statement(
    file: UploadFile,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> list[Transaction]:
    file_bytes = await file.read()
    return await orchestrator.import_statement(file_bytes, file.filename or "")

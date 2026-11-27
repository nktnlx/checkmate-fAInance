from pathlib import Path

from core.llm import LLM
from core.prompts import PromptReader
from core.schemas import Category, Status, Transaction
from core.settings import Settings
from orchestrator.interfaces import Ingestion

SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "system_prompt.md"


class WorkflowIngestion(Ingestion):
    """Разбор CSV/PDF → нормализованные операции с категорией и метками."""

    def __init__(self, llm: LLM, prompt_reader: PromptReader, settings: Settings):
        self._llm = llm
        self._settings = settings
        self._system_prompt = prompt_reader.read(SYSTEM_PROMPT_PATH)

    async def parse(self, file_bytes: bytes, filename: str) -> list[Transaction]:
        # TODO: определить формат (CSV/PDF) по filename/содержимому
        # TODO: распарсить файл в сырые строки операций
        # TODO: дедуплицировать и сверить итоги
        # TODO: категоризировать — правила или await self._llm.complete(
        #           [{"role": "system", "content": self._system_prompt}, {"role": "user", "content": ...}],
        #           response_format=CategoryGuess,
        #       )
        # TODO: проставить метки (подписки/регулярные/дубли/аномалии)
        return [
            Transaction(
                id="mock-1",
                date="2026-01-01",
                description="mock transaction",
                merchant="mock merchant",
                amount=-100.0,
                currency="RUB",
                mcc="5411",
                category=Category.GROCERIES,
                status=Status.COMPLETED,
                labels=[],
            )
        ]

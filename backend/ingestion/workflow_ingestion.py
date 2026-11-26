from core.schemas import Category, Status, Transaction
from orchestrator.interfaces import Ingestion


class WorkflowIngestion(Ingestion):
    """Разбор CSV/PDF → нормализованные операции с категорией и метками."""

    def parse(self, file_bytes: bytes, filename: str) -> list[Transaction]:
        # TODO: определить формат (CSV/PDF) по filename/содержимому
        # TODO: распарсить файл в сырые строки операций
        # TODO: дедуплицировать и сверить итоги
        # TODO: категоризировать (mcc.category_for_mcc + правила/LLM для операций без MCC)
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

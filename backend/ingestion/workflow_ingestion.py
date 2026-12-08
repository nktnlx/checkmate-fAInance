from pathlib import Path

from core.llm import LLM
from core.prompts import PromptReader
from core.schemas import Category, Label, Status, Transaction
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
        #
        # Мок: на любой файл отдаём один и тот же небольшой набор разнообразных
        # операций (категории/статусы/метки/направления), чтобы было на чём
        # проверять дашборд и агента до того, как здесь появится реальный парсинг.
        return [
            Transaction(
                id="mock-1",
                date="2026-01-05",
                description="Заработная плата",
                merchant="ООО «Северный ветер»",
                amount=72000.0,
                currency="RUB",
                mcc=None,
                category=Category.SALARY,
                status=Status.COMPLETED,
                labels=[],
            ),
            Transaction(
                id="mock-2",
                date="2026-01-06",
                description="Покупка продуктов",
                merchant="ВкусВилл",
                amount=-3340.07,
                currency="RUB",
                mcc="5411",
                category=Category.GROCERIES,
                status=Status.COMPLETED,
                labels=[],
            ),
            Transaction(
                id="mock-3",
                date="2026-01-07",
                description="Поездка на такси",
                merchant="Яндекс Такси",
                amount=-850.0,
                currency="RUB",
                mcc="4121",
                category=Category.TRANSPORT,
                status=Status.COMPLETED,
                labels=[Label.RECURRING],
            ),
            Transaction(
                id="mock-4",
                date="2026-01-08",
                description="Подписка на стриминг",
                merchant="Netflix",
                amount=-599.0,
                currency="RUB",
                mcc="5815",
                category=Category.ENTERTAINMENT,
                status=Status.COMPLETED,
                labels=[Label.SUBSCRIPTION, Label.RECURRING],
            ),
            Transaction(
                id="mock-5",
                date="2026-02-08",
                description="Подписка на стриминг",
                merchant="Netflix",
                amount=-599.0,
                currency="RUB",
                mcc="5815",
                category=Category.ENTERTAINMENT,
                status=Status.COMPLETED,
                labels=[Label.SUBSCRIPTION, Label.RECURRING],
            ),
            Transaction(
                id="mock-6",
                date="2026-01-10",
                description="Оплата электричества",
                merchant="Мосэнергосбыт",
                amount=-2450.0,
                currency="RUB",
                mcc="4900",
                category=Category.UTILITIES,
                status=Status.COMPLETED,
                labels=[Label.RECURRING],
            ),
            Transaction(
                id="mock-7",
                date="2026-01-12",
                description="Покупка лекарств",
                merchant="Аптека Ригла",
                amount=-860.5,
                currency="RUB",
                mcc="8011",
                category=Category.HEALTH,
                status=Status.COMPLETED,
                labels=[],
            ),
            Transaction(
                id="mock-8",
                date="2026-01-15",
                description="Покупка продуктов",
                merchant="Пятёрочка",
                amount=-1200.0,
                currency="RUB",
                mcc="5411",
                category=Category.GROCERIES,
                status=Status.COMPLETED,
                labels=[],
            ),
            Transaction(
                id="mock-9",
                date="2026-01-15",
                description="Покупка продуктов",
                merchant="Пятёрочка",
                amount=-1200.0,
                currency="RUB",
                mcc="5411",
                category=Category.GROCERIES,
                status=Status.COMPLETED,
                labels=[Label.DUPLICATE],
            ),
            Transaction(
                id="mock-10",
                date="2026-01-18",
                description="Ужин в ресторане",
                merchant="Кафе Пушкинъ",
                amount=-1850.0,
                currency="RUB",
                mcc="5812",
                category=Category.DINING,
                status=Status.COMPLETED,
                labels=[],
            ),
            Transaction(
                id="mock-11",
                date="2026-01-20",
                description="Покупка техники",
                merchant="Электроника Плюс",
                amount=-45000.0,
                currency="RUB",
                mcc="5732",
                category=Category.ELECTRONICS,
                status=Status.COMPLETED,
                labels=[Label.ANOMALY],
            ),
            Transaction(
                id="mock-12",
                date="2026-01-22",
                description="Оплата проезда",
                merchant=None,
                amount=-46.0,
                currency="RUB",
                mcc="4111",
                category=Category.TRANSPORT,
                status=Status.COMPLETED,
                labels=[],
            ),
            Transaction(
                id="mock-13",
                date="2026-01-24",
                description="Оплата заказа",
                merchant="OZON",
                amount=-2390.0,
                currency="RUB",
                mcc="5399",
                category=Category.MARKETPLACES,
                status=Status.FAILED,
                labels=[],
            ),
            Transaction(
                id="mock-14",
                date="2026-02-02",
                description="Покупка продуктов",
                merchant="Магнит",
                amount=-530.0,
                currency="RUB",
                mcc="5411",
                category=Category.GROCERIES,
                status=Status.PENDING,
                labels=[],
            ),
            Transaction(
                id="mock-15",
                date="2026-02-05",
                description="Абонемент в зал",
                merchant="Фитнес-клуб Энергия",
                amount=-2990.0,
                currency="RUB",
                mcc="7997",
                category=Category.HEALTH,
                status=Status.COMPLETED,
                labels=[Label.SUBSCRIPTION, Label.RECURRING],
            ),
        ]

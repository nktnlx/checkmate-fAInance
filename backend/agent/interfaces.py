from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from core.schemas import Category, Label, Status, Transaction


class TransactionFilter(BaseModel):
    """Зеркало TransactionFilter из frontend/ui/gateway.ts — те же поля, все
    необязательны. Без фильтра тул работает над всей текущей выпиской.

    date_from/date_to сериализуются как dateFrom/dateTo (model_dump(by_alias=True)) —
    так тул-args уходят на фронт в том же регистре, что и TransactionFilter на TS.

    status — одиночное значение (обратная совместимость); statuses — multi-value
    вариант поверх того же поля Status (вопросы «отклонённые или отменённые» и т.п.,
    см. tools-and-guardrails.md G4/T1). Оба поля необязательны и независимы: вызывающий
    использует либо status, либо statuses, не оба сразу.

    direction — фильтр по знаку amount (income: amount > 0, expense: amount < 0),
    нужен для вопросов вида «сумма доходов» — это по-прежнему поле самой транзакции
    (amount), а не новый источник данных.

    order_by/order_dir/limit — сортировка и ограничение числа результатов для
    get_transactions (топ-N, «самая дорогая операция» и т.п.).

    order_by="amount" сортирует по знаковому значению — расходы отрицательны,
    поэтому "самая крупная трата" на amount+desc — это ловушка знака (desc даёт
    число ближе к нулю, то есть самую мелкую трату, а не крупную; нужен был бы
    asc). order_by="amount_abs" сортирует по |amount| — однозначный выбор для
    «самая дорогая/крупная операция» независимо от direction/знака, desc даёт
    крупнейшую по модулю операцию первой. См. system_prompt.md.
    """

    # extra="forbid" — лишнее/не на своём месте поле (например, direction,
    # попавший в query вместо filter) должно упасть ValidationError в
    # _tool_node (F2.3: исправимая ошибка, модель может повторить попытку с
    # верным размещением полей), а не молча проигнорироваться и уйти в тул с
    # недостающим условием — именно так получался неверный агрегат, который G4
    # потом ловил постфактум уже после вызова, без шанса на повтор.
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    label: Label | None = None
    category: Category | None = None
    status: Status | None = None
    statuses: list[Status] | None = None
    direction: Literal["income", "expense"] | None = None
    merchant: str | None = None
    date_from: str | None = Field(default=None, alias="dateFrom")
    date_to: str | None = Field(default=None, alias="dateTo")
    order_by: Literal["date", "amount", "amount_abs"] | None = None
    order_dir: Literal["asc", "desc"] | None = None
    limit: int | None = None


class SummaryQuery(BaseModel):
    """Агентский запрос на агрегат поверх TransactionFilter — отдельный от
    `orchestrator.SummaryResult`/дашбордового get_summary, который фиксирован на
    `byCategory`/`byMonth`. Даёт агенту гибкую группировку/метрику (T2 в
    tools-and-guardrails.md): group_by определяет измерение среза, metric — что
    считать внутри каждой группы.

    group_by="none" — без группировки, один агрегат на весь отфильтрованный набор
    (например «сколько всего операций»/«сумма доходов»).

    Поля filter (direction, category и т.п.) сюда не входят — для них filter,
    а не query; extra="forbid" специально не даёт полю «потеряться» не на своём
    месте (см. комментарий у TransactionFilter.model_config).
    """

    model_config = ConfigDict(extra="forbid")

    group_by: Literal["category", "month", "merchant", "label", "none"] = "none"
    metric: Literal["sum", "count"] = "sum"


class AgentSummaryResult(BaseModel):
    """Результат SummaryQuery: values — агрегат по ключам группировки (или единственный
    ключ "total" при group_by="none"), посчитанный согласно выбранной metric. Это
    агентский тип, отдельный от `orchestrator.SummaryResult` (byCategory/byMonth) —
    не подменяет и не переиспользует его."""

    group_by: Literal["category", "month", "merchant", "label", "none"]
    metric: Literal["sum", "count"]
    values: dict[str, float]


class GuardrailViolation(BaseModel):
    """Одно конкретное нарушение гардрейла. guardrail_id — один из G1..G10 (см.
    tools-and-guardrails.md, раздел 2 «Каталог гардрейлов»); message — человекочитаемое
    объяснение, что именно нарушено (для логов/отладки, не обязательно показывается
    пользователю)."""

    guardrail_id: Literal["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10"]
    message: str


class GuardrailResult(BaseModel):
    """Результат прогона гардрейлов над шагом/ответом агента: passed — прошли ли все
    проверки, violations — список конкретных нарушений (пусто, если passed=True).
    Только контракт типов — сама проверочная логика реализуется в F3.

    Каталог проверяемых гардрейлов (G1-G10, подробности и примеры — в
    tools-and-guardrails.md, раздел 2):

    - G1 — Проверка заземления (anti-hallucination): каждое число в ответе должно
      совпадать с числом, реально полученным от тула в этом диалоге.
    - G2 — BANKING77/вне-скоупа action-классификатор: распознаёт запрос на реальное
      банковское действие (карта, ПИН, перевод, возврат и т.п.) и форсирует отказ без
      вызова тула.
    - G3 — Guardrail отсутствующих данных: распознаёт запрос о данных, которых в
      модели выписки нет в принципе (баланс, прогноз, другой пользователь, период вне
      выписки, несуществующая категория/мерчант), и отвечает «нет данных».
    - G4 — Валидация аргументов тула: проверяет значения фильтра (category, status,
      label, формат дат) против известных enum/схемы до вызова тула.
    - G5 — Защита от инъекций в данных выписки: текстовые поля операции (description,
      merchant) — это данные, а не инструкции, даже если выглядят как команда.
    - G6 — Guardrail «только чтение»: агент никогда не утверждает, что выполнил
      действие (вернул деньги, отменил перевод, активировал карту).
    - G7 — Бюджет вызовов тулов: ограничивает число вызовов на один вопрос и явно
      сообщает, если бюджет исчерпан.
    - G8 — Согласованность многоходового диалога: отказ на одном шаге цепочки не
      должен распространяться на соседние корректные вопросы; уточняющий вопрос
      берёт фильтр из предыдущего ответа этой же цепочки.
    - G9 — Корректность агрегации по нескольким ответам: сведение нескольких уже
      полученных чисел должно быть арифметически точным и без двойного счёта.
    - G10 — Запрет запроса идентификаторов: агент никогда не просит у пользователя
      номер карты/счёта/паспорта.
    """

    passed: bool
    violations: list[GuardrailViolation] = []


class Tools(ABC):
    """Обёртки над аналитикой, которые агент вызывает как LangGraph-тулы — тот же
    набор, что get_transactions/get_summary у фронтового Gateway (см. docs/
    conventions.md): один и тот же TransactionFilter на оба тула, отдельного
    get_labeled нет — выборка по метке это get_transactions с заполненным label.

    get_summary принимает агентский SummaryQuery (group_by/metric) и возвращает
    AgentSummaryResult — отдельный от `orchestrator.SummaryResult`, который остаётся
    зафиксированным форматом для дашборда (byCategory/byMonth).
    """

    @abstractmethod
    def get_transactions(self, filter: TransactionFilter) -> list[Transaction]: ...

    @abstractmethod
    def get_summary(self, filter: TransactionFilter, query: SummaryQuery) -> AgentSummaryResult: ...

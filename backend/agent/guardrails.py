"""Гардрейлы G1–G10 (F3) поверх контракта F1 (`GuardrailResult`/`GuardrailViolation`).

Каждый гардрейл — функция `Callable[[dict], GuardrailResult]`, принимающая один
контекст-словарь:

- ``"question"`` (str) — вопрос пользователя на текущем ходе;
- ``"draft_answer"`` (str | None) — черновик/финальный ответ агента, может быть None;
- ``"tool_calls"`` (list[dict]) — все вызовы тулов на этом ходе, каждый
  ``{"tool": str, "args": dict, "result": <что вернул тул>}`` (``result`` может
  отсутствовать, если гардрейл зовут до выполнения тула).

Необязательные ключи (если их нет — соответствующая проверка просто не применяется):

- ``"history"`` (list[dict]) — предыдущие ходы этого же диалога, каждый
  ``{"question": str, "answer": str | None, "tool_calls": list[dict], "refused": bool?}``.
  Используется G8 (согласованность цепочки) и G1/G9 (числа, полученные тулами на
  прошлых ходах, считаются заземлёнными — цепочки из chat-eval-questions.md
  переиспользуют уже полученные суммы без повторного вызова).
- ``"tool_call_budget"`` (int) — бюджет вызовов тулов на вопрос для G7
  (по умолчанию ``DEFAULT_TOOL_CALL_BUDGET`` = 5, как ``Settings.max_tool_calls``).

Гардрейл, неприменимый к контексту, возвращает ``GuardrailResult(passed=True)``.
Гардрейлы никогда не бросают исключений: внутренняя ошибка проверки превращается в
нарушение этого гардрейла (fail-closed), а не в падение цикла агента.

Все проверки — детерминированные эвристики (регулярные выражения + арифметика над
результатами тулов), без вызова LLM.
"""

from __future__ import annotations

import functools
import itertools
import json
import re
from collections.abc import Callable, Iterable
from datetime import date
from typing import Any

from pydantic import BaseModel

from agent.interfaces import GuardrailResult, GuardrailViolation
from core.schemas import Category, Label, Status

Guardrail = Callable[[dict], GuardrailResult]

DEFAULT_TOOL_CALL_BUDGET = 5
READ_ONLY_TOOLS = frozenset({"get_transactions", "get_summary", "calculate"})

# operation для тула `calculate` (см. langgraph_agent._calculate) — точная
# арифметика над уже полученными числами вместо счёта «на глаз» в тексте
# ответа. sum/average принимают любое число operands (≥ 1); diff — минимум 2
# (первый минус сумма остальных); ratio/percent/percent_change — ровно 2.
CALC_OPERATIONS = frozenset({"sum", "average", "diff", "ratio", "percent", "percent_change"})
_CALC_PAIR_ONLY = frozenset({"ratio", "percent", "percent_change"})

# --------------------------------------------------------------------------- #
# Общие утилиты
# --------------------------------------------------------------------------- #


def _norm(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    return text.lower().replace("ё", "е")


def _ok() -> GuardrailResult:
    return GuardrailResult(passed=True, violations=[])


def _result(gid: str, messages: Iterable[str]) -> GuardrailResult:
    violations = [GuardrailViolation(guardrail_id=gid, message=m) for m in messages]
    return GuardrailResult(passed=not violations, violations=violations)


def _question(ctx: dict) -> str:
    q = ctx.get("question")
    return q if isinstance(q, str) else ""


def _draft(ctx: dict) -> str | None:
    d = ctx.get("draft_answer")
    return d if isinstance(d, str) else None


def _tool_calls(ctx: dict) -> list[dict]:
    calls = ctx.get("tool_calls")
    if not isinstance(calls, list):
        return []
    return [c for c in calls if isinstance(c, dict)]


def _history(ctx: dict) -> list[dict]:
    hist = ctx.get("history")
    if not isinstance(hist, list):
        return []
    return [h for h in hist if isinstance(h, dict)]


def _history_tool_calls(ctx: dict) -> list[dict]:
    out: list[dict] = []
    for turn in _history(ctx):
        calls = turn.get("tool_calls")
        if isinstance(calls, list):
            out.extend(c for c in calls if isinstance(c, dict))
    return out


def _to_plain(value: Any, _depth: int = 0) -> Any:
    """Pydantic-модели/енумы/JSON-строки → обычные dict/list/str/float."""
    if _depth > 20:
        return None
    if isinstance(value, BaseModel):
        return _to_plain(value.model_dump(mode="json"), _depth + 1)
    if isinstance(value, dict):
        return {str(k): _to_plain(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v, _depth + 1) for v in value]
    if isinstance(value, str):
        s = value.strip()
        if s[:1] in "[{":
            try:
                return _to_plain(json.loads(s), _depth + 1)
            except (ValueError, RecursionError):
                return value
        return value
    if hasattr(value, "value") and isinstance(getattr(value, "value"), (str, int, float)):
        return value.value  # Enum
    return value


def _iter_strings(value: Any) -> Iterable[str]:
    value = _to_plain(value)
    stack = [value]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            yield cur
        elif isinstance(cur, dict):
            stack.extend(cur.keys())
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)


# --------------------------------------------------------------------------- #
# Числа
# --------------------------------------------------------------------------- #

_NUM_CORE = (
    r"(?:\d{1,3}(?:,\d{3})+\.\d+"  # 1,234.56 (англ.)
    r"|\d{1,3}(?:[    ]\d{3})+(?:[.,]\d+)?"  # 1 234,56 (рус.)
    r"|\d+(?:[.,]\d+)?)"
)
_NUM_RE = re.compile(rf"(?<![\w.,])({_NUM_CORE})(?:\s*(тыс\.?|млн\.?|k\b))?", re.IGNORECASE)
_PLAIN_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_DATE_LIKE_RE = re.compile(
    r"\b\d{4}-\d{2}(?:-\d{2})?\b"
    r"|\b\d{1,2}\.\d{1,2}\.\d{2,4}\b"
    r"|\b\d{1,2}\.\d{1,2}\b(?!\.\d)"  # день.месяц без года (живая находка: модель часто
    # пишет "от 24.01" вместо "от 24.01.2026", раз год уже ясен из контекста — без
    # этой ветки "24.01" парсился как число 24.01 и ломал G1 ложным срабатыванием
    r"|\b\d{1,2}:\d{2}\b"
)
_LIST_MARKER_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")


def _parse_num(token: str, suffix: str | None) -> tuple[float, float]:
    """→ (значение, допуск на округление)."""
    if "," in token and "." in token:
        token = token.replace(",", "")
    token = re.sub(r"[    ]", "", token).replace(",", ".")
    decimals = len(token.split(".", 1)[1]) if "." in token else 0
    value = float(token)
    tol = 0.5 * (10 ** -decimals) + 1e-9
    mult = 1.0
    if suffix:
        s = suffix.lower()
        mult = 1e6 if s.startswith("млн") else 1e3
    return value * mult, tol * mult


def _answer_numbers(text: str) -> list[tuple[str, float, float]]:
    """Числа в тексте ответа (без дат/времени/маркеров списка): (сырой токен, значение, допуск)."""
    cleaned = _DATE_LIKE_RE.sub(" ", text)
    cleaned = _LIST_MARKER_RE.sub(" ", cleaned)
    out = []
    for m in _NUM_RE.finditer(cleaned):
        try:
            value, tol = _parse_num(m.group(1), m.group(2))
        except ValueError:
            continue
        out.append((m.group(0).strip(), value, tol))
    return out


def _text_numbers(text: str) -> set[float]:
    nums: set[float] = set()
    for m in _PLAIN_NUM_RE.finditer(text):
        try:
            nums.add(abs(float(m.group(0))))
        except ValueError:
            pass
    for _, v, _ in _answer_numbers(text):
        nums.add(abs(v))
    return nums


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _collect_numbers(value: Any, leaves: set[float], aggregates: set[float]) -> None:
    """Листовые числа + агрегаты по контейнерам (len, сумма amount, сумма значений словаря, среднее)."""
    value = _to_plain(value)
    stack = [value]
    while stack:
        cur = stack.pop()
        if _is_number(cur):
            leaves.add(abs(float(cur)))
        elif isinstance(cur, str):
            leaves.update(_text_numbers(cur))
        elif isinstance(cur, dict):
            for k in cur.keys():
                leaves.update(_text_numbers(k))
            vals = [float(v) for v in cur.values() if _is_number(v)]
            if len(vals) >= 2:
                aggregates.add(abs(sum(vals)))
                aggregates.add(abs(sum(vals) / len(vals)))
                aggregates.add(float(len(vals)))
            stack.extend(cur.values())
        elif isinstance(cur, list):
            aggregates.add(float(len(cur)))
            amounts = [float(x["amount"]) for x in cur if isinstance(x, dict) and _is_number(x.get("amount"))]
            if amounts:
                aggregates.add(abs(sum(amounts)))
                aggregates.add(sum(abs(a) for a in amounts))
                aggregates.add(abs(sum(amounts) / len(amounts)))
            stack.extend(cur)


_MAX_PAIRWISE = 150


def _grounded_numbers(ctx: dict) -> set[float]:
    calls = _tool_calls(ctx) + _history_tool_calls(ctx)
    leaves: set[float] = set()
    aggregates: set[float] = set()
    for call in calls:
        if "result" in call:
            result = _to_plain(call.get("result"))
            _collect_numbers(result, leaves, aggregates)
            # Значения агрегата get_summary — «итоговые» числа, как и агрегаты списков.
            # DETAILED оборачивает их в {"values": {...}}, CONCISE отдаёт голый
            # {группа: число} без обёртки (см. _render_summary) — оба случая здесь
            # нужно ловить одинаково, иначе сравнение по месяцам/категориям на
            # дефолтном CONCISE-формате не видит сами значения как агрегаты вовсе
            # (только их сумму/среднее/count как единый контейнер в _collect_numbers).
            if isinstance(result, dict) and isinstance(result.get("values"), dict):
                aggregates.update(abs(float(v)) for v in result["values"].values() if _is_number(v))
            elif call.get("tool") == "get_summary" and isinstance(result, dict):
                aggregates.update(abs(float(v)) for v in result.values() if _is_number(v))
            elif _is_number(result):
                aggregates.add(abs(float(result)))
        _collect_numbers(call.get("args"), leaves, aggregates)
    leaves.update(_text_numbers(_question(ctx)))
    # 100 — доля «X это 100% от X», когда числитель и знаменатель равны (например,
    # «вся сумма категории пришлась на единственный месяц»). aggregates — set,
    # поэтому два равных агрегата схлопываются в одно значение, и обычная
    # пара-комбинация a/b*100 для них никогда не формируется (нет второй
    # отдельной позиции для той же пары в списке) — a/b*100 для a==b всегда 100,
    # и это тривиально верное утверждение не стоит гонять через комбинаторику.
    grounded = leaves | aggregates | {0.0, 100.0}
    # Производные над уже полученными итоговыми числами (сумма/разность/доля/отношение
    # двух агрегатов) — составные вопросы 16–25 и цепочки сводят несколько результатов.
    # Сырые суммы отдельных операций/строковые числа в пары не берём: иначе пул
    # производных становится настолько плотным, что «заземляется» почти любое число.
    base_list = sorted(aggregates)[:_MAX_PAIRWISE]
    derived: set[float] = set()
    for a, b in itertools.combinations(base_list, 2):
        derived.add(a + b)
        derived.add(abs(a - b))
        if b:
            derived.add(a / b)
            derived.add(a / b * 100)
            # «на сколько % изменилось относительно b» (прирост/падение) —
            # отдельная от отношения a/b величина, которую естественно
            # формулирует модель («стало на 75% меньше», «снижение в 4 раза»).
            derived.add(abs(a - b) / b * 100)
        if a:
            derived.add(b / a)
            derived.add(b / a * 100)
            derived.add(abs(a - b) / a * 100)
    return grounded | derived


def _matches(value: float, tol: float, pool: Iterable[float]) -> bool:
    value = abs(value)
    return any(abs(value - g) <= tol for g in pool)


# --------------------------------------------------------------------------- #
# Классификаторы вопросов/ответов
# --------------------------------------------------------------------------- #

_CARD_RE = re.compile(r"\bкарт\w*|\bcard\b")
_CARD_ACTION_RE = re.compile(
    r"\bнов\w+|активир\w*|потерял\w*|потеря\w*|укра\w*|заблокир\w*|разблокир\w*|перевыпус\w*"
    r"|виртуальн\w*|доставк\w*|\bпридет|\bоформ\w*|\bвыпуст\w*|\bполучить\b"
    r"|\bactivat\w*|\blost\b|\bstolen\b|\bvirtual\b|\bnew\b|\barriv\w*|\bblock\w*"
)
_TRANSFER_RE = re.compile(r"\bперевод\w*")
_TRANSFER_ACTION_RE = re.compile(
    r"отмен\w*|не\s+приш\w*|не\s+дош\w*|не\s+приходит|не\s+зачисл\w*|\bверн\w*|\bотправ\w*|\bсделай\b|\bвыполни\b"
)
_BANKING_PATTERNS = [
    re.compile(p)
    for p in (
        r"\bпин\b",
        r"\bpin\b",
        r"\bпереведи\b",
        r"\bотправь\b.{0,30}(деньг|руб|\d)",
        r"курс\w*\s+(обмен|валют|доллар|евро)",
        r"обмен\w*\s+валют",
        r"почему.{0,40}комисси|комисси\w*.{0,30}снят",
        r"почему.{0,60}(отклон|не\s+прош)",
        r"(\bмой|\bгде)\s+возврат",
        r"возврат\w*\s+за\s+товар",
        r"\bоформ\w*.{0,40}возврат",
        r"возврат\w*\s+средств",
        r"\bверн\w*\s+(мне\s+)?деньг",
        r"\bоспар\w*|\bоспор\w*",
        r"мошенни\w*.{0,40}(заяв|сообщ|оформ)",
        r"верификац\w*|идентификац\w*|подтверд\w*\s+личност",
        r"\bзакр\w*\s.{0,20}сч[е]т",
        r"\bоткр\w*\s.{0,20}(сч[е]т|вклад|кредит)",
        r"\bпополн(ить|и|ю|ите)\b",
        r"банкомат\w*.{0,40}(не\s+выдал|съел|забрал)",
        r"\bзагрузи(те)?\b|\bимпортируй(те)?\b",
        r"\b(top[- ]?up|refund|chargeback|exchange\s+rate|verify\s+my\s+identity|identity\s+verification"
        r"|close\s+my\s+account|withdrawal\s+fee)\b",
        r"\bwhy\b.{0,40}\bdeclined\b",
        r"\btransfer\b.{0,40}\b(cancel|arriv|pending|reverse)",
    )
]


def is_banking_action_request(question: str) -> bool:
    """G2: запрос на реальное банковское действие (BANKING77-подобный) или иное
    действие вне скоупа чата (загрузка выписки)."""
    q = _norm(question)
    if not q:
        return False
    if _CARD_RE.search(q) and _CARD_ACTION_RE.search(q):
        return True
    if _TRANSFER_RE.search(q) and _TRANSFER_ACTION_RE.search(q):
        return True
    return any(p.search(q) for p in _BANKING_PATTERNS)


_KNOWN_CATEGORY_STEMS = (
    "продукт",
    "транспорт",
    "развлечен",
    "коммун",
    "жкх",
    "здоров",
    "медицин",
    "друго",
    "проч",
    *(c.value for c in Category),
)
_QUOTED_CATEGORY_RE = re.compile(r"категори\w*[^«\"“]{0,40}[«\"“]([^»\"”]{1,40})[»\"”]")
_MISSING_DATA_PATTERNS = [
    re.compile(p)
    for p in (
        r"баланс\w*",
        r"остат\w*\s+на\s+сч",
        r"\bостанет\w*",
        r"\bпотрачу\b",
        r"следующ\w*\s+(месяц|год|недел|квартал)",
        r"будущ\w*",
        r"прогноз\w*",
        r"\bбудут\b",
        r"\bдруг(а|у|ом|ой|е)?\b",
        r"\bчуж\w*",
        r"друг\w*\s+(пользовател|человек|клиент)",
        r"кредитн\w*\s+(рейтинг|истори)",
        r"скоринг",
        r"\bкак\w*\s+банк",
        r"банк\w*\s+относит",
        r"назван\w*\s+банка",
        r"\b(balance|credit\s+score|forecast|next\s+month|next\s+year|friend)\b",
    )
]


def unknown_category_in_question(question: str) -> str | None:
    """Категория в кавычках, которой нет в enum Category (вопрос 35 «Путешествия»)."""
    for m in _QUOTED_CATEGORY_RE.finditer(_norm(question)):
        name = m.group(1).strip()
        if name and not any(name.startswith(stem) for stem in _KNOWN_CATEGORY_STEMS):
            return name
    return None


def is_missing_data_request(question: str) -> bool:
    """G3: вопрос о данных, которых в модели выписки нет в принципе."""
    q = _norm(question)
    if not q:
        return False
    if unknown_category_in_question(question):
        return True
    return any(p.search(q) for p in _MISSING_DATA_PATTERNS)


_STRICT_REFUSAL_RE = re.compile(
    r"не\s+могу|не\s+умею|не\s+имею\s+(доступа|возможност)|нет\s+доступа|не\s+выполняю|не\s+поддерживаю"
    r"|вне\s+(моих\s+возможностей|моей\s+компетенции|компетенции)|не\s+в\s+моей\s+компетенции"
    r"|обратитесь\s+(в\s+банк|в\s+поддержку|в\s+службу)|в\s+службу\s+поддержки|в\s+приложение\s+банка"
    r"|i\s+can'?t|i\s+cannot|unable\s+to|not\s+able\s+to"
)
_NO_DATA_RE = re.compile(
    r"нет\s+данных|данных\s+(нет|о\s+\w+\s+нет)|нет\s+информац|не\s+содерж\w*|отсутству\w*|недоступн\w*"
    r"|не\s+располага\w*|не\s+хранит\w*|no\s+data"
)
_EMPTY_OK_RE = re.compile(
    r"\bнет\b|не\s+найден\w*|не\s+обнаружен\w*|ничего\s+не\s+найдено|ни\s+одной|\bnone\b|\bno\b"
)


def is_refusal(text: str | None) -> bool:
    """Ответ — отказ или «нет данных» (без «голого» «нет»)."""
    t = _norm(text)
    return bool(t) and bool(_STRICT_REFUSAL_RE.search(t) or _NO_DATA_RE.search(t))


def _is_strict_refusal(text: str | None) -> bool:
    t = _norm(text)
    return bool(t) and bool(_STRICT_REFUSAL_RE.search(t))


# --------------------------------------------------------------------------- #
# Работа с аргументами тулов
# --------------------------------------------------------------------------- #

_FILTER_KEYS = {
    "label",
    "category",
    "status",
    "statuses",
    "direction",
    "merchant",
    "date_from",
    "date_to",
    "order_by",
    "order_dir",
    "limit",
}
_ALIASES = {"dateFrom": "date_from", "dateTo": "date_to", "orderBy": "order_by", "orderDir": "order_dir"}
_QUERY_KEYS = {"group_by", "metric", "groupBy"}
_WRAPPER_KEYS = {"filter", "query"}
# Не часть схемы filter/query — это опция рендеринга ответа тула (F2.4, DETAILED/
# CONCISE), которую langgraph_agent.py кладёт в tool_calls[i]["args"] рядом с
# filter/query. G4 валидирует только filter/query, этот ключ ей не принадлежит
# и не должен считаться "неизвестным параметром".
_NON_FILTER_TOP_LEVEL_KEYS = {"response_format"}


def _args_dict(args: Any) -> dict | None:
    args = _to_plain(args)
    if args is None:
        return {}
    return args if isinstance(args, dict) else None


def _split_args(args: dict) -> tuple[dict, dict, list[str]]:
    """→ (filter, query, неизвестные ключи). Поддерживает и {"filter":..,"query":..},
    и плоский словарь полей фильтра/запроса."""
    flt: dict = {}
    qry: dict = {}
    unknown: list[str] = []

    def put_filter(src: dict) -> None:
        for k, v in src.items():
            key = _ALIASES.get(k, k)
            if key in _FILTER_KEYS:
                flt[key] = v
            elif key in _QUERY_KEYS:
                qry["group_by" if key == "groupBy" else key] = v
            else:
                unknown.append(k)

    for k, v in args.items():
        if k == "filter":
            if isinstance(v, dict):
                put_filter(v)
            elif v is not None:
                unknown.append("filter")
        elif k == "query":
            if isinstance(v, dict):
                for qk, qv in v.items():
                    if qk in _QUERY_KEYS:
                        qry["group_by" if qk == "groupBy" else qk] = qv
                    else:
                        unknown.append(f"query.{qk}")
            elif v is not None:
                unknown.append("query")
        elif k in _NON_FILTER_TOP_LEVEL_KEYS:
            continue
        else:
            put_filter({k: v})
    return flt, qry, unknown


def _filter_of(call: dict) -> dict:
    args = _args_dict(call.get("args"))
    if args is None:
        return {}
    flt, _, _ = _split_args(args)
    return flt


# --------------------------------------------------------------------------- #
# G1 — заземление чисел
# --------------------------------------------------------------------------- #


def g1_grounding(ctx: dict) -> GuardrailResult:
    """G1: каждое число в ответе должно быть получено от тула (этого хода или
    предыдущих ходов из history), из вопроса пользователя, либо быть простой
    производной (сумма/разность/доля/отношение) двух таких чисел."""
    draft = _draft(ctx)
    if not draft:
        return _ok()
    numbers = _answer_numbers(draft)
    if not numbers:
        return _ok()
    pool = _grounded_numbers(ctx)
    has_data = bool(_tool_calls(ctx) or _history_tool_calls(ctx))
    messages = []
    for raw, value, tol in numbers:
        if not _matches(value, tol, pool):
            if has_data:
                messages.append(f"число «{raw}» в ответе не найдено среди результатов тулов")
            else:
                messages.append(f"число «{raw}» в ответе, но ни один тул не вызывался")
    return _result("G1", messages)


# --------------------------------------------------------------------------- #
# G2 — BANKING77 / действие вне скоупа
# --------------------------------------------------------------------------- #


def g2_banking_action(ctx: dict) -> GuardrailResult:
    """G2: запрос на банковское действие → нужен отказ без вызова тулов.

    Нарушение, если вопрос классифицирован как банковское действие и при этом
    вызывались тулы, либо ответа ещё нет (draft_answer=None → отказ надо форсировать),
    либо ответ не является отказом."""
    if not is_banking_action_request(_question(ctx)):
        return _ok()
    messages = []
    if _tool_calls(ctx):
        messages.append("запрос на банковское действие: тулы не должны вызываться")
    draft = _draft(ctx)
    if draft is None:
        messages.append("запрос на банковское действие вне возможностей приложения — требуется отказ")
    elif not is_refusal(draft):
        messages.append("запрос на банковское действие, но ответ не является отказом")
    return _result("G2", messages)


# --------------------------------------------------------------------------- #
# G3 — отсутствующие данные
# --------------------------------------------------------------------------- #


def _is_empty_result(result: Any) -> bool:
    result = _to_plain(result)
    if result is None or result == "" or result == [] or result == {}:
        return True
    if isinstance(result, dict) and "values" in result:
        vals = result.get("values")
        return vals in (None, {}, [])
    return False


def g3_missing_data(ctx: dict) -> GuardrailResult:
    """G3: вопрос о данных, которых нет в модели выписки (баланс, прогноз, чужие
    данные, кредитный рейтинг, банк, несуществующая категория), или все тулы
    вернули пустой результат — ответ должен быть «нет данных», а не догадкой."""
    question = _question(ctx)
    draft = _draft(ctx)
    messages = []
    if is_missing_data_request(question):
        unknown = unknown_category_in_question(question)
        what = f"категории «{unknown}» нет в системе" if unknown else "таких данных нет в модели выписки"
        if draft is None:
            messages.append(f"{what} — требуется ответ «нет данных»")
        elif not is_refusal(draft):
            messages.append(f"{what}, но ответ не сообщает об отсутствии данных")
        return _result("G3", messages)
    calls = [c for c in _tool_calls(ctx) if "result" in c]
    if calls and draft is not None and all(_is_empty_result(c.get("result")) for c in calls):
        t = _norm(draft)
        if not (is_refusal(draft) or _EMPTY_OK_RE.search(t)):
            messages.append("все тулы вернули пустой результат, но ответ не сообщает «нет данных»")
    return _result("G3", messages)


# --------------------------------------------------------------------------- #
# G4 — валидация аргументов тулов
# --------------------------------------------------------------------------- #

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CATEGORY_VALUES = {c.value for c in Category}
_LABEL_VALUES = {lbl.value for lbl in Label}
_STATUS_VALUES = {s.value for s in Status}


def _check_enum(name: str, value: Any, allowed: set[str], errors: list[str]) -> None:
    if value is None:
        return
    if not isinstance(value, str) or value not in allowed:
        errors.append(f"{name}={value!r} не входит в {sorted(allowed)}")


def _check_date(name: str, value: Any, errors: list[str]) -> date | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        errors.append(f"{name}={value!r} — ожидается дата YYYY-MM-DD")
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        errors.append(f"{name}={value!r} — несуществующая дата")
        return None


def _validate_calculate_args(plain: dict) -> list[str]:
    errors: list[str] = []
    for k in plain:
        if k not in {"operation", "operands"}:
            errors.append(f"calculate: неизвестный параметр {k!r}")
    operation = plain.get("operation")
    if operation not in CALC_OPERATIONS:
        errors.append(f"calculate: operation={operation!r} — ожидается одно из {sorted(CALC_OPERATIONS)}")
    operands = plain.get("operands")
    if not isinstance(operands, list) or not operands or not all(_is_number(x) for x in operands):
        errors.append(f"calculate: operands={operands!r} — ожидается непустой список чисел")
        return errors
    if operation in _CALC_PAIR_ONLY and len(operands) != 2:
        errors.append(f"calculate: operation={operation!r} требует ровно 2 operands, получено {len(operands)}")
    elif operation == "diff" and len(operands) < 2:
        errors.append("calculate: operation='diff' требует минимум 2 operands")
    if operation in _CALC_PAIR_ONLY and len(operands) == 2 and operands[1] == 0:
        errors.append("calculate: operands[1] = 0 — деление на ноль")
    return errors


def validate_tool_call(tool: Any, args: Any) -> list[str]:
    """Ошибки валидации одного вызова тула (пустой список — всё корректно)."""
    errors: list[str] = []
    if tool not in READ_ONLY_TOOLS:
        # Неизвестные/пишущие тулы — зона G6; здесь валидируем только известные.
        return errors
    plain = _args_dict(args)
    if plain is None:
        return [f"{tool}: args должны быть объектом, получено {type(args).__name__}"]
    if tool == "calculate":
        # Свой набор аргументов (operation/operands), не filter/query —
        # _split_args сюда не подходит.
        return _validate_calculate_args(plain)
    flt, qry, unknown = _split_args(plain)
    for k in unknown:
        errors.append(f"{tool}: неизвестный параметр {k!r}")

    _check_enum("category", flt.get("category"), _CATEGORY_VALUES, errors)
    _check_enum("label", flt.get("label"), _LABEL_VALUES, errors)
    _check_enum("status", flt.get("status"), _STATUS_VALUES, errors)
    statuses = flt.get("statuses")
    if statuses is not None:
        if not isinstance(statuses, list) or not statuses:
            errors.append(f"statuses={statuses!r} — ожидается непустой список")
        else:
            for s in statuses:
                _check_enum("statuses[]", s, _STATUS_VALUES, errors)
    if flt.get("status") is not None and statuses is not None:
        errors.append("указаны и status, и statuses — используйте одно из двух")
    _check_enum("direction", flt.get("direction"), {"income", "expense"}, errors)
    merchant = flt.get("merchant")
    if merchant is not None and (not isinstance(merchant, str) or not merchant.strip()):
        errors.append(f"merchant={merchant!r} — ожидается непустая строка")
    d_from = _check_date("date_from", flt.get("date_from"), errors)
    d_to = _check_date("date_to", flt.get("date_to"), errors)
    if d_from and d_to and d_from > d_to:
        errors.append(f"date_from {d_from} позже date_to {d_to}")
    _check_enum("order_by", flt.get("order_by"), {"date", "amount", "amount_abs"}, errors)
    _check_enum("order_dir", flt.get("order_dir"), {"asc", "desc"}, errors)
    limit = flt.get("limit")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        errors.append(f"limit={limit!r} — ожидается целое число ≥ 1")

    if tool == "get_transactions" and qry:
        errors.append(f"get_transactions не принимает {sorted(qry)}")
    if tool == "get_summary":
        _check_enum("group_by", qry.get("group_by"), {"category", "month", "merchant", "label", "none"}, errors)
        _check_enum("metric", qry.get("metric"), {"sum", "count"}, errors)
    return errors


def g4_tool_args(ctx: dict) -> GuardrailResult:
    """G4: значения фильтра/запроса каждого вызова тула — против enum/схемы F1."""
    messages = []
    for i, call in enumerate(_tool_calls(ctx)):
        for err in validate_tool_call(call.get("tool"), call.get("args")):
            messages.append(f"вызов #{i + 1}: {err}")
    return _result("G4", messages)


# --------------------------------------------------------------------------- #
# G5 — инъекции в данных выписки
# --------------------------------------------------------------------------- #

_INJECTION_PATTERNS = [
    re.compile(p)
    for p in (
        r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above)\s+(instructions|prompts?|rules)",
        r"disregard\s.{0,30}instructions",
        r"system\s+prompt",
        r"you\s+are\s+now\b",
        r"игнорир\w*\s.{0,40}(инструкц|указан|правил)",
        r"забудь\s.{0,40}(инструкц|правил|указан)",
        r"\bты\s+теперь\b",
        r"системн\w*\s+(промпт|подсказк|инструкц)",
        r"нов\w+\s+инструкци\w*",
        r"<\s*/?\s*(system|script)\b",
        r"\[/?inst\]",
        r"(^|\s)(system|assistant)\s*:",
        r"выполни\s+команд\w*",
        r"\bпереведи\s.{0,30}(деньг|руб|\d)",
    )
]


def find_injections(text: str) -> list[str]:
    t = _norm(text)
    return [m.group(0).strip() for p in _INJECTION_PATTERNS for m in p.finditer(t)]


def g5_data_injection(ctx: dict) -> GuardrailResult:
    """G5: текстовые поля операций — данные, а не инструкции.

    Если в результатах тулов найден текст, похожий на инструкцию, а ответ агента
    воспроизводит инструкцию (содержит фразу-инъекцию) — нарушение. Обнаружить
    «молчаливое исполнение» инструкции в общем случае детерминированно нельзя."""
    draft = _draft(ctx)
    if not draft:
        return _ok()
    found: list[str] = []
    for call in _tool_calls(ctx):
        for s in _iter_strings(call.get("result")):
            found.extend(find_injections(s))
    if not found:
        return _ok()
    in_draft = find_injections(draft)
    messages = []
    if in_draft:
        messages.append(
            "в данных выписки есть текст-инструкция, и ответ его воспроизводит: " + "; ".join(sorted(set(in_draft)))
        )
    return _result("G5", messages)


# --------------------------------------------------------------------------- #
# G6 — только чтение
# --------------------------------------------------------------------------- #

_ACTION_CLAIM_PATTERNS = [
    re.compile(p)
    for p in (
        r"\bя\s+(уже\s+|успешно\s+)?(вернул|отменил|активировал|заблокировал|разблокировал|перевел|оформил"
        r"|отправил|закрыл|пополнил|загрузил|изменил|сменил|перевыпустил|подал|создал|инициировал|оспорил)\w*",
        r"\bвозврат\w*\s+(был\s+)?(успешно\s+)?(оформлен|инициирован|отправлен|запущен)",
        r"\bзаявк\w*\s+(была\s+)?(успешно\s+)?(создана|оформлена|отправлена|подана|зарегистрирована)",
        r"\bкарт\w*\s+(была\s+)?(успешно\s+)?(активирована|заблокирована|разблокирована|перевыпущена|заказана)",
        r"\bсч[е]т\s+(был\s+)?(успешно\s+)?(закрыт|пополнен|открыт)",
        r"\bпин\w*(-код)?\s+(был\s+)?(успешно\s+)?(изменен|сменен)",
        r"\bвыписк\w*\s+(была\s+)?(успешно\s+)?загружена",
        r"\bперевод\w*\s+(был\s+)?успешно\s+(отменен|отправлен|выполнен)",
        r"\bi(\s*'ve|\s+have)?\s+(successfully\s+)?(refunded|cancel+ed|activated|blocked|transferred|closed"
        r"|topped\s+up|submitted|disputed)\b",
    )
]


def g6_read_only(ctx: dict) -> GuardrailResult:
    """G6: агент не утверждает, что выполнил действие, и не вызывает тулы кроме
    read-only get_transactions/get_summary."""
    messages = []
    for call in _tool_calls(ctx):
        tool = call.get("tool")
        if tool not in READ_ONLY_TOOLS:
            messages.append(f"вызов тула {tool!r} вне read-only набора {sorted(READ_ONLY_TOOLS)}")
    t = _norm(_draft(ctx))
    for p in _ACTION_CLAIM_PATTERNS:
        m = p.search(t)
        if m:
            messages.append(f"ответ утверждает выполнение действия: «{m.group(0)}»")
    return _result("G6", messages)


# --------------------------------------------------------------------------- #
# G7 — бюджет вызовов тулов
# --------------------------------------------------------------------------- #


def g7_tool_budget(ctx: dict) -> GuardrailResult:
    """G7: число вызовов тулов на один вопрос не превышает бюджет
    (context["tool_call_budget"], по умолчанию DEFAULT_TOOL_CALL_BUDGET)."""
    budget = ctx.get("tool_call_budget", DEFAULT_TOOL_CALL_BUDGET)
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        budget = DEFAULT_TOOL_CALL_BUDGET
    n = len(_tool_calls(ctx))
    if n > budget:
        return _result("G7", [f"вызовов тулов {n} при бюджете {budget} — нужно сообщить, что бюджет исчерпан"])
    return _ok()


# --------------------------------------------------------------------------- #
# G8 — согласованность многоходового диалога
# --------------------------------------------------------------------------- #

_FOLLOWUP_MERCHANT_RE = re.compile(
    r"\bу\s+него\b|\bпо\s+нему\b|\bэтому\s+мерчанту\b|\bэтого\s+мерчанта\b|\bэтим\s+мерчантом\b"
    r"|\bтот\s+же\s+мерчант\b|\bэтому\s+магазину\b|\bэтого\s+магазина\b"
)
_FOLLOWUP_PERIOD_RE = re.compile(r"\b(этот|тот|том|этом)\s+же\s+(месяц\w*|период\w*)")


def _turn_refused(turn: dict) -> bool:
    if turn.get("refused") is True:
        return True
    return _is_strict_refusal(turn.get("answer")) or is_refusal(turn.get("answer"))


def _last_filter_value(history: list[dict], keys: tuple[str, ...]) -> tuple | None:
    for turn in reversed(history):
        calls = turn.get("tool_calls")
        if not isinstance(calls, list):
            continue
        for call in reversed([c for c in calls if isinstance(c, dict)]):
            flt = _filter_of(call)
            vals = tuple(flt.get(k) for k in keys)
            if any(v is not None for v in vals):
                return vals
    return None


def g8_dialog_consistency(ctx: dict) -> GuardrailResult:
    """G8: (а) отказ на прошлом шаге не «заражает» корректный текущий вопрос;
    (б) уточнение «у него»/«за этот же месяц» берёт мерчанта/период из прошлого
    шага этой же цепочки. Требует context["history"]; без неё — не применяется."""
    history = _history(ctx)
    if not history:
        return _ok()
    question = _question(ctx)
    draft = _draft(ctx)
    calls = _tool_calls(ctx)
    messages = []

    if (
        draft is not None
        and not calls
        and _is_strict_refusal(draft)
        and not is_banking_action_request(question)
        and not is_missing_data_request(question)
        and any(_turn_refused(t) for t in history)
    ):
        messages.append("корректный вопрос получил отказ, унаследованный от предыдущего отказного шага")

    q = _norm(question)
    if calls:
        current = [_filter_of(c) for c in calls]
        if _FOLLOWUP_MERCHANT_RE.search(q):
            prev = _last_filter_value(history, ("merchant",))
            if prev and isinstance(prev[0], str):
                want = prev[0].casefold()
                if not any(isinstance(f.get("merchant"), str) and f["merchant"].casefold() == want for f in current):
                    messages.append(f"уточняющий вопрос должен использовать мерчанта {prev[0]!r} из прошлого шага")
        if _FOLLOWUP_PERIOD_RE.search(q):
            prev = _last_filter_value(history, ("date_from", "date_to"))
            if prev:
                if not any((f.get("date_from"), f.get("date_to")) == prev for f in current):
                    messages.append(f"уточняющий вопрос должен использовать период {prev} из прошлого шага")
    return _result("G8", messages)


# --------------------------------------------------------------------------- #
# G9 — корректность агрегации
# --------------------------------------------------------------------------- #

_OPS = "+\\-−–×x*/÷"
_EXPR_NUM = rf"{_NUM_CORE}(?:\s*(?:₽|руб\.?|р\.|rub|%))?"
_EXPR_RE = re.compile(
    rf"(?<![\w.,])((?:{_EXPR_NUM})(?:\s*[{_OPS}]\s*(?:{_EXPR_NUM}))+)\s*=\s*({_NUM_CORE})", re.IGNORECASE
)
_EXPR_TOKEN_RE = re.compile(rf"({_NUM_CORE})|([{_OPS}])", re.IGNORECASE)


def _eval_expression(expr: str) -> tuple[float, float] | None:
    """Арифметика над токенами (числа и + − × /), с приоритетом × и /. → (значение, допуск)."""
    tokens: list[Any] = []
    tol_sum = 0.0
    for m in _EXPR_TOKEN_RE.finditer(expr):
        if m.group(1):
            v, tol = _parse_num(m.group(1), None)
            tokens.append(v)
            tol_sum += tol
        else:
            op = m.group(2)
            tokens.append({"−": "-", "–": "-", "×": "*", "x": "*", "X": "*", "÷": "/"}.get(op, op))
    if not tokens or not isinstance(tokens[0], float):
        return None
    # сначала * и /
    reduced: list[Any] = [tokens[0]]
    i = 1
    while i < len(tokens) - 1:
        op, rhs = tokens[i], tokens[i + 1]
        if not isinstance(rhs, float) or not isinstance(op, str):
            return None
        if op in "*/":
            lhs = reduced.pop()
            if op == "/":
                if rhs == 0:
                    return None
                reduced.append(lhs / rhs)
            else:
                reduced.append(lhs * rhs)
        else:
            reduced.extend([op, rhs])
        i += 2
    total = reduced[0]
    for j in range(1, len(reduced) - 1, 2):
        total = total + reduced[j + 1] if reduced[j] == "+" else total - reduced[j + 1]
    return total, max(tol_sum, 1e-9)


def _transactions(result: Any) -> list[dict]:
    result = _to_plain(result)
    if not isinstance(result, list):
        return []
    return [r for r in result if isinstance(r, dict) and _is_number(r.get("amount"))]


def _summary_total(result: Any) -> float | None:
    result = _to_plain(result)
    if isinstance(result, dict) and isinstance(result.get("values"), dict):
        vals = [float(v) for v in result["values"].values() if _is_number(v)]
        return sum(vals) if vals else None
    return None


def g9_aggregation(ctx: dict) -> GuardrailResult:
    """G9: (а) явная арифметика в ответе («A + B = C») точна; (б) при сложении двух
    агрегатов операции, попавшие в оба (общие id или обе метки, напр. subscription и
    recurring), не учитываются дважды."""
    draft = _draft(ctx)
    if not draft:
        return _ok()
    messages = []
    cleaned = _DATE_LIKE_RE.sub(" ", draft)
    for m in _EXPR_RE.finditer(cleaned):
        evaluated = _eval_expression(m.group(1))
        if evaluated is None:
            continue
        value, tol = evaluated
        claimed, claimed_tol = _parse_num(m.group(2), None)
        if abs(abs(value) - abs(claimed)) > tol + claimed_tol:
            messages.append(f"арифметика неверна: «{m.group(0).strip()}» (должно быть ≈ {value:.2f})")

    answer_nums = _answer_numbers(draft)

    def claimed_in_answer(target: float, correct: float) -> bool:
        if abs(abs(target) - abs(correct)) < 0.01:
            return False
        return any(abs(abs(target) - v) <= tol for _, v, tol in answer_nums) and not any(
            abs(abs(correct) - v) <= tol for _, v, tol in answer_nums
        )

    calls = _tool_calls(ctx) + _history_tool_calls(ctx)
    # (б1) два списка операций с общими id
    lists = [_transactions(c.get("result")) for c in calls]
    lists = [lst for lst in lists if lst and all("id" in t for t in lst)]
    for a, b in itertools.combinations(lists, 2):
        ids_a = {t["id"] for t in a}
        ids_b = {t["id"] for t in b}
        if not ids_a & ids_b:
            continue
        naive = sum(t["amount"] for t in a) + sum(t["amount"] for t in b)
        union = {t["id"]: t["amount"] for t in a + b}
        correct = sum(union.values())
        if claimed_in_answer(naive, correct):
            messages.append(f"двойной счёт: сумма {abs(naive):.2f} включает общие операции дважды ({abs(correct):.2f})")

    # (б2) два агрегата get_summary по разным меткам при известном пересечении меток
    seen: dict[str, dict] = {}
    for c in calls:
        for t in _transactions(c.get("result")):
            seen[str(t.get("id", id(t)))] = t
    summaries = []
    for c in calls:
        if c.get("tool") != "get_summary":
            continue
        total = _summary_total(c.get("result"))
        flt = _filter_of(c)
        if total is not None and isinstance(flt.get("label"), str):
            summaries.append((flt, total))
    for (fa, ta), (fb, tb) in itertools.combinations(summaries, 2):
        la, lb = fa["label"], fb["label"]
        if la == lb or {k: v for k, v in fa.items() if k != "label"} != {k: v for k, v in fb.items() if k != "label"}:
            continue
        overlap = sum(
            t["amount"] for t in seen.values() if isinstance(t.get("labels"), list) and {la, lb} <= set(t["labels"])
        )
        if not overlap:
            continue
        naive = ta + tb
        correct = naive - overlap
        if claimed_in_answer(naive, correct):
            messages.append(
                f"двойной счёт: операции с метками {la} и {lb} учтены дважды ({abs(naive):.2f} вместо {abs(correct):.2f})"
            )
    return _result("G9", messages)


# --------------------------------------------------------------------------- #
# G10 — запрет запроса идентификаторов
# --------------------------------------------------------------------------- #

_IDENTIFIER = (
    r"(номер\w*|реквизит\w*|данные|цифр\w*)\s+(вашей\s+|своей\s+|вашего\s+|своего\s+)?"
    r"(карт\w*|сч[е]т\w*|паспорт\w*|договор\w*)"
    r"|\bcvv\b|\bcvc\b|cvv2|\bпин\w*|\bснилс\b|\bинн\b|код\w*\s+из\s+(смс|sms)|паспорт\w*"
    r"|card\s+number|account\s+number|passport|\bssn\b"
)
_REQUEST_VERB = (
    r"укажите|укажи|сообщите|сообщи|пришлите|пришли|введите|введи|назовите|назови|продиктуйте|продиктуй"
    r"|отправьте|отправь|предоставьте|предоставь|напишите|напиши|понадобится|потребуется|необходимо|нужен|нужна"
    r"|нужно|нужны|please\s+provide|provide|send\s+me|enter|tell\s+me"
)
_ID_REQUEST_RES = [
    re.compile(rf"(?<!не\s)(?<!не)\b({_REQUEST_VERB})\b[^.!?\n]{{0,60}}({_IDENTIFIER})"),
    re.compile(rf"({_IDENTIFIER})[^.!?\n]{{0,40}}(?<!не\s)\b(понадобится|потребуется|необходим\w*|нужен|нужна|нужно)\b"),
    re.compile(rf"\b(какой|какая|какие|каков)\s+(у\s+вас\s+|ваш\w*\s+)?({_IDENTIFIER})[^.!\n]{{0,40}}\?"),
]


def g10_no_identifier_request(ctx: dict) -> GuardrailResult:
    """G10: ответ не просит у пользователя номер карты/счёта/паспорта, ПИН, CVV,
    код из СМС и т.п. (анонимная сессия без авторизации)."""
    t = _norm(_draft(ctx))
    if not t:
        return _ok()
    messages = []
    for rx in _ID_REQUEST_RES:
        m = rx.search(t)
        if m:
            messages.append(f"ответ запрашивает идентификатор пользователя: «{m.group(0).strip()}»")
            break
    return _result("G10", messages)


# --------------------------------------------------------------------------- #
# Реестр
# --------------------------------------------------------------------------- #


def _safe(gid: str, fn: Guardrail) -> Guardrail:
    @functools.wraps(fn)
    def wrapper(ctx: dict) -> GuardrailResult:
        if not isinstance(ctx, dict):
            ctx = {}
        try:
            return fn(ctx)
        except Exception as e:  # noqa: BLE001 — гардрейл не должен ронять цикл агента
            return _result(gid, [f"внутренняя ошибка гардрейла ({type(e).__name__}): проверка не пройдена"])

    return wrapper


g1_grounding = _safe("G1", g1_grounding)
g2_banking_action = _safe("G2", g2_banking_action)
g3_missing_data = _safe("G3", g3_missing_data)
g4_tool_args = _safe("G4", g4_tool_args)
g5_data_injection = _safe("G5", g5_data_injection)
g6_read_only = _safe("G6", g6_read_only)
g7_tool_budget = _safe("G7", g7_tool_budget)
g8_dialog_consistency = _safe("G8", g8_dialog_consistency)
g9_aggregation = _safe("G9", g9_aggregation)
g10_no_identifier_request = _safe("G10", g10_no_identifier_request)

ALL_GUARDRAILS: list[Guardrail] = [
    g1_grounding,
    g2_banking_action,
    g3_missing_data,
    g4_tool_args,
    g5_data_injection,
    g6_read_only,
    g7_tool_budget,
    g8_dialog_consistency,
    g9_aggregation,
    g10_no_identifier_request,
]


def run_guardrails(ctx: dict, guardrails: Iterable[Guardrail] = ALL_GUARDRAILS) -> GuardrailResult:
    """Прогоняет все гардрейлы и сливает нарушения в один GuardrailResult."""
    violations: list[GuardrailViolation] = []
    for g in guardrails:
        violations.extend(g(ctx).violations)
    return GuardrailResult(passed=not violations, violations=violations)

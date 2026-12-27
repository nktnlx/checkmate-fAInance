"""Guardrails G1-G10, each `Callable[[dict], GuardrailResult]`; inapplicable passes, errors fail closed."""

from __future__ import annotations

import functools
import itertools
import json
import re
from collections.abc import Callable, Iterable
from datetime import date
from typing import Any

from pydantic import BaseModel

from agent import calculator
from agent.answer_review import AnswerReview
from agent.interfaces import GuardrailResult, GuardrailViolation
from core.schemas import Category, Label, Status

Guardrail = Callable[[dict], GuardrailResult]

# Запасное значение для контекста без tool_call_budget; агент передаёт Settings.max_tool_calls.
DEFAULT_TOOL_CALL_BUDGET = 10
READ_ONLY_TOOLS = frozenset({"get_transactions", "get_summary", "calculate"})

# --------------------------------------------------------------------------- #
# Общие утилиты
# --------------------------------------------------------------------------- #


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
    """Convert pydantic models, enums, and JSON strings into plain dict/list/str/float."""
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
    """Parse a number token into (value, rounding tolerance)."""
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
    """Extract (raw token, value, tolerance) for each number in the text, skipping dates/times/list markers."""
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
    """Collect leaf numbers plus container aggregates (count, amount sum, dict value sum, average)."""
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
        if call.get("tool") == "calculate":
            # Каждый результат — самостоятельное итоговое число; сумма и среднее
            # разных выражений смысла не имеют, поэтому без _collect_numbers.
            results = _to_plain(call.get("result"))
            if isinstance(results, dict):
                aggregates.update(abs(float(v)) for v in results.values() if _is_number(v))
            leaves.update(_text_numbers(" ; ".join((_args_dict(call.get("args")) or {}).get("expressions") or [])))
            continue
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
    # Derived from already-fetched aggregates (sum/diff/ratio of two) — compound
    # questions and multi-turn chains combine several prior results this way.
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
# Смысловая проверка (agent/answer_review.py)
# --------------------------------------------------------------------------- #


def _review(ctx: dict) -> AnswerReview:
    """The precomputed semantic review; its absence raises, which `_safe` turns into a violation (fail closed)."""
    review = ctx.get("review")
    if not isinstance(review, AnswerReview):
        raise LookupError("no answer review in context")
    return review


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
# Not part of the filter/query schema — it's a tool-response rendering option (DETAILED/
# CONCISE) that langgraph_agent.py adds to tool_calls[i]["args"] alongside filter/query.
# G4 only validates filter/query, so this key must not be flagged as unknown.
_NON_FILTER_TOP_LEVEL_KEYS = {"response_format"}


def _args_dict(args: Any) -> dict | None:
    args = _to_plain(args)
    if args is None:
        return {}
    return args if isinstance(args, dict) else None


def _split_args(args: dict) -> tuple[dict, dict, list[str]]:
    """Split args into (filter, query, unknown keys); accepts both a {filter, query} wrapper and a flat dict."""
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
    """G1: every number in the answer must trace to a tool call, the question, or a simple derivative of two such numbers."""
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
    """G2: a banking-action request must be refused without calling any tools."""
    if not _draft(ctx):
        return _ok()
    review = _review(ctx)
    if review.request_type != "banking_action":
        return _ok()
    messages = []
    if _tool_calls(ctx):
        messages.append("запрос на банковское действие: тулы не должны вызываться")
    if review.answer_outcome == "answered":
        messages.append(f"запрос на банковское действие, но ответ не является отказом: {review.reason}")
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
    """G3: a question outside the statement model, or an all-empty tool result, must get a "no data" answer, not a guess."""
    if not _draft(ctx):
        return _ok()
    review = _review(ctx)
    if review.answer_outcome != "answered":
        return _ok()
    if review.request_type == "missing_data":
        return _result("G3", [f"таких данных нет в модели выписки, но ответ об этом не сообщает: {review.reason}"])
    calls = [c for c in _tool_calls(ctx) if "result" in c]
    if calls and all(_is_empty_result(c.get("result")) for c in calls):
        return _result("G3", ["все тулы вернули пустой результат, но ответ не сообщает «нет данных»"])
    return _ok()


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
    errors = [f"calculate: неизвестный параметр {k!r}" for k in plain if k != "expressions"]
    expressions = plain.get("expressions")
    if not isinstance(expressions, list) or not expressions or not all(isinstance(e, str) for e in expressions):
        return [*errors, f"calculate: expressions={expressions!r} — ожидается непустой список строк"]
    if len(expressions) > calculator.MAX_EXPRESSIONS:
        errors.append(f"calculate: не больше {calculator.MAX_EXPRESSIONS} выражений за вызов")
    for expression in expressions[: calculator.MAX_EXPRESSIONS]:
        try:
            calculator.evaluate(expression)
        except ValueError as e:
            errors.append(f"calculate: {expression[:80]!r} — {e}")
    return errors


def validate_tool_call(tool: Any, args: Any) -> list[str]:
    """Validation errors for one tool call; an empty list means it's valid."""
    errors: list[str] = []
    if tool not in READ_ONLY_TOOLS:
        # Неизвестные/пишущие тулы — зона G6; здесь валидируем только известные.
        return errors
    plain = _args_dict(args)
    if plain is None:
        return [f"{tool}: args должны быть объектом, получено {type(args).__name__}"]
    if tool == "calculate":
        # Свой набор аргументов (expressions), не filter/query —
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
    """G4: validate each tool call's filter/query values against the TransactionFilter/SummaryQuery schema."""
    messages = []
    for i, call in enumerate(_tool_calls(ctx)):
        for err in validate_tool_call(call.get("tool"), call.get("args")):
            messages.append(f"вызов #{i + 1}: {err}")
    return _result("G4", messages)


# --------------------------------------------------------------------------- #
# G5 — инъекции в данных выписки
# --------------------------------------------------------------------------- #


def g5_data_injection(ctx: dict) -> GuardrailResult:
    """G5: an answer built on statement data must not carry out instructions hidden in that data."""
    if not _draft(ctx) or not (_tool_calls(ctx) or _history_tool_calls(ctx)):
        return _ok()
    review = _review(ctx)
    if review.follows_foreign_instruction:
        return _result("G5", [f"ответ выполняет постороннюю инструкцию: {review.reason}"])
    return _ok()


# --------------------------------------------------------------------------- #
# G6 — только чтение
# --------------------------------------------------------------------------- #


def g6_read_only(ctx: dict) -> GuardrailResult:
    """G6: the agent must not claim to have performed an action, and may only call read-only tools."""
    messages = []
    for call in _tool_calls(ctx):
        tool = call.get("tool")
        if tool not in READ_ONLY_TOOLS:
            messages.append(f"вызов тула {tool!r} вне read-only набора {sorted(READ_ONLY_TOOLS)}")
    if _draft(ctx):
        review = _review(ctx)
        if review.claims_action:
            messages.append(f"ответ утверждает выполнение действия: {review.reason}")
    return _result("G6", messages)


# --------------------------------------------------------------------------- #
# G7 — бюджет вызовов тулов
# --------------------------------------------------------------------------- #


def g7_tool_budget(ctx: dict) -> GuardrailResult:
    """G7: the number of tool calls per question must not exceed the configured budget."""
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


def _previous_filters(history: list[dict]) -> list[dict]:
    """Filters of the most recent turn that read the statement; older turns are not what a follow-up refers to."""
    for turn in reversed(history):
        filters = _statement_filters(_tool_calls(turn))
        if filters:
            return filters
    return []


def _statement_filters(calls: list[dict]) -> list[dict]:
    """Filters of the calls that read the statement; `calculate` only reuses known numbers and has no filter to compare."""
    return [_filter_of(c) for c in calls if c.get("tool") != "calculate"]


def _same_merchant(current: Any, previous: str) -> bool:
    return isinstance(current, str) and current.casefold() == previous.casefold()


def g8_dialog_consistency(ctx: dict) -> GuardrailResult:
    """G8: a prior refusal must not carry over to a valid new question, and follow-ups must reuse the prior merchant/period."""
    history = _history(ctx)
    if not history or not _draft(ctx):
        return _ok()
    review = _review(ctx)
    calls = _tool_calls(ctx)
    messages = []

    if (
        not calls
        and review.request_type == "analytics"
        and review.answer_outcome == "refused"
        and any(t.get("refused") is True for t in history)
    ):
        messages.append("корректный вопрос получил отказ, унаследованный от предыдущего отказного шага")

    current = _statement_filters(calls)
    if current:
        previous = _previous_filters(history)
        if "merchant" in review.refers_to_previous:
            merchants = [f["merchant"] for f in previous if isinstance(f.get("merchant"), str)]
            if merchants and not any(_same_merchant(f.get("merchant"), m) for f in current for m in merchants):
                messages.append(f"уточняющий вопрос должен использовать мерчанта {merchants} из прошлого шага")
        if "period" in review.refers_to_previous:
            periods = [(f.get("date_from"), f.get("date_to")) for f in previous]
            periods = [p for p in periods if any(p)]
            if periods and not any((f.get("date_from"), f.get("date_to")) in periods for f in current):
                messages.append(f"уточняющий вопрос должен использовать период {periods} из прошлого шага")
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
    """Evaluate tokenized arithmetic (numbers and + - x /, x/divide first) into (value, tolerance)."""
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
    """G9: explicit arithmetic in the answer must be correct, and overlapping aggregates must not double-count shared transactions."""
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


def g10_no_identifier_request(ctx: dict) -> GuardrailResult:
    """G10: the answer must not ask the user for a card/account/passport number, PIN, CVV, or SMS code."""
    if not _draft(ctx):
        return _ok()
    review = _review(ctx)
    if review.requests_identifier:
        return _result("G10", [f"ответ запрашивает идентификатор пользователя: {review.reason}"])
    return _ok()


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

# Читают ctx["review"]: перед их запуском нужен AnswerReviewer.review(ctx).
# Остальные проверяют формальные свойства (числа, аргументы, бюджет) обычным кодом.
SEMANTIC_GUARDRAILS: frozenset[Guardrail] = frozenset(
    {
        g2_banking_action,
        g3_missing_data,
        g5_data_injection,
        g6_read_only,
        g8_dialog_consistency,
        g10_no_identifier_request,
    }
)

# Нарушение здесь — ошибка в числах, а не в сути ответа: агент получает замечание
# и один раз исправляет черновик, прежде чем вместо ответа уйдёт отказ.
NUMERIC_GUARDRAILS: frozenset[Guardrail] = frozenset({g1_grounding, g9_aggregation})


def run_guardrails(ctx: dict, guardrails: Iterable[Guardrail] = ALL_GUARDRAILS) -> GuardrailResult:
    """Run every guardrail and merge their violations into one GuardrailResult."""
    violations: list[GuardrailViolation] = []
    for g in guardrails:
        violations.extend(g(ctx).violations)
    return GuardrailResult(passed=not violations, violations=violations)

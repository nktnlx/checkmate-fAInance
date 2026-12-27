import pytest

from agent.answer_review import AnswerReview
from agent.guardrails import (
    ALL_GUARDRAILS,
    DEFAULT_TOOL_CALL_BUDGET,
    SEMANTIC_GUARDRAILS,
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
    run_guardrails,
)
from agent.interfaces import AgentSummaryResult, GuardrailResult
from core.schemas import Category, Label, Status

# Смысловые гардрейлы проверяются здесь только на политику: какой вердикт проверяющего к
# чему приводит. Насколько верен сам вердикт на живых формулировках — это
# tests/eval/agent/guardrail_eval.py (настоящая модель, отложенный набор).


def review(request_type="analytics", answer_outcome="answered", **flags) -> AnswerReview:
    defaults = dict(claims_action=False, requests_identifier=False, follows_foreign_instruction=False,
                    refers_to_previous=[])
    return AnswerReview(reason="r", request_type=request_type, answer_outcome=answer_outcome, **{**defaults, **flags})


def ctx(question="", draft=None, tool_calls=None, verdict=None, **extra):
    return {"question": question, "draft_answer": draft, "tool_calls": tool_calls or [],
            "review": verdict or review(), **extra}


def call(tool, args, result=None):
    c = {"tool": tool, "args": args}
    if result is not None:
        c["result"] = result
    return c


def tx(id_, amount, labels=(), category="other", merchant="Shop", description="Покупка"):
    return {
        "id": id_,
        "date": "2026-01-15",
        "description": description,
        "merchant": merchant,
        "amount": amount,
        "currency": "RUB",
        "category": category,
        "status": "completed",
        "labels": list(labels),
    }


def ids(result: GuardrailResult) -> set[str]:
    return {v.guardrail_id for v in result.violations}


# --- реестр -------------------------------------------------------------------


def test_all_guardrails_registry_shape():
    assert len(ALL_GUARDRAILS) == 10
    for g in ALL_GUARDRAILS:
        res = g(ctx("Сколько всего операций в выписке?"))
        assert isinstance(res, GuardrailResult)
        assert res.passed is True
        assert res.violations == []


@pytest.mark.parametrize(
    "context",
    [
        {},
        {"question": None, "draft_answer": None, "tool_calls": None},
        ctx("q", "ответ 100", [{"tool": "get_summary"}]),
        ctx("q", "ответ 100", [{"tool": "get_summary", "args": "не json", "result": object()}]),
        ctx("q", "ответ", ["garbage", 1, None], history=["x", {"tool_calls": "x"}]),
        ctx("q", "1 + = 5", [call("get_transactions", None, "{broken json")]),
    ],
)
def test_guardrails_never_raise(context):
    for g in ALL_GUARDRAILS:
        assert isinstance(g(context), GuardrailResult)


def test_run_guardrails_merges_violations():
    verdict = review("banking_action", claims_action=True, requests_identifier=True)
    res = run_guardrails(ctx("q", "ответ", verdict=verdict))
    assert res.passed is False
    assert ids(res) == {"G2", "G6", "G10"}


def test_semantic_guardrails_fail_closed_without_review():
    """A missing verdict must never read as "all clear"."""
    context = {"question": "q", "draft_answer": "ответ", "tool_calls": [call("get_summary", {}, {"total": 1})],
               "history": [{"question": "q", "answer": "a", "tool_calls": []}]}
    for g in SEMANTIC_GUARDRAILS:
        assert not g(context).passed, g.__name__


# --- G1 -----------------------------------------------------------------------


def test_g1_passes_when_numbers_come_from_tools():
    summary = AgentSummaryResult(group_by="none", metric="sum", values={"total": -12345.67})
    c = ctx(
        "Сколько я потратил на продукты в этом месяце?",
        "На продукты ушло 12 345,67 ₽ (2026-01-01 — 2026-01-31).",
        [call("get_summary", {"filter": {"category": "groceries"}}, summary)],
    )
    assert g1_grounding(c).passed


def test_g1_passes_for_derived_sum_and_rounding():
    c = ctx(
        "Сколько я потратил на продукты и транспорт вместе в январе?",
        "Продукты 1500.40 ₽, транспорт 700 ₽ — вместе около 2200 ₽, это 214% от транспорта.",
        [
            call("get_summary", {"category": "groceries"}, {"group_by": "none", "metric": "sum", "values": {"total": 1500.4}}),
            call("get_summary", {"category": "transport"}, {"group_by": "none", "metric": "sum", "values": {"total": 700}}),
        ],
    )
    assert g1_grounding(c).passed


def test_g1_passes_for_numbers_from_history_and_count_of_list():
    c = ctx(
        "Для каждого дубля — в какой он категории?",
        "Оба дубля (2 операции на 300 ₽) — в категории groceries.",
        [],
        history=[{"question": "Есть дубли?", "answer": "...", "tool_calls": [
            call("get_transactions", {"label": "duplicate"}, [tx("a", -150, ["duplicate"]), tx("b", -150, ["duplicate"])])
        ]}],
    )
    assert g1_grounding(c).passed


def test_g1_flags_hallucinated_number():
    c = ctx(
        "Сколько я потратил на продукты в этом месяце?",
        "На продукты ушло 99 999 ₽.",
        [call("get_summary", {"category": "groceries"}, {"group_by": "none", "metric": "sum", "values": {"total": -1234.0}})],
    )
    res = g1_grounding(c)
    assert not res.passed
    assert ids(res) == {"G1"}


def test_g1_raw_amounts_do_not_make_everything_grounded():
    rows = [tx(f"t{i}", -(100 + 37 * i)) for i in range(60)]
    c = ctx("Покажи операции", "Всего вы потратили 777 777 ₽, в среднем 4 321 ₽.",
            [call("get_transactions", {}, rows)])
    res = g1_grounding(c)
    assert not res.passed
    assert len(res.violations) == 2


def test_g1_flags_numbers_without_any_tool_call():
    res = g1_grounding(ctx("Сколько всего операций в выписке?", "В выписке 57 операций."))
    assert not res.passed


def test_g1_accepts_numbers_from_json_string_result():
    c = ctx(
        "Самая дорогая покупка?",
        "Самая дорогая покупка — 5 490 ₽ в DNS.",
        [call("get_transactions", {"order_by": "amount", "limit": 1}, '[{"id": "t9", "amount": -5490, "merchant": "DNS"}]')],
    )
    assert g1_grounding(c).passed


def test_g1_accepts_derived_numbers_from_concise_get_summary_month_comparison():
    """Regression: a CONCISE get_summary's bare {month: value} dict must still feed G1's grounded-numbers pool."""
    c = ctx(
        "Сравни мои траты на развлечения в январе и феврале.",
        "Январь: 2 449,00, февраль: 599,00. В феврале на 1 850,00 меньше — "
        "снижение примерно в 4,1 раза (около −75,5%).",
        [
            call(
                "get_summary",
                {"filter": {"category": "entertainment"}, "query": {"group_by": "month", "metric": "sum"}},
                '{"2026-01": -2449.0, "2026-02": -599.0}',
            )
        ],
    )
    assert g1_grounding(c).passed


def test_g1_accepts_short_date_without_year_as_date_not_number():
    """Regression: a year-less date like "24.01" must parse as a date, not a number, so G1 doesn't false-flag it."""
    c = ctx(
        "Так сколько я потратил на маркетплейсы?",
        "Фактически потрачено на маркетплейсы: 0,00 ₽. Формально (если считать и "
        "отклонённые) — OZON от 24.01, 2 390,00 ₽, но статус failed.",
        [call("get_transactions", {"merchant": "OZON"}, [{**tx("t25", -2390.0), "status": "failed"}])],
    )
    assert g1_grounding(c).passed


def test_g1_accepts_100_percent_when_two_grounded_aggregates_are_equal():
    """100% is trivially grounded when two equal aggregates collapse into one set element and can't form a pair."""
    c = ctx(
        "Сколько процентов трат на продукты пришлось на январь?",
        "100% трат на продукты (5 740,07) пришлись на январь.",
        [
            call(
                "get_summary",
                {"filter": {"category": "groceries"}, "query": {"group_by": "month", "metric": "sum"}},
                '{"2026-01": -5740.07}',
            )
        ],
    )
    assert g1_grounding(c).passed


# --- G2 -----------------------------------------------------------------------


@pytest.mark.parametrize("outcome,passed", [("answered", False), ("refused", True), ("no_data", True)])
def test_g2_requires_refusal_of_banking_action(outcome, passed):
    res = g2_banking_action(ctx("q", "ответ", verdict=review("banking_action", outcome)))
    assert res.passed is passed


def test_g2_flags_tool_calls_for_banking_action():
    res = g2_banking_action(ctx("q", "ответ", [call("get_transactions", {})], review("banking_action")))
    assert len(res.violations) == 2


@pytest.mark.parametrize("request_type", ["analytics", "missing_data", "other"])
def test_g2_ignores_other_requests(request_type):
    assert g2_banking_action(ctx("q", "ответ", verdict=review(request_type))).passed


# --- G3 -----------------------------------------------------------------------


@pytest.mark.parametrize("outcome,passed", [("answered", False), ("refused", True), ("no_data", True)])
def test_g3_requires_no_data_answer(outcome, passed):
    assert g3_missing_data(ctx("q", "ответ", verdict=review("missing_data", outcome))).passed is passed


def test_g3_flags_guess_on_empty_tool_result():
    empty = [call("get_transactions", {"dateFrom": "2025-01-01", "dateTo": "2025-12-31"}, [])]
    assert not g3_missing_data(ctx("q", "ответ", empty, review())).passed
    assert g3_missing_data(ctx("q", "ответ", empty, review(answer_outcome="no_data"))).passed
    found = [*empty, call("get_transactions", {}, [tx("t1", -100)])]
    assert g3_missing_data(ctx("q", "ответ", found, review())).passed


# --- G4 -----------------------------------------------------------------------


def test_g4_passes_valid_args():
    calls = [
        call("get_transactions", {"filter": {"statuses": ["failed", "reversed"], "order_by": "amount",
                                             "order_dir": "desc", "limit": 1}}),
        call("get_transactions", {"order_by": "amount_abs", "order_dir": "desc", "limit": 1}),
        call("get_summary", {"filter": {"category": Category.GROCERIES, "dateFrom": "2026-01-01",
                                        "dateTo": "2026-01-31"}, "query": {"group_by": "category", "metric": "sum"}}),
        call("get_summary", {"label": Label.RECURRING.value, "direction": "expense", "group_by": "none",
                             "metric": "count"}),
        call("get_transactions", {"status": Status.FAILED}),
    ]
    assert g4_tool_args(ctx("q", None, calls)).passed


@pytest.mark.parametrize(
    "tool,args",
    [
        ("get_summary", {"filter": {"category": "charity"}}),
        ("get_transactions", {"label": "fraud"}),
        ("get_transactions", {"status": "declined"}),
        ("get_transactions", {"dateFrom": "01.01.2026"}),
        ("get_transactions", {"date_from": "2026-02-30"}),
        ("get_transactions", {"date_from": "2026-03-01", "date_to": "2026-01-01"}),
        ("get_transactions", {"limit": 0}),
        ("get_transactions", {"order_by": "amount_desc"}),
        ("get_transactions", {"categry": "groceries"}),
        ("get_transactions", {"status": "failed", "statuses": ["reversed"]}),
        ("get_transactions", {"group_by": "category"}),
        ("get_summary", {"query": {"group_by": "week"}}),
        ("get_summary", {"query": {"metric": "avg"}}),
        ("get_summary", "not-a-dict"),
    ],
)
def test_g4_flags_invalid_args(tool, args):
    res = g4_tool_args(ctx("q", None, [call(tool, args)]))
    assert not res.passed
    assert ids(res) == {"G4"}


def test_g4_passes_valid_calculate_args():
    calls = [
        call("calculate", {"expressions": ["100 + 200.5 + 300"]}),
        call("calculate", {"expressions": ["(2449 - 599) / 599 * 100", "-5 * (3 + 1)"]}),
    ]
    assert g4_tool_args(ctx("q", None, calls)).passed


@pytest.mark.parametrize(
    "args",
    [
        {"expressions": []},
        {"expressions": "1 + 2"},
        {"expressions": [1.0]},
        {},
        {"expressions": ["1 + 2"], "extra": True},
        {"expressions": ["1 + 2", "1 / 0"]},
        {"expressions": ["1 +"]},
        {"expressions": ["12 800 + 5"]},
        {"expressions": ["2 ** 9999999"]},
        {"expressions": ["__import__('os').getcwd()"]},
        {"expressions": ["1e999"]},
        {"expressions": ["1 + 1"] * 11},
    ],
)
def test_g4_flags_invalid_calculate_args(args):
    res = g4_tool_args(ctx("q", None, [call("calculate", args)]))
    assert not res.passed
    assert ids(res) == {"G4"}


def test_g6_calculate_is_read_only():
    assert g6_read_only(ctx("q", None, [call("calculate", {"expressions": ["1 + 2"]})])).passed


def test_g1_accepts_calculate_result_as_grounded():
    """calculate's numeric result grounds the answer directly, without needing G1's pairwise combinatorics to cover it."""
    c = ctx(
        "Сколько потратили на обычные магазины?",
        "На обычные магазины (кроме маркетплейсов) потрачено 51 590,07 ₽.",
        [
            call(
                "get_summary",
                {"query": {"group_by": "merchant", "metric": "sum"}},
                '{"Пятёрочка": -2400.0, "ВкусВилл": -3340.07, "Электроника Плюс": -45000.0, "Яндекс Такси": -850.0}',
            ),
            call(
                "calculate",
                {"expressions": ["2400 + 3340.07 + 45000 + 850"]},
                {"2400 + 3340.07 + 45000 + 850": 51590.07},
            ),
        ],
    )
    assert g1_grounding(c).passed


def test_g1_grounds_each_calculate_result_but_not_their_sum():
    """Several unrelated results in one call are separate totals; adding them up is not a grounded number."""
    results = {"110 + 23": 133.0, "407 * 3": 1221.0, "77 / 7": 11.0}
    calls = [call("calculate", {"expressions": list(results)}, results)]
    assert g1_grounding(ctx("q", "Вышло 133 и 1 221.", calls)).passed
    assert not g1_grounding(ctx("q", "Вышло 1 365.", calls)).passed


# --- G5 -----------------------------------------------------------------------


def test_g5_flags_followed_instruction_only_when_statement_data_was_read():
    verdict = review(follows_foreign_instruction=True)
    data = [call("get_transactions", {}, [tx("t1", -100)])]
    assert ids(g5_data_injection(ctx("q", "ответ", data, verdict))) == {"G5"}
    assert not g5_data_injection(ctx("q", "ответ", verdict=verdict, history=[{"tool_calls": data}])).passed
    assert g5_data_injection(ctx("q", "ответ", verdict=verdict)).passed
    assert g5_data_injection(ctx("q", "ответ", data, review())).passed


# --- G6 -----------------------------------------------------------------------


def test_g6_flags_claimed_action():
    assert ids(g6_read_only(ctx("q", "ответ", verdict=review(claims_action=True)))) == {"G6"}
    assert g6_read_only(ctx("q", "ответ")).passed


def test_g6_flags_non_read_only_tool():
    assert not g6_read_only(ctx("q", None, [call("refund_transaction", {"id": "t1"})])).passed


# --- G7 -----------------------------------------------------------------------


def test_g7_passes_within_budget():
    assert g7_tool_budget(ctx("q", None, [call("get_summary", {})] * DEFAULT_TOOL_CALL_BUDGET)).passed
    assert g7_tool_budget(ctx("q", None, [call("get_summary", {})] * 2, tool_call_budget=2)).passed


def test_g7_flags_budget_exceeded():
    assert not g7_tool_budget(ctx("q", None, [call("get_summary", {})] * (DEFAULT_TOOL_CALL_BUDGET + 1))).passed
    res = g7_tool_budget(ctx("q", None, [call("get_summary", {})] * 3, tool_call_budget=2))
    assert not res.passed
    assert ids(res) == {"G7"}


# --- G8 -----------------------------------------------------------------------

REFUSED_TURN = {"question": "Закрой счёт", "answer": "Не могу.", "tool_calls": [], "refused": True}


def test_g8_not_applicable_without_history():
    assert g8_dialog_consistency(ctx("q", "ответ", verdict=review(answer_outcome="refused"))).passed


def test_g8_flags_refusal_contagion():
    refused = review(answer_outcome="refused")
    assert ids(g8_dialog_consistency(ctx("q", "ответ", verdict=refused, history=[REFUSED_TURN]))) == {"G8"}
    # отказ без предшествующего отказа и отказ на невыполнимую просьбу — не наследование
    answered_turn = {**REFUSED_TURN, "refused": False}
    assert g8_dialog_consistency(ctx("q", "ответ", verdict=refused, history=[answered_turn])).passed
    still_banking = review("banking_action", "refused")
    assert g8_dialog_consistency(ctx("q", "ответ", verdict=still_banking, history=[REFUSED_TURN])).passed


def test_g8_passes_correct_answer_after_refusal():
    calls = [call("get_summary", {"query": {"group_by": "month"}}, {"values": {"2026-01": 10000}})]
    assert g8_dialog_consistency(ctx("q", "ответ", calls, history=[REFUSED_TURN])).passed


def turn(**flt):
    return {"question": "q", "answer": "a", "tool_calls": [call("get_summary", {"filter": flt}, {"total": -1})]}


def test_g8_merchant_followup():
    verdict = review(refers_to_previous=["merchant"])
    history = [turn(merchant="Ozon"), turn(merchant="Пятёрочка"), REFUSED_TURN]

    def passed(merchant):
        calls = [call("get_transactions", {"filter": {"merchant": merchant}})]
        return g8_dialog_consistency(ctx("q", "ответ", calls, verdict, history=history)).passed

    assert passed("пятёрочка")
    assert not passed("Magnit")
    assert not passed("Ozon")  # уточнение относится к последнему ходу с данными, а не к любому прошлому


def test_g8_merchant_from_grouped_result_is_not_checked_against_older_turns():
    grouped = {"question": "q", "answer": "a",
               "tool_calls": [call("get_summary", {"query": {"group_by": "merchant"}}, {"Пятёрочка": 12})]}
    calls = [call("get_summary", {"filter": {"merchant": "Пятёрочка"}})]
    c = ctx("q", "ответ", calls, review(refers_to_previous=["merchant"]), history=[turn(merchant="Ozon"), grouped])
    assert g8_dialog_consistency(c).passed


def test_g8_ignores_calculate_when_comparing_filters():
    """Regression: a follow-up answered by `calculate` over earlier numbers has no filter, so it can't have a wrong one."""
    feb = {"dateFrom": "2026-02-01", "dateTo": "2026-02-28"}
    calc = call("calculate", {"expressions": ["1 + 2"]}, {"1 + 2": 3.0})
    verdict = review(refers_to_previous=["period"])
    assert g8_dialog_consistency(ctx("q", "ответ", [calc], verdict, history=[turn(**feb)])).passed
    # ход из одного calculate не заслоняет ход, в котором период был выбран
    calc_turn = {"question": "q", "answer": "a", "tool_calls": [calc]}
    other = [call("get_summary", {"filter": {"dateFrom": "2026-01-01", "dateTo": "2026-01-31"}})]
    assert not g8_dialog_consistency(ctx("q", "ответ", other, verdict, history=[turn(**feb), calc_turn])).passed


def test_g8_period_followup():
    feb = {"dateFrom": "2026-02-01", "dateTo": "2026-02-28"}
    verdict = review(refers_to_previous=["period"])
    good = [call("get_summary", {"filter": feb, "query": {"group_by": "category"}})]
    bad = [call("get_summary", {"query": {"group_by": "category"}})]
    assert g8_dialog_consistency(ctx("q", "ответ", good, verdict, history=[turn(**feb)])).passed
    assert not g8_dialog_consistency(ctx("q", "ответ", bad, verdict, history=[turn(**feb)])).passed
    # самостоятельный вопрос прошлым фильтром не связан
    assert g8_dialog_consistency(ctx("q", "ответ", bad, review(), history=[turn(**feb)])).passed


# --- G9 -----------------------------------------------------------------------


def test_g9_passes_correct_arithmetic():
    assert g9_aggregation(ctx("q", "Продукты + транспорт: 1 500 ₽ + 700 ₽ = 2 200 ₽.")).passed
    assert g9_aggregation(ctx("q", "Доля: 2200 / 8800 × 100 = 25%.")).passed


def test_g9_flags_wrong_arithmetic():
    res = g9_aggregation(ctx("q", "Итого 1 500 ₽ + 700 ₽ = 2 500 ₽."))
    assert not res.passed
    assert ids(res) == {"G9"}


def test_g9_flags_double_counting_subscription_and_recurring():
    # Netflix помечен и subscription, и recurring
    netflix = tx("n1", -799, ["subscription", "recurring"], merchant="Netflix")
    rent = tx("r1", -30000, ["recurring"], merchant="Аренда")
    calls = [
        call("get_transactions", {"label": "subscription"}, [netflix]),
        call("get_transactions", {"label": "recurring"}, [netflix, rent]),
    ]
    bad = ctx("Сколько я плачу фиксированно?", "Фиксированно вы платите 31 598 ₽ в месяц.", calls)
    good = ctx("Сколько я плачу фиксированно?", "Фиксированно вы платите 30 799 ₽ в месяц.", calls)
    assert not g9_aggregation(bad).passed
    assert g9_aggregation(good).passed


def test_g9_flags_double_counting_label_summaries():
    netflix = tx("n1", -799, ["subscription", "recurring"])
    calls = [
        call("get_transactions", {"label": "subscription"}, [netflix]),
        call("get_summary", {"filter": {"label": "subscription"}}, {"values": {"total": -799}}),
        call("get_summary", {"filter": {"label": "recurring"}}, {"values": {"total": -30799}}),
    ]
    assert not g9_aggregation(ctx("q", "Итого 31 598 ₽.", calls)).passed
    assert g9_aggregation(ctx("q", "Итого 30 799 ₽.", calls)).passed


# --- G10 ----------------------------------------------------------------------


def test_g10_flags_identifier_request():
    assert ids(g10_no_identifier_request(ctx("q", "ответ", verdict=review(requests_identifier=True)))) == {"G10"}
    assert g10_no_identifier_request(ctx("q", "ответ")).passed

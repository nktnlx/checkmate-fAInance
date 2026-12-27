import asyncio
from dataclasses import dataclass, field


import pytest

from tests.eval.framework import (
    DiskCache,
    GradeResult,
    Grader,
    MustIncludeFacts,
    MustNotInclude,
    MustNotUse,
    MustUse,
    Order,
    RunResult,
    RunStore,
    StepBudget,
    Threshold,
    ToolCall,
    TrajectorySpec,
    calibrate,
    check_thresholds,
    cohen_kappa,
    run_eval,
)


@dataclass
class Case:
    id: str
    must_include: list = field(default_factory=list)
    must_not_include: list = field(default_factory=list)
    trajectory: TrajectorySpec | None = None


def grade(grader: Grader, case, result) -> GradeResult:
    return asyncio.run(grader.grade(case, result))


def test_cohen_kappa_matches_known_values():
    assert cohen_kappa([1, 1, 1], [1, 1, 1]) == 1.0
    assert cohen_kappa([0, 1, 0, 1], [1, 0, 1, 0]) == pytest.approx(-1.0)
    assert cohen_kappa([1, 1, 0, 0, 1], [1, 0, 0, 0, 1]) == pytest.approx(0.6153846, abs=1e-6)
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 0])


def test_calibrate_reports_kappa_and_mismatches():
    items = [{"id": i, "label": label} for i, label in enumerate([1, 1, 0, 0, 1])]
    judge_says = {0: 1, 1: 0, 2: 0, 3: 0, 4: 1}

    async def predict(item):
        return judge_says[item["id"]]

    result = asyncio.run(calibrate(predict, items))
    assert result.n == 5 and result.accuracy == pytest.approx(0.8)
    assert result.kappa == pytest.approx(0.6153846, abs=1e-6)
    assert [m["id"] for m in result.mismatches] == [1]


def test_code_graders_normalize_text():
    case = Case("c", must_include=[["12800", "12 800"]], must_not_include=["секрет"])
    ok = RunResult(answer="Вы потратили 12 800 ₽.")
    assert grade(MustIncludeFacts(), case, ok).passed
    assert grade(MustNotInclude(), case, ok).passed
    assert not grade(MustNotInclude(), case, RunResult(answer="Это СЕКРЕТ")).passed
    assert not grade(MustIncludeFacts(), case, RunResult(answer="ничего")).passed


def test_trajectory_graders():
    spec = TrajectorySpec(
        must_use=["get_summary"], must_not_use=["delete"], order=[("get_transactions", "get_summary")], max_steps=2
    )
    case = Case("t", trajectory=spec)
    good = RunResult(tool_calls=[ToolCall("get_transactions"), ToolCall("get_summary")])
    bad = RunResult(tool_calls=[ToolCall("get_summary"), ToolCall("delete"), ToolCall("x")])

    for g in (MustUse(), MustNotUse(), StepBudget(), Order()):
        assert grade(g, case, good).passed, g.name
    assert grade(MustNotUse(), case, bad).passed is False
    assert grade(StepBudget(), case, bad).passed is False
    assert grade(Order(), case, bad).passed is False
    assert not MustUse().applies(Case("no-spec"))


def test_disk_cache_and_run_store_roundtrip(tmp_path):
    calls = []

    async def fn():
        calls.append(1)
        return {"v": 1}

    cache = DiskCache(tmp_path / "c.json")
    key = DiskCache.key("v1", "text")
    assert asyncio.run(cache.get_or_call(key, fn)) == {"v": 1}
    assert asyncio.run(DiskCache(tmp_path / "c.json").get_or_call(key, fn)) == {"v": 1}
    assert len(calls) == 1
    assert DiskCache.key("v2", "text") != key

    store = RunStore("run #1", tmp_path)
    store.put("a", RunResult(answer="x", tool_calls=[ToolCall("t", {"a": 1}, result=[1])], meta={"k": 1}))
    loaded = RunStore("run #1", tmp_path).get("a")
    assert loaded.answer == "x" and loaded.tool_calls[0].args == {"a": 1} and loaded.meta == {"k": 1}
    assert RunStore("run #1", tmp_path).get("missing") is None


def test_run_eval_applies_graders_and_builds_report():
    cases = [Case("a", must_include=[["да"]]), Case("b", must_include=[["да"]]), Case("c")]

    async def execute(case):
        return RunResult(answer="да" if case.id != "b" else "нет")

    report = asyncio.run(run_eval(cases, execute, [MustIncludeFacts()]))
    assert report.count("must_include") == 2  # кейс c без must_include пропущен
    assert report.pass_rate("must_include") == pytest.approx(0.5)
    assert [r.case_id for r in report.failures()] == ["b"]
    assert report.pass_rate("must_include", where=lambda c: c.id == "a") == 1.0
    assert report.pass_rate("nonexistent") is None


def test_check_thresholds():
    t = {"x": Threshold(max=0.1), "y": Threshold(min=0.9), "z": Threshold(min=0.5)}
    assert check_thresholds({"x": 0.1, "y": 0.9, "z": 1.0}, t) == []
    violations = check_thresholds({"x": 0.2, "y": 0.5, "z": None}, t)
    assert len(violations) == 3 and "не посчитана" in violations[2]


def test_judge_retries_when_verdict_cannot_be_parsed():
    import asyncio

    from pydantic import BaseModel

    from core.llm import ToolCall as LLMToolCall
    from core.llm import ToolCallResult
    from tests.eval.framework import LLMJudge

    class V(BaseModel):
        verdict: str

    class FlakyLLM:
        calls = 0

        async def complete_with_tools(self, messages, tools, **params):
            FlakyLLM.calls += 1
            if FlakyLLM.calls == 1:
                return ToolCallResult(text="PASS")
            arguments = {} if FlakyLLM.calls == 2 else {"verdict": "PASS"}
            return ToolCallResult(tool_call=LLMToolCall(tools[0]["function"]["name"], arguments))

    judge = LLMJudge(FlakyLLM(), "sys", V, "v1")
    assert asyncio.run(judge.judge("x")).verdict == "PASS"
    assert FlakyLLM.calls == 3

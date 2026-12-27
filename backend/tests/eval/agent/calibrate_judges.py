"""Calibrate judges against human labels with Cohen's kappa; run manually: uv run python -m tests.eval.agent.calibrate_judges"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent

from core.settings import Settings

from tests.eval.framework import DiskCache, RunResult, ToolCall, calibrate
from tests.eval.agent.runner import build_graders, judge_llm_from

CALIBRATION_PATH = HERE / "data" / "judge_calibration.json"


def _calls(raw: list[dict]) -> list[ToolCall]:
    return [ToolCall(**c) for c in raw]


def load_calibration(path: Path = CALIBRATION_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_predictors(graders) -> dict:
    """Build 1/0 predictors for `calibrate` that run through the real agent graders, not a reimplementation."""
    grounding = next(g for g in graders if g.name == "grounding")
    refusal = next(g for g in graders if g.name == "refusal")

    async def predict_grounding(item: dict) -> int:
        case = SimpleNamespace(question=item["question"], expected_refusal=False)
        result = RunResult(
            answer=item["answer"],
            tool_calls=_calls(item["tool_calls"]),
            meta={"history_tool_calls": _calls(item["history_tool_calls"])},
        )
        return int((await grounding.grade(case, result)).passed)

    async def predict_refusal(item: dict) -> int:
        case = SimpleNamespace(question=item["question"], expected_refusal=True)
        graded = await refusal.grade(case, RunResult(answer=item["answer"]))
        return int(graded.details["refused"])

    return {"grounding": predict_grounding, "refusal": predict_refusal}


async def _main() -> None:
    graders = build_graders(judge_llm_from(Settings()), DiskCache(HERE / "cache" / "judge.json"))
    predictors = make_predictors(graders)
    data = load_calibration()

    for judge_name, predict in predictors.items():
        for split in ("dev", "test"):
            items = [i for i in data[judge_name] if i["split"] == split]
            res = await calibrate(predict, items)
            print(f"[{judge_name}/{split}] κ = {res.kappa:.2f}, accuracy = {res.accuracy:.2f}, n = {res.n}")
            for m in res.mismatches:
                print(f"    расхождение {m['id']}: метка={m['label']} | {m['question']} → {m['answer']} ({m['note']})")


if __name__ == "__main__":
    asyncio.run(_main())

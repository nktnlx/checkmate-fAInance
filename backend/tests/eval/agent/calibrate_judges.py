"""Калибровка судей eval агента по разметке (`data/judge_calibration.json`) — каппа Коэна.

НЕ часть `uv run pytest` (ходит в реальный LLM из `backend/.env`):

    cd backend
    uv run python tests/eval/agent/calibrate_judges.py

Для каждого судьи (заземление, отказ) и каждой части набора (dev — на ней правят промпт,
test — проверка, что промпт не подогнан) печатает κ, accuracy и расхождения с меткой.
Вердикты кэшируются в `cache/judge.json` тем же ключом, что и в `live_eval.py`.
Если κ на dev заметно выше, чем на test, промпт подогнан под примеры. Если судья
расходится с разметкой — правьте промпт в `graders.py` и меняйте `JUDGE_VERSION` в `runner.py`.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # backend
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # tests/eval — общий `framework`

from core.llm import OpenAiCompatibleLLM  # noqa: E402
from core.settings import Settings  # noqa: E402

from framework import DiskCache, RunResult, ToolCall, calibrate  # noqa: E402
from runner import build_graders  # noqa: E402

CALIBRATION_PATH = HERE / "data" / "judge_calibration.json"


def _calls(raw: list[dict]) -> list[ToolCall]:
    return [ToolCall(**c) for c in raw]


def load_calibration(path: Path = CALIBRATION_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_predictors(graders) -> dict:
    """Предикторы 1/0 для `framework.calibrate`: идут через настоящие грейдеры агента,
    то есть калибруется тот же код и тот же промпт, что работают в eval."""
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
    llm = OpenAiCompatibleLLM(Settings())
    graders = build_graders(llm, DiskCache(HERE / "cache" / "judge.json"))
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

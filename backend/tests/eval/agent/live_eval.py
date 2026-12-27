"""Live agent eval against a real LLM provider; run manually or in CI: uv run python -m tests.eval.agent.live_eval [--check]"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

from agent.langgraph_agent import LangGraphAgent
from core.llm import OpenAiCompatibleLLM
from core.prompts import PromptReader
from core.settings import Settings

from tests.eval.framework import DiskCache, RunStore, check_thresholds
from tests.eval.agent.mock_tools import FixtureTools, RecordingTools
from tests.eval.agent.runner import THRESHOLDS, agent_metrics, build_graders, judge_llm_from, load_dataset, run_agent_eval


async def _main(check: bool) -> int:
    settings = Settings()  # требует реального backend/.env (llm_base_url/llm_api_key/llm_model)
    llm = OpenAiCompatibleLLM(settings)
    tools = RecordingTools(FixtureTools())
    agent = LangGraphAgent(tools=tools, llm=llm, settings=settings, prompt_reader=PromptReader())

    graders = build_graders(judge_llm_from(settings), DiskCache(HERE / "cache" / "judge.json"))
    # runs/agent.json caches agent answers, cache/judge.json caches judge verdicts, so a rerun without
    # changes costs no model calls; bump JUDGE_VERSION to re-judge, or delete runs/agent.json to re-run the agent.
    store = RunStore("agent", HERE / "runs")
    items = load_dataset()

    report = await run_agent_eval(agent, tools, graders, items, store)
    metrics = agent_metrics(report)

    output = {"metrics": metrics, "grader_pass_rates": report.summary(), "failures": [
        {"case": r.case_id, "grader": r.grader, "reason": r.reason, "details": r.details,
         "question": report.cases[r.case_id].question, "answer": report.results[r.case_id].answer}
        for r in report.failures()
    ]}
    print(json.dumps(output, ensure_ascii=False, indent=2))
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / "agent_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )

    violations = check_thresholds(metrics, THRESHOLDS)
    for v in violations:
        print(f"РЕГРЕССИЯ: {v}", file=sys.stderr)
    return 1 if (check and violations) else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="выйти с кодом 1, если метрики вне порогов")
    sys.exit(asyncio.run(_main(parser.parse_args().check)))

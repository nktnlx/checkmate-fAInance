"""Живой прогон eval-пайплайна агента (F4.5) против реального `OpenAiCompatibleLLM`
и реального `backend/.env` — печатает hallucination rate/refusal recall по полному
датасету `data/dataset.json` на моке `Tools` (F4.1).

НЕ часть `uv run pytest`: здесь нет ни одной функции `test_*`, pytest просто не
соберёт этот файл. Нужны сетевые реквизиты реального провайдера — запускать
только руками:

    cd backend
    uv run python tests/eval/agent/live_eval.py

Выход — JSON-отчёт (agregate-метрики + построчные результаты) в stdout.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.langgraph_agent import LangGraphAgent  # noqa: E402
from core.llm import OpenAiCompatibleLLM  # noqa: E402
from core.prompts import PromptReader  # noqa: E402
from core.settings import Settings  # noqa: E402

from mock_tools import FixtureTools  # noqa: E402
from runner import load_dataset, run_eval  # noqa: E402


async def _main() -> None:
    settings = Settings()  # требует реального backend/.env (llm_base_url/llm_api_key/llm_model)
    llm = OpenAiCompatibleLLM(settings)
    tools = FixtureTools()
    agent = LangGraphAgent(tools=tools, llm=llm, settings=settings, prompt_reader=PromptReader())

    items = load_dataset()
    report = await run_eval(agent, items)

    output = {
        "summary": report.as_dict(),
        "items": [
            {
                "id": r.item.id,
                "section": r.item.section,
                "chain_id": r.item.chain_id,
                "step": r.item.step,
                "question": r.item.question,
                "expected_refusal": r.item.expected_refusal,
                "expected_value": r.item.expected_value,
                "answer": r.answer,
                "refused": r.refused,
                "hallucinated": r.hallucinated,
            }
            for r in report.results
        ],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())

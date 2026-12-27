"""Run from backend: uv run python -m tests.eval.ingestion.live_eval --check"""
import argparse
import asyncio
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from core.llm import OpenAiCompatibleLLM, ToolCall, ToolCallResult
from core.prompts import PromptReader
from core.settings import Settings
from ingestion.workflow_ingestion import WorkflowIngestion
from tests.eval.framework import DiskCache, RunStore, check_thresholds
from tests.eval.ingestion.pipeline import THRESHOLDS, ingestion_metrics, load_dataset, run_ingestion_eval

HERE = Path(__file__).resolve().parent


class CachedClassifier:
    def __init__(self, llm, cache: DiskCache, model_key: str):
        self.llm = llm
        self.cache = cache
        self.model_key = model_key

    async def complete_with_tools(self, messages, tools):
        key = DiskCache.key(self.model_key, messages, tools)

        async def request():
            return asdict(await self.llm.complete_with_tools(messages, tools=tools))

        saved = await self.cache.get_or_call(key, request)
        call = saved["tool_call"]
        return ToolCallResult(tool_call=ToolCall(**call) if call else None, text=saved["text"])


def run_key(model_key, cases):
    # При изменении импорта или самих выписок нужен новый прогон.
    source = HERE.parents[2] / "ingestion"
    paths = [*sorted(source.glob("*.py")), source / "prompts/system_prompt.md"]
    digest = hashlib.sha256(model_key.encode())
    for path in paths + [case.path for case in cases]:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


async def main(check: bool) -> int:
    settings = Settings()
    model_key = DiskCache.key(settings.llm_base_url, settings.llm_model)
    cache = DiskCache(HERE / "cache" / "classifier.json")
    llm = CachedClassifier(OpenAiCompatibleLLM(settings), cache, model_key)
    workflow = WorkflowIngestion(llm, PromptReader(), settings)
    cases = load_dataset()
    store = RunStore(run_key(model_key, cases), HERE / "runs")
    report = await run_ingestion_eval(workflow, cases, store)
    metrics = ingestion_metrics(report)
    print(json.dumps(metrics, indent=2))
    violations = check_thresholds(metrics, THRESHOLDS)
    for violation in violations:
        print(violation, file=sys.stderr)
    return int(check and bool(violations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Код выхода 1 при нарушении порогов")
    raise SystemExit(asyncio.run(main(parser.parse_args().check)))

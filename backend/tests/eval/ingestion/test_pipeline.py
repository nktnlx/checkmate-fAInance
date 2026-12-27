import asyncio
from pathlib import Path

import pytest

from tests.eval.framework import DiskCache, RunResult, RunStore
from tests.eval.ingestion.live_eval import CachedClassifier
from tests.eval.ingestion.pipeline import Case, ingestion_metrics, run_ingestion_eval
from core.llm import ToolCall, ToolCallResult
from ingestion.workflow_ingestion import SUBMIT_CATEGORIES_TOOL


def test_metrics_from_saved_operations():
    def row(amount, **kwargs):
        return dict(date="2026-03-01", description="Shop", account_amount=str(amount), **kwargs)

    case = Case("sample", Path("sample.csv"), [
        row(-10, category_expected="cash", labels=["subscription", "duplicate"]),
        row(-20, category_expected="cash", labels=["recurring", "anomaly"]),
        row(-30, category_expected="salary", mcc="1234"),
    ])
    store = RunStore("test", None)
    store.put(case.id, RunResult(meta={"operations": [
        {"date": "2026-03-01", "description": "Shop", "amount": amount, "mcc": None,
         "category": "cash", "labels": labels}
        for amount, labels in [(-10, ["subscription", "duplicate"]), (-20, ["subscription", "recurring"]),
                               (-30, ["anomaly"])]
    ]}))
    report = asyncio.run(run_ingestion_eval(None, [case], store))
    metrics = ingestion_metrics(report)
    assert metrics["field_accuracy"] == 9 / 10
    assert metrics["macro_f1"] == pytest.approx((0.8 + 0) / 2)
    assert metrics["subscription_precision"] == 0.5
    assert metrics["subscription_recall"] == 1
    assert metrics["subscription_f1"] == pytest.approx(2 / 3)
    assert metrics["duplicate_f1"] == metrics["recurring_f1"] == 1
    assert metrics["anomaly_f1"] == 0
    assert metrics["anomaly_precision"] is None


def test_classifier_cache(tmp_path):
    class Model:
        calls = 0

        async def complete_with_tools(self, messages, tools):
            self.calls += 1
            return ToolCallResult(tool_call=ToolCall("submit_categories", {"categories": {"0": "cash"}}))

    model = Model()
    for _ in range(2):
        llm = CachedClassifier(model, DiskCache(tmp_path / "cache.json"), "test")
        result = asyncio.run(llm.complete_with_tools([{"role": "user", "content": "ATM"}], [SUBMIT_CATEGORIES_TOOL]))
        assert result.tool_call.arguments == {"categories": {"0": "cash"}}
    assert model.calls == 1

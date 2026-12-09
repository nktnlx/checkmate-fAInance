"""Дисковое хранилище eval-фреймворка: кэш вердиктов судьи и сохранённые прогоны.

Перенесено из ДЗ 3 (`DiskCache`, `RunStore`). Зачем: вызовы LLM медленные,
платные и упираются в rate-limit провайдера. Прогон системы сохраняется один раз
(`RunStore`), а вердикты судьи кэшируются по хэшу входа (`DiskCache`), поэтому
правка грейдера или судьи не заставляет заново гонять агента, а повторный запуск
без изменений не тратит ни одного вызова модели.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path

from framework.grading import RunResult, ToolCall


class DiskCache:
    """Кэш ответов модели на диске: ключ — хэш входа, значение — JSON."""

    def __init__(self, path: str | Path | None):
        # path=None — кэш только в памяти (для юнит-тестов).
        self.path = Path(path) if path is not None else None
        self.data: dict = {}
        if self.path is not None and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha1(json.dumps(parts, ensure_ascii=False, default=str).encode()).hexdigest()

    def _flush(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")

    async def get_or_call(self, key: str, fn: Callable[[], Awaitable[dict]]) -> dict:
        if key not in self.data:
            self.data[key] = await fn()
            self._flush()
        return self.data[key]


class RunStore:
    """Сохраняет результаты прогонов по кейсам в `<directory>/<name>.json`."""

    def __init__(self, name: str, directory: str | Path | None):
        # directory=None — хранилище в памяти (для юнит-тестов).
        self.path: Path | None = None
        self.data: dict = {}
        if directory is not None:
            safe = re.sub(r"[^\w.-]+", "_", name)
            self.path = Path(directory) / f"{safe}.json"
            if self.path.exists():
                self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def get(self, case_id: str) -> RunResult | None:
        raw = self.data.get(case_id)
        if raw is None:
            return None
        return RunResult(
            answer=raw["answer"],
            tool_calls=[ToolCall(**c) for c in raw["tool_calls"]],
            n_llm_calls=raw["n_llm_calls"],
            latency=raw["latency"],
            meta=raw["meta"],
        )

    def put(self, case_id: str, result: RunResult) -> None:
        self.data[case_id] = asdict(result)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
            )

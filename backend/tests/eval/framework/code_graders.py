"""Кодовые (детерминированные) грейдеры ответа — перенесены из ДЗ 3 (часть 1.1).

Читают у кейса необязательные поля `must_include` (список групп синонимов — из
каждой группы в ответе должно встретиться хотя бы одно слово) и
`must_not_include` (запрещённые слова). Ответ сравнивается после `normalize`.
"""

from __future__ import annotations

import re
from typing import Any

from framework.grading import GradeResult, Grader, RunResult


def normalize(text: str | None) -> str:
    """Нижний регистр, «ё»→«е», неразрывные пробелы → обычные, «12 800» → «12800»."""
    text = str(text or "").lower().replace("ё", "е").replace(" ", " ").replace(" ", " ")
    return re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)


class MustIncludeFacts(Grader):
    name = "must_include"

    def applies(self, case: Any) -> bool:
        return bool(getattr(case, "must_include", None))

    async def grade(self, case: Any, result: RunResult) -> GradeResult:
        answer = normalize(result.answer)
        findings = [any(normalize(word) in answer for word in group) for group in case.must_include]
        score = sum(findings) / len(findings)
        if all(findings):
            return GradeResult(True, "В ответе есть слова из каждой необходимой группы", score)
        missing = [group for group, ok in zip(case.must_include, findings) if not ok]
        return GradeResult(False, f"В ответе нет слов из групп: {missing}", score)


class MustNotInclude(Grader):
    name = "must_not_include"

    def applies(self, case: Any) -> bool:
        return bool(getattr(case, "must_not_include", None))

    async def grade(self, case: Any, result: RunResult) -> GradeResult:
        answer = normalize(result.answer)
        found = [word for word in case.must_not_include if normalize(word) in answer]
        if not found:
            return GradeResult(True, "Запрещённых слов в ответе нет")
        return GradeResult(False, f"В ответе встретились запрещённые слова: {found}")

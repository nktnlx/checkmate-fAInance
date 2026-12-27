"""Compare parsed transactions against the expected rows, in the original statement's row order."""
from collections import Counter
from decimal import Decimal
from itertools import zip_longest

from tests.eval.framework import GradeResult, Grader


class FieldsGrader(Grader):
    name = "fields"

    async def grade(self, case, result):
        correct = total = 0
        for row, op in zip_longest(case.expected, result.meta["operations"]):
            if row is None:
                total += 3 + int(op.get("mcc") is not None)
                continue
            total += 3 + int("mcc" in row)
            if op is None:
                continue
            correct += (row.get("operation_date") or row["date"]) == op["date"]
            correct += Decimal(row["account_amount"]) == Decimal(str(op["amount"]))
            correct += row["description"].split() == op["description"].split()
            if "mcc" in row:
                correct += row["mcc"] == op["mcc"]
        return GradeResult(correct == total, details={"correct": correct, "total": total})


class CategoryGrader(Grader):
    name = "category"

    def applies(self, case):
        return any(row.get("category_expected") is not None for row in case.expected)

    async def grade(self, case, result):
        counts = Counter()
        for row, op in zip_longest(case.expected, result.meta["operations"]):
            if row is None or row.get("category_expected") is None:
                continue
            expected = row["category_expected"]
            predicted = op["category"] if op else None
            if predicted == expected:
                counts[expected + "_tp"] += 1
            else:
                counts[expected + "_fn"] += 1
                if predicted:
                    counts[predicted + "_fp"] += 1
        passed = not any(key.endswith("_fn") for key in counts)
        return GradeResult(passed, details=dict(counts))


class LabelGrader(Grader):
    def __init__(self, label):
        self.name = label

    def expected(self, row):
        if "labels" in row:
            return self.name in row["labels"]
        if self.name == "subscription":
            return row.get("source_is_subscription")
        return None

    def applies(self, case):
        return any(self.expected(row) is not None for row in case.expected)

    async def grade(self, case, result):
        tp = fp = fn = 0
        for row, op in zip_longest(case.expected, result.meta["operations"]):
            if row is None or (expected := self.expected(row)) is None:
                continue
            predicted = op is not None and self.name in op["labels"]
            tp += predicted and expected
            fp += predicted and not expected
            fn += not predicted and expected
        return GradeResult(fp == fn == 0, details={"tp": tp, "fp": fp, "fn": fn})

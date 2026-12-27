"""Exact arithmetic for the agent's `calculate` tool: several expressions per call, no eval()."""

import ast
import math
import operator

MAX_EXPRESSIONS = 10
MAX_EXPRESSION_LENGTH = 500

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    raise ValueError("допустимы только числа, + - * / и скобки; дробная часть — через точку, без пробелов в числах")


def evaluate(expression: str) -> float:
    """Value of one arithmetic expression; raises ValueError with a message the model can act on."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"выражение длиннее {MAX_EXPRESSION_LENGTH} символов")
    try:
        value = _evaluate(ast.parse(expression.strip(), mode="eval").body)
    except ZeroDivisionError:
        raise ValueError("деление на ноль") from None
    except (SyntaxError, RecursionError, MemoryError):
        raise ValueError("не удалось разобрать выражение; пример записи: (120.5 + 80) / 3") from None
    if not math.isfinite(value):
        raise ValueError("результат не является конечным числом")
    return value


def calculate(expressions: list[str]) -> dict[str, float]:
    """Results keyed by expression; float noise is rounded away so it doesn't reach the answer."""
    return {e: round(evaluate(e), 6) for e in expressions}

import ast
from collections import Counter
from fractions import Fraction

from nano_grpo.rewards.common import FORMAT_BONUS, extract_answer

MAX_EXPR_LEN = 200
_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_ALLOWED = (ast.Expression, ast.BinOp, ast.Constant, *_BINOPS)


def _eval(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        return Fraction(node.value)
    a, b = _eval(node.left), _eval(node.right)
    if isinstance(node.op, ast.Add):
        return a + b
    if isinstance(node.op, ast.Sub):
        return a - b
    if isinstance(node.op, ast.Mult):
        return a * b
    return a / b  # ZeroDivisionError handled by caller


def _is_correct(expr: str, target: dict) -> bool:
    if len(expr) > MAX_EXPR_LEN:
        return False
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    consts: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            return False
        if isinstance(node, ast.Constant):
            if type(node.value) is not int:
                return False
            consts.append(node.value)
    if Counter(consts) != Counter(target["numbers"]):
        return False
    try:
        return _eval(tree) == target["target"]
    except (ZeroDivisionError, RecursionError):
        return False


def countdown_reward(completion: str, target: dict) -> dict[str, float]:
    answer = extract_answer(completion)
    if answer is None:
        return {"format": 0.0, "correct": 0.0}
    return {"format": FORMAT_BONUS, "correct": 1.0 if _is_correct(answer, target) else 0.0}

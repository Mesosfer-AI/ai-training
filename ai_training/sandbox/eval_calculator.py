"""Evaluate bounded arithmetic expressions safely via Python AST without eval or exec."""

from __future__ import annotations

import ast
import math

MAX_EXPR_LEN = 256
MAX_AST_NODES = 64
MAX_EXPONENT = 100
MAX_INT_ABS = 10**18
MAX_FLOAT_ABS = 1e18


def eval_calculator(expr: str) -> float | int:
    if not isinstance(expr, str):
        raise ValueError("expr must be a string")
    if len(expr) > MAX_EXPR_LEN:
        raise ValueError(f"expr exceeds maximum length of {MAX_EXPR_LEN} characters")
    stripped = expr.strip()
    if not stripped:
        raise ValueError("expr must be non-empty")

    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid arithmetic syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise ValueError(f"expression exceeds {MAX_AST_NODES} AST nodes ({node_count})")

    def check_val(val: object) -> float | int:
        if isinstance(val, bool) or isinstance(val, complex) or not isinstance(val, (int, float)):
            raise ValueError(f"unsupported numeric value: {type(val).__name__}")
        if isinstance(val, int):
            if abs(val) > MAX_INT_ABS:
                raise OverflowError("integer value exceeds 1e18 magnitude bound")
            return val
        if not math.isfinite(val):
            raise ValueError("non-finite float value rejected")
        if abs(val) > MAX_FLOAT_ABS:
            raise OverflowError("float value exceeds 1e18 magnitude bound")
        return val

    def eval_pow(left: float | int, right: float | int) -> float | int:
        if abs(right) > MAX_EXPONENT:
            raise ValueError(f"exponent magnitude exceeds {MAX_EXPONENT}")
        if left < 0 and isinstance(right, float) and not right.is_integer():
            raise ValueError("negative base with non-integer exponent rejected")
        if left == 0 and right < 0:
            raise ZeroDivisionError("zero cannot be raised to a negative power")
        return check_val(left**right)

    def eval_binop(op: ast.operator, left: float | int, right: float | int) -> float | int:
        if isinstance(op, ast.Add):
            return check_val(left + right)
        if isinstance(op, ast.Sub):
            return check_val(left - right)
        if isinstance(op, ast.Mult):
            return check_val(left * right)
        if isinstance(op, ast.Div):
            return check_val(left / right)
        if isinstance(op, ast.FloorDiv):
            return check_val(left // right)
        if isinstance(op, ast.Mod):
            return check_val(left % right)
        if isinstance(op, ast.Pow):
            return eval_pow(left, right)
        raise ValueError(f"unsupported binary operator: {type(op).__name__}")

    def eval_node(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return check_val(eval_node(node.body))
        if isinstance(node, ast.Constant):
            return check_val(node.value)
        if isinstance(node, ast.UnaryOp):
            operand = eval_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                return check_val(+operand)
            if isinstance(node.op, ast.USub):
                return check_val(-operand)
            raise ValueError(f"unsupported unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            return eval_binop(node.op, eval_node(node.left), eval_node(node.right))
        raise ValueError(f"unsupported AST node: {type(node).__name__}")

    return eval_node(tree)

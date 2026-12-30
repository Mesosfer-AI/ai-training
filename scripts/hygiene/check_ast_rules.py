"""Check AST modularity, nesting depth, and banned imports for a Python file."""

from __future__ import annotations

import ast
from pathlib import Path

BANNED_IMPORTS = frozenset(
    {"torch", "jax", "tensorflow", "candle", "mlx", "onnxruntime", "llama_cpp", "llama-cpp-python"}
)
ALLOWED_FIRE_BASES = frozenset(
    {"Module", "Function", "fire.nn.Module", "nn.Module", "fire.autograd.Function", "autograd.Function"}
)
CONTROL_FLOW_NODES = tuple(
    c
    for c in (
        ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith,
        ast.Try, getattr(ast, "TryStar", None), getattr(ast, "Match", None),
    )
    if c is not None
)


def check_ast_rules(path: Path) -> list[str]:
    violations: list[str] = []
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except (UnicodeDecodeError, SyntaxError) as exc:
        return [f"parse error: {exc}"]

    def is_fire_base(base: ast.expr) -> bool:
        parts: list[str] = []
        while isinstance(base, ast.Attribute):
            parts.append(base.attr)
            base = base.value
        if isinstance(base, ast.Name):
            parts.append(base.id)
            return ".".join(reversed(parts)) in ALLOWED_FIRE_BASES
        return False

    def is_frozen_dataclass(dec: ast.expr) -> bool:
        if not isinstance(dec, ast.Call):
            return False
        func = dec.func
        is_dc = (isinstance(func, ast.Name) and func.id == "dataclass") or (
            isinstance(func, ast.Attribute) and func.attr == "dataclass"
        )
        if not is_dc:
            return False
        return any(
            kw.arg == "frozen" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in dec.keywords
        )

    def measure_depth(node: ast.AST, depth: int) -> int:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return max([0, *(measure_depth(stmt, 0) for stmt in node.body)])
        if isinstance(node, ast.If):
            nxt = depth + 1
            body_max = max([nxt, *(measure_depth(stmt, nxt) for stmt in node.body)])
            first_else = node.orelse[0] if len(node.orelse) == 1 else None
            if isinstance(first_else, ast.If) and first_else.col_offset == node.col_offset:
                return max(body_max, measure_depth(first_else, depth))
            return max([body_max, *(measure_depth(stmt, nxt) for stmt in node.orelse)])
        if isinstance(node, CONTROL_FLOW_NODES):
            nxt = depth + 1
            return max([nxt, *(measure_depth(child, nxt) for child in ast.iter_child_nodes(node))])
        return max([depth, *(measure_depth(child, depth) for child in ast.iter_child_nodes(node))])

    def dynamic_import_targets(node: ast.Call) -> list[str]:
        func = node.func
        fn_name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else None)
        if fn_name not in ("import_module", "__import__"):
            return []
        raw: list[ast.expr] = list(node.args[:1]) + [k.value for k in node.keywords if k.arg == "name"]
        if fn_name == "import_module":
            raw.extend(node.args[1:2])
            raw.extend(k.value for k in node.keywords if k.arg == "package")
        return [a.value for a in raw if isinstance(a, ast.Constant) and isinstance(a.value, str)]

    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    is_special = path.name in ("__init__.py", "__main__.py")
    if is_special and (funcs or classes):
        violations.append(f"{path.name} must define 0 top-level functions/classes")
    elif not is_special and len(funcs) + len(classes) > 1:
        violations.append(f"at most 1 top-level symbol allowed (found {len(funcs)} defs, {len(classes)} classes)")

    parent_dir = path.resolve().parent.name
    for cls in [] if is_special else classes:
        if any(is_fire_base(b) for b in cls.bases):
            continue
        if any(is_frozen_dataclass(d) for d in cls.decorator_list):
            if parent_dir not in ("types", "configs"):
                violations.append(f"frozen dataclass '{cls.name}' must live in types/ or configs/")
            if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in cls.body):
                violations.append(f"frozen dataclass '{cls.name}' must define 0 custom methods")
            continue
        violations.append(f"class '{cls.name}' must subclass Module/Function or be a frozen dataclass")

    max_depth = measure_depth(tree, 0)
    if max_depth > 3:
        violations.append(f"control-flow nesting depth {max_depth} exceeds cap of 3")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            banned = [a.name for a in node.names if a.name.split(".")[0] in BANNED_IMPORTS]
            violations.extend(f"banned import '{name}'" for name in banned)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in BANNED_IMPORTS:
            violations.append(f"banned import '{node.module}'")
        elif isinstance(node, ast.Call):
            banned = [t for t in dynamic_import_targets(node) if t.split(".")[0] in BANNED_IMPORTS]
            violations.extend(f"banned dynamic import '{target}'" for target in banned)

    return violations

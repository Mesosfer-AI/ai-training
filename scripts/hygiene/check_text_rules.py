"""Check ASCII, line cap, comments, docstrings, and banners for a Python file."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

BANNER_RE = re.compile(r"[=\-*#~]{5,}")


def check_text_rules(path: Path) -> list[str]:
    violations: list[str] = []
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"non-ASCII / invalid UTF-8 bytes: {exc}"]

    if any(ord(ch) >= 128 for ch in text):
        violations.append("non-ASCII character found")

    line_count = len(text.splitlines())
    if line_count > 120:
        violations.append(f"line count {line_count} exceeds cap of 120")

    comments: list[str] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        comments = [tok.string for tok in tokens if tok.type == tokenize.COMMENT]
    except (tokenize.TokenError, IndentationError) as exc:
        violations.append(f"tokenize error: {exc}")

    standalone_strs: list[tuple[str, int, int | None]] = []
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        violations.append(f"syntax error: {exc}")
        tree = None

    if tree is not None:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                standalone_strs.append((node.value.value, node.lineno, node.end_lineno))

    for str_text, lineno, end_lineno in standalone_strs:
        if "\n" in str_text or (end_lineno is not None and end_lineno > lineno):
            violations.append(f"multi-line docstring or standalone string not allowed (line {lineno})")

    for item in comments + [item[0] for item in standalone_strs]:
        if BANNER_RE.search(item):
            violations.append("decorative ASCII banner found in comment or standalone string")

    if len(comments) + len(standalone_strs) > 1:
        violations.append(
            f"at most 1 comment or docstring allowed (found {len(comments)} comments, {len(standalone_strs)} strings)"
        )

    return violations

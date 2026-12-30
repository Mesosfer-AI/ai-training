"""Run AST and text hygiene gates across repository Python files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from hygiene.check_ast_rules import check_ast_rules
from hygiene.check_text_rules import check_text_rules


def check_hygiene(root: Path | None = None) -> int:
    base = (root or Path.cwd()).resolve()
    if not base.is_dir():
        print(f"error: root directory does not exist: {base}", file=sys.stderr)
        return 1
    py_files: list[Path] = []
    for folder in ("ai_training", "scripts", "tests"):
        target = base / folder
        if target.is_dir():
            py_files.extend(
                p for p in target.rglob("*.py") if "__pycache__" not in p.relative_to(base).parts
            )

    violations = 0
    for py_file in sorted(py_files):
        rel = py_file.relative_to(base).as_posix()
        for msg in check_ast_rules(py_file) + check_text_rules(py_file):
            print(f"{rel}: {msg}")
            violations += 1
    return 0 if violations == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run repository Python hygiene checks.")
    parser.add_argument("--root", type=str, default=None, help="Repository root directory to scan.")
    args = parser.parse_args()
    raise SystemExit(check_hygiene(Path(args.root) if args.root else None))

"""Validate a canonical Stage 3 SFT conversation record end to end."""

from __future__ import annotations

import json
from typing import Any

from ai_training.data.validate_sft_turns import validate_sft_turns
from ai_training.types.special_tokens import SpecialTokenTable


def validate_sft_record(
    record: dict[str, Any],
    tokens: SpecialTokenTable | None = None,
) -> tuple[bool, str]:
    tok_table = tokens if tokens is not None else SpecialTokenTable()
    if not isinstance(record, dict):
        return False, "record must be a dict"
    mode = record.get("mode")
    if mode not in ("think", "no_think"):
        return False, f"invalid mode: {mode!r}"
    system = record.get("system")
    if not isinstance(system, str):
        return False, "system must be a string"
    tools = record.get("tools")
    if not isinstance(tools, list):
        return False, "tools must be a list"

    def collect_tools(raw_tools: list[Any]) -> tuple[bool, str, dict[str, dict[str, Any]]]:
        declared: dict[str, dict[str, Any]] = {}
        for tool in raw_tools:
            if not isinstance(tool, dict):
                return False, "each tool declaration must be a dict", {}
            name = tool.get("name")
            if not isinstance(name, str) or not name.strip():
                return False, "tool declaration requires a non-empty string name", {}
            if name in declared:
                return False, f"duplicate tool declaration: {name}", {}
            params = tool.get("parameters", {})
            if not isinstance(params, dict):
                return False, f"tool '{name}' parameters must be a dict", {}
            try:
                json.dumps(tool, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError) as exc:
                return False, f"non-RFC8259 tool declaration '{name}': {exc}", {}
            declared[name] = tool
        return True, "", declared

    ok, reason, declared_tools = collect_tools(tools)
    if not ok:
        return False, reason
    return validate_sft_turns(record.get("turns"), declared_tools, tok_table)

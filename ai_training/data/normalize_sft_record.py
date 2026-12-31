"""Normalize canonical Stage 3 SFT records and transpile pre-tool assistant prose into think."""

from __future__ import annotations

import copy
import json
from typing import Any

PROSE_KEYS: tuple[str, ...] = ("prose", "content", "assistant_prose", "pre_tool_text")


def normalize_sft_record(raw_record: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw_record, dict):
        return {}

    def reject_constant(token: str) -> Any:
        raise ValueError(f"invalid JSON constant: {token}")

    def parse_json_as(raw_val: Any, expected_type: type) -> Any:
        if not isinstance(raw_val, str):
            return raw_val
        try:
            parsed = json.loads(raw_val, parse_constant=reject_constant)
            if isinstance(parsed, expected_type):
                json.dumps(parsed, allow_nan=False)
                return parsed
        except (ValueError, TypeError):
            return raw_val
        return raw_val

    def normalize_exchange(ex: Any) -> Any:
        if not isinstance(ex, dict):
            return ex
        prose_parts: list[str] = []
        for key in PROSE_KEYS:
            if key not in ex or (ex[key] is not None and not isinstance(ex[key], str)):
                continue
            val = ex.pop(key)
            if isinstance(val, str) and val.strip():
                prose_parts.append(val.strip())
        if "think" not in ex:
            ex["think"] = ""
        if prose_parts and isinstance(ex["think"], str):
            existing = ex["think"].strip()
            ex["think"] = "\n".join([existing, *prose_parts]) if existing else "\n".join(prose_parts)
        calls = ex.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                if isinstance(call, dict) and "arguments" in call:
                    call["arguments"] = parse_json_as(call["arguments"], dict)
        return ex

    def normalize_turn(turn: Any) -> Any:
        if not isinstance(turn, dict):
            return turn
        if "tool_exchanges" not in turn:
            turn["tool_exchanges"] = []
        if "final_think" not in turn:
            turn["final_think"] = ""
        if isinstance(turn["tool_exchanges"], list):
            turn["tool_exchanges"] = [normalize_exchange(ex) for ex in turn["tool_exchanges"]]
        return turn

    rec = copy.deepcopy(raw_record)
    if "system" not in rec:
        rec["system"] = ""
    if "tools" not in rec:
        rec["tools"] = []
    if "turns" not in rec:
        rec["turns"] = []
    rec["tools"] = parse_json_as(rec["tools"], list)
    rec["turns"] = parse_json_as(rec["turns"], list)
    if isinstance(rec["turns"], list):
        rec["turns"] = [normalize_turn(turn) for turn in rec["turns"]]
    return rec

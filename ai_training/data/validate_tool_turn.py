"""Validate one SFT assistant tool-call and tool-output exchange."""

from __future__ import annotations

import json
from typing import Any

from ai_training.data.validate_tool_args import validate_tool_args
from ai_training.types.special_tokens import SpecialTokenTable

PROSE_KEYS: tuple[str, ...] = ("prose", "content", "assistant_prose", "pre_tool_text")


def validate_tool_turn(
    exchange: dict[str, Any],
    declared_tools: dict[str, dict[str, Any]],
    prev_calls_sig: tuple[str, ...] | None,
    tokens: SpecialTokenTable,
) -> tuple[bool, str, tuple[str, ...] | None]:
    def has_special_leak(text: str) -> bool:
        return any(lit in text for lit in tokens.literals)

    def validate_pair(call: Any, out: Any, seen_ids: set[str]) -> tuple[bool, str, str]:
        if not isinstance(call, dict) or not isinstance(out, dict):
            return False, "tool call and output entries must be dicts", ""
        call_id = call.get("id")
        name = call.get("name")
        if not isinstance(call_id, str) or not call_id.strip():
            return False, "tool call id must be a non-empty string", ""
        if call_id in seen_ids:
            return False, f"duplicate tool call id in parallel turn: {call_id}", ""
        seen_ids.add(call_id)
        if not isinstance(name, str) or name not in declared_tools:
            return False, f"undeclared tool name: {name!r}", ""
        if "arguments" not in call:
            return False, f"tool call '{call_id}' missing arguments", ""
        ok, reason = validate_tool_args(call["arguments"], declared_tools[name].get("parameters", {}))
        if not ok:
            return False, reason, ""
        args_obj = json.loads(call["arguments"]) if isinstance(call["arguments"], str) else call["arguments"]
        args_json = json.dumps(args_obj, sort_keys=True, allow_nan=False)
        if has_special_leak(call_id) or has_special_leak(name) or has_special_leak(args_json):
            return False, "special token literal leaked in tool call", ""
        if out.get("id") != call_id or out.get("name") != name:
            return False, f"tool output mismatch for call '{call_id}'", ""
        if "result" not in out and "error" not in out:
            return False, f"tool output '{call_id}' must contain 'result' or 'error'", ""
        try:
            json.dumps(out, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            return False, f"non-RFC8259 tool output for '{call_id}': {exc}", ""
        return True, "", f"{name}:{args_json}"

    if not isinstance(exchange, dict):
        return False, "tool exchange must be a dict", None
    if any(exchange.get(k) is not None for k in PROSE_KEYS):
        return False, "unnormalized pre-tool prose present in exchange", None
    think = exchange.get("think")
    if not isinstance(think, str):
        return False, "exchange think must be a string", None
    if has_special_leak(think):
        return False, "special token literal leaked in exchange think", None

    tool_calls = exchange.get("tool_calls")
    outputs = exchange.get("outputs")
    if not isinstance(tool_calls, list) or not (1 <= len(tool_calls) <= 8):
        return False, "tool_calls must be a list of 1 to 8 calls", None
    if not isinstance(outputs, list) or len(outputs) != len(tool_calls):
        return False, "outputs length must match tool_calls length", None

    seen_ids: set[str] = set()
    sig_parts: list[str] = []
    for call, out in zip(tool_calls, outputs):
        ok, reason, sig = validate_pair(call, out, seen_ids)
        if not ok:
            return False, reason, None
        sig_parts.append(sig)

    calls_sig = tuple(sig_parts)
    if prev_calls_sig is not None and calls_sig == prev_calls_sig:
        return False, "consecutive duplicate tool calls rejected", None
    return True, "", calls_sig

"""Validate EBNF turn structure, tool round limits, and assistant special-token hygiene."""

from __future__ import annotations

from typing import Any

from ai_training.data.validate_tool_turn import validate_tool_turn
from ai_training.types.special_tokens import SpecialTokenTable


def validate_sft_turns(
    turns: list[dict[str, Any]],
    declared_tools: dict[str, dict[str, Any]],
    tokens: SpecialTokenTable,
    max_tool_rounds: int = 8,
) -> tuple[bool, str]:
    def has_special_leak(text: str) -> bool:
        return any(lit in text for lit in tokens.literals)

    if isinstance(max_tool_rounds, bool) or not isinstance(max_tool_rounds, int) or max_tool_rounds < 0:
        return False, "max_tool_rounds must be a non-negative int"
    if not isinstance(turns, list) or len(turns) == 0:
        return False, "turns must be a non-empty list"

    for turn in turns:
        if not isinstance(turn, dict):
            return False, "each turn must be a dict"
        user = turn.get("user")
        if not isinstance(user, str) or not user.strip():
            return False, "turn user must be a non-empty string"
        final_think = turn.get("final_think")
        if not isinstance(final_think, str):
            return False, "turn final_think must be a string"
        if has_special_leak(final_think):
            return False, "special token literal leaked in final_think"
        reply = turn.get("reply")
        if not isinstance(reply, str) or len(reply.strip()) == 0:
            return False, "turn reply must be a non-empty string"
        if has_special_leak(reply):
            return False, "special token literal leaked in reply"
        exchanges = turn.get("tool_exchanges")
        if not isinstance(exchanges, list):
            return False, "turn tool_exchanges must be a list"
        if len(exchanges) > max_tool_rounds:
            return False, f"tool_exchanges exceeds max_tool_rounds ({max_tool_rounds})"
        prev_calls_sig: tuple[str, ...] | None = None
        for exchange in exchanges:
            ok, reason, prev_calls_sig = validate_tool_turn(exchange, declared_tools, prev_calls_sig, tokens)
            if not ok:
                return False, reason

    return True, ""

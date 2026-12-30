"""Parse every tool_start..tool_end span in a turn 1:1 into ordered call or error dicts."""

from __future__ import annotations

import json
from typing import Any

from tokenizers import Tokenizer

from ai_training.types.special_tokens import SpecialTokenTable


def parse_tool_calls(
    turn_token_ids: list[int],
    tokenizer: Tokenizer,
    tokens: SpecialTokenTable | None = None,
) -> list[dict[str, object]]:
    tok_table = tokens if tokens is not None else SpecialTokenTable()

    def reject_constant(token: str) -> Any:
        raise ValueError(f"non-RFC8259 JSON constant: {token}")

    def parse_span(inner_ids: list[int], call_idx: int) -> dict[str, object]:
        default_id = f"call_{call_idx}"
        raw_text = tokenizer.decode(inner_ids, skip_special_tokens=False)
        try:
            obj = json.loads(raw_text, parse_constant=reject_constant)
        except Exception as exc:
            return {"id": default_id, "name": "unknown", "error": f"malformed tool call JSON: {exc}"}

        if not isinstance(obj, dict):
            return {"id": default_id, "name": "unknown", "error": "malformed tool call JSON: expected object"}

        raw_id = obj.get("id")
        call_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else default_id
        name = obj.get("name")
        if not isinstance(name, str) or not name.strip():
            return {"id": call_id, "name": "unknown", "error": "malformed tool call JSON: missing tool name"}

        args = obj.get("arguments")
        if not isinstance(args, dict):
            return {"id": call_id, "name": name, "error": "malformed tool call JSON: arguments must be an object"}
        return {"id": call_id, "name": name, "arguments": args}

    calls: list[dict[str, object]] = []
    idx = 0
    call_idx = 0
    total = len(turn_token_ids)
    while idx < total:
        if turn_token_ids[idx] != tok_table.tool_start_id:
            idx += 1
            continue
        end_idx = idx + 1
        while end_idx < total and turn_token_ids[end_idx] != tok_table.tool_end_id:
            end_idx += 1
        if end_idx >= total:
            calls.append({"id": f"call_{call_idx}", "name": "unknown", "error": "malformed tool call JSON: unclosed tool_start"})
            break
        calls.append(parse_span(turn_token_ids[idx + 1 : end_idx], call_idx))
        call_idx += 1
        idx = end_idx + 1
    return calls

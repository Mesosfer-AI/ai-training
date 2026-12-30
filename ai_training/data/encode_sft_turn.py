"""Encode one validated SFT turn into token IDs, loss mask, and think token count."""

from __future__ import annotations

import json
from typing import Any

from tokenizers import Tokenizer

from ai_training.tokenizer.encode_plain_text import encode_plain_text
from ai_training.types.special_tokens import SpecialTokenTable


def encode_sft_turn(
    turn: dict[str, Any],
    mode: str,
    tokenizer: Tokenizer,
    tokens: SpecialTokenTable,
) -> tuple[list[int], list[int], int]:
    if mode not in ("think", "no_think"):
        raise ValueError(f"invalid mode: {mode!r}")

    def reject_constant(token: str) -> Any:
        raise ValueError(f"non-RFC8259 JSON constant: {token}")

    def parse_args(raw_args: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(raw_args, str):
            parsed = json.loads(raw_args, parse_constant=reject_constant)
            if not isinstance(parsed, dict):
                raise ValueError("tool call arguments must be a JSON object")
            return parsed
        return raw_args

    def append_span(ids: list[int], mask: list[int], span: list[int], mask_val: int) -> None:
        ids.extend(span)
        mask.extend([mask_val] * len(span))

    def encode_think(text: str) -> tuple[list[int], int]:
        if mode == "no_think":
            return [tokens.think_start_id, tokens.think_end_id], 0
        body = encode_plain_text(tokenizer, text)
        return [tokens.think_start_id, *body, tokens.think_end_id], len(body)

    def encode_exchange(exchange: dict[str, Any], ids: list[int], mask: list[int]) -> int:
        append_span(ids, mask, [tokens.assistant_start_id], 0)
        think_span, think_cnt = encode_think(exchange["think"])
        append_span(ids, mask, think_span, 1)
        for call in exchange["tool_calls"]:
            call_obj = {"id": call["id"], "name": call["name"], "arguments": parse_args(call["arguments"])}
            payload = json.dumps(call_obj, sort_keys=True, allow_nan=False)
            call_ids = encode_plain_text(tokenizer, payload)
            append_span(ids, mask, [tokens.tool_start_id, *call_ids, tokens.tool_end_id], 1)
        append_span(ids, mask, [tokens.assistant_end_id], 1)
        for out in exchange["outputs"]:
            out_payload = json.dumps(out, sort_keys=True, allow_nan=False)
            out_ids = encode_plain_text(tokenizer, out_payload)
            append_span(ids, mask, [tokens.output_start_id, *out_ids, tokens.output_end_id], 0)
        return think_cnt

    ids: list[int] = []
    mask: list[int] = []
    think_token_count = 0

    user_ids = encode_plain_text(tokenizer, turn["user"])
    append_span(ids, mask, [tokens.user_start_id, *user_ids, tokens.user_end_id], 0)
    for exchange in turn["tool_exchanges"]:
        think_token_count += encode_exchange(exchange, ids, mask)

    append_span(ids, mask, [tokens.assistant_start_id], 0)
    final_think_span, ft_cnt = encode_think(turn["final_think"])
    think_token_count += ft_cnt
    append_span(ids, mask, final_think_span, 1)
    reply_ids = encode_plain_text(tokenizer, turn["reply"])
    append_span(ids, mask, [*reply_ids, tokens.assistant_end_id], 1)
    return ids, mask, think_token_count

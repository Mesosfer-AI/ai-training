"""Encode a Stage 3 SFT conversation into padded pre-shifted input_ids and targets."""

from __future__ import annotations

import json
from typing import Any

from tokenizers import Tokenizer

from ai_training.data.encode_sft_turn import encode_sft_turn
from ai_training.data.normalize_sft_record import normalize_sft_record
from ai_training.data.validate_sft_record import validate_sft_record
from ai_training.tokenizer.encode_plain_text import encode_plain_text
from ai_training.types.special_tokens import SpecialTokenTable


def encode_sft_conversation(
    record: dict[str, Any],
    tokenizer: Tokenizer,
    max_seq_len: int,
    max_think_tokens: int = 1024,
    tokens: SpecialTokenTable | None = None,
) -> tuple[list[int], list[int]] | None:
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len <= 0 or max_seq_len % 32 != 0:
        raise ValueError(f"max_seq_len must be a positive multiple of 32, got {max_seq_len!r}")
    if isinstance(max_think_tokens, bool) or not isinstance(max_think_tokens, int) or max_think_tokens < 0:
        raise ValueError(f"max_think_tokens must be a non-negative int, got {max_think_tokens!r}")

    tok_table = tokens if tokens is not None else SpecialTokenTable()
    norm = normalize_sft_record(record)
    ok, _ = validate_sft_record(norm, tok_table)
    if not ok:
        return None

    sys_text = f"mode: {norm['mode']}\n{norm['system']}"
    seq: list[int] = [tok_table.bos_id, tok_table.system_start_id, *encode_plain_text(tokenizer, sys_text)]
    if norm["tools"]:
        tools_json = json.dumps(norm["tools"], sort_keys=True, allow_nan=False)
        seq.extend([tok_table.tool_def_start_id, *encode_plain_text(tokenizer, tools_json), tok_table.tool_def_end_id])
    seq.append(tok_table.system_end_id)
    mask: list[int] = [0] * len(seq)
    if len(seq) >= max_seq_len:
        return None

    turns_added = 0
    for turn in norm["turns"]:
        turn_ids, turn_mask, turn_think = encode_sft_turn(turn, norm["mode"], tokenizer, tok_table)
        if len(seq) + len(turn_ids) > max_seq_len:
            break
        if turn_think > max_think_tokens:
            return None
        seq.extend(turn_ids)
        mask.extend(turn_mask)
        turns_added += 1
    if turns_added == 0 or sum(mask) == 0:
        return None

    padded_len = ((len(seq) + 31) // 32) * 32
    pad_len = padded_len - len(seq)
    seq.extend([tok_table.pad_id] * pad_len)
    mask.extend([0] * pad_len)

    def verify_mask_invariants(token_ids: list[int], loss_mask: list[int]) -> None:
        zero_ids = {
            tok_table.pad_id, tok_table.bos_id, tok_table.system_start_id, tok_table.system_end_id,
            tok_table.user_start_id, tok_table.user_end_id, tok_table.assistant_start_id,
            tok_table.output_start_id, tok_table.output_end_id, tok_table.tool_def_start_id, tok_table.tool_def_end_id,
        }
        one_ids = {
            tok_table.think_start_id, tok_table.think_end_id,
            tok_table.tool_start_id, tok_table.tool_end_id, tok_table.assistant_end_id,
        }
        span = "none"
        asst_payload = 0
        for tok_id, m in zip(token_ids, loss_mask):
            if tok_id in zero_ids:
                assert m == 0
            elif tok_id in one_ids:
                assert m == 1
            if tok_id == tok_table.system_start_id:
                span = "system"
            elif tok_id == tok_table.user_start_id:
                span = "user"
            elif tok_id == tok_table.output_start_id:
                span = "output"
            elif tok_id == tok_table.assistant_start_id:
                span = "assistant"
                asst_payload = 0
            elif tok_id in (tok_table.system_end_id, tok_table.user_end_id, tok_table.output_end_id):
                span = "none"
            elif tok_id == tok_table.think_end_id:
                assert span == "assistant"
                asst_payload = 0
            elif tok_id == tok_table.assistant_end_id:
                assert span == "assistant" and asst_payload >= 1
                span = "none"
            elif span == "system":
                assert m == 0
            elif span in ("user", "output"):
                assert tok_id >= tok_table.content_min_id and m == 0
            elif span == "assistant":
                assert m == 1
                if tok_id >= tok_table.content_min_id:
                    asst_payload += 1
            else:
                assert tok_id in (tok_table.bos_id, tok_table.pad_id) and m == 0
        assert span == "none" and sum(loss_mask) >= 1
        assert len(token_ids) == len(loss_mask) and len(token_ids) % 32 == 0 and len(token_ids) <= max_seq_len

    verify_mask_invariants(seq, mask)
    targets = [seq[i + 1] if mask[i + 1] == 1 else -100 for i in range(padded_len - 1)] + [-100]
    assert targets[-1] == -100 and any(t != -100 for t in targets)
    return seq, targets

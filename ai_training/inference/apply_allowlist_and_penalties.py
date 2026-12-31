"""Apply special-token-exempt penalties and the 5-state FSM allowlist mask to f32 logits."""

from __future__ import annotations

import math

import fire

from ai_training.types.special_tokens import SpecialTokenTable


def apply_allowlist_and_penalties(
    logits_f32: fire.Tensor,
    fsm_state: str,
    tools_enabled: bool,
    no_think: bool,
    think_budget_exhausted: bool,
    calls_in_turn: int,
    generated_ids: list[int],
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    max_parallel_calls: int = 8,
) -> fire.Tensor:
    if logits_f32.ndim != 1:
        raise ValueError(f"logits_f32 must be 1D [V], got shape {tuple(logits_f32.shape)}")
    vocab_size = int(logits_f32.shape[0])
    tok_table = SpecialTokenTable()
    if vocab_size <= tok_table.content_min_id:
        raise ValueError(f"vocab_size must exceed {tok_table.content_min_id}, got {vocab_size}")
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0.0:
        raise ValueError(f"repetition_penalty must be finite and > 0, got {repetition_penalty!r}")
    if not math.isfinite(presence_penalty):
        raise ValueError(f"presence_penalty must be finite, got {presence_penalty!r}")
    if calls_in_turn < 0 or max_parallel_calls < 1:
        raise ValueError("calls_in_turn must be >= 0 and max_parallel_calls >= 1")

    can_tool = bool(tools_enabled) and calls_in_turn < max_parallel_calls
    if fsm_state == "IN_THINK":
        allow_content = (not think_budget_exhausted) and (not no_think)
        allowed_special: tuple[int, ...] = (tok_table.think_end_id,)
    elif fsm_state == "POST_THINK":
        allow_content = True
        allowed_special = (tok_table.tool_start_id,) if can_tool else ()
    elif fsm_state == "IN_TOOL":
        allow_content = True
        allowed_special = (tok_table.tool_end_id,)
    elif fsm_state == "AFTER_TOOL_END":
        allow_content = False
        allowed_special = (tok_table.assistant_end_id, tok_table.tool_start_id) if can_tool else (tok_table.assistant_end_id,)
    elif fsm_state == "IN_REPLY":
        allow_content = True
        allowed_special = (tok_table.assistant_end_id,)
    else:
        raise ValueError(f"unknown fsm_state: {fsm_state!r}")

    dev = str(logits_f32.device)
    out = logits_f32.to(dtype="f32").clone()
    ids = fire.arange(0, vocab_size, dtype="i32", device=dev)
    seen: list[int] = []
    if (repetition_penalty != 1.0 or presence_penalty != 0.0) and generated_ids:
        seen = sorted({int(t) for t in generated_ids if tok_table.content_min_id <= int(t) < vocab_size})
    if seen:
        mask_vals = [False] * vocab_size
        for tok_id in seen:
            mask_vals[tok_id] = True
        seen_mask = fire.tensor(mask_vals, dtype="bool", device=dev)
        if repetition_penalty != 1.0:
            rep = float(repetition_penalty)
            pen = fire.where(out > 0.0, out / rep, out * rep)
            out = fire.where(seen_mask, pen, out)
        if presence_penalty != 0.0:
            out = fire.where(seen_mask, out - float(presence_penalty), out)

    allow = (ids >= tok_table.content_min_id) if allow_content else fire.zeros((vocab_size,), dtype="bool", device=dev)
    for sid in allowed_special:
        allow = allow | (ids == sid)
    return fire.where(allow, out, fire.full_like(out, float("-inf")))

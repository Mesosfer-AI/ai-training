"""Apply special-token-exempt penalties and the 5-state FSM allowlist mask to f32 logits."""

from __future__ import annotations

from collections import Counter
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
    frequency_penalty: float = 0.0,
    tool_budget_exhausted: bool = False,
    min_think_unmet: bool = False,
    no_repeat_ngram_size: int = 0,
) -> fire.Tensor:
    if logits_f32.ndim != 1:
        raise ValueError(f"logits_f32 must be 1D [V], got shape {tuple(logits_f32.shape)}")
    vocab_size = int(logits_f32.shape[0])
    tok_table = SpecialTokenTable()
    if vocab_size <= tok_table.content_min_id:
        raise ValueError(f"vocab_size must exceed {tok_table.content_min_id}, got {vocab_size}")
    if isinstance(repetition_penalty, bool) or not isinstance(repetition_penalty, (int, float)) or not math.isfinite(repetition_penalty) or repetition_penalty <= 0.0:
        raise ValueError(f"repetition_penalty must be finite and > 0, got {repetition_penalty!r}")
    if isinstance(presence_penalty, bool) or not isinstance(presence_penalty, (int, float)) or not math.isfinite(presence_penalty):
        raise ValueError(f"presence_penalty must be finite, got {presence_penalty!r}")
    if isinstance(frequency_penalty, bool) or not isinstance(frequency_penalty, (int, float)) or not math.isfinite(frequency_penalty) or frequency_penalty < 0.0:
        raise ValueError(f"frequency_penalty must be finite and >= 0, got {frequency_penalty!r}")
    if isinstance(calls_in_turn, bool) or calls_in_turn < 0 or isinstance(max_parallel_calls, bool) or max_parallel_calls < 1:
        raise ValueError("calls_in_turn must be >= 0 and max_parallel_calls >= 1")
    if isinstance(no_repeat_ngram_size, bool) or not isinstance(no_repeat_ngram_size, int) or no_repeat_ngram_size < 0 or no_repeat_ngram_size == 1:
        raise ValueError(f"no_repeat_ngram_size must be 0 or an int >= 2, got {no_repeat_ngram_size!r}")

    can_tool = bool(tools_enabled) and calls_in_turn < max_parallel_calls and (not tool_budget_exhausted)
    if fsm_state == "IN_THINK":
        allow_content = (not think_budget_exhausted) and (not no_think)
        allowed_special: tuple[int, ...] = () if (allow_content and min_think_unmet) else (tok_table.think_end_id,)
    elif fsm_state == "POST_THINK":
        allow_content = True
        allowed_special = (tok_table.tool_start_id,) if can_tool else ()
    elif fsm_state == "IN_TOOL":
        allow_content = not tool_budget_exhausted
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
    has_pen = repetition_penalty != 1.0 or presence_penalty != 0.0 or frequency_penalty != 0.0
    counts: Counter[int] = Counter()
    if has_pen and allow_content and fsm_state not in ("IN_TOOL", "AFTER_TOOL_END") and generated_ids:
        counts = Counter(int(t) for t in generated_ids if tok_table.content_min_id <= int(t) < vocab_size)
    if counts and repetition_penalty != 1.0:
        mask_vals = [False] * vocab_size
        for tid in counts:
            mask_vals[tid] = True
        seen_mask = fire.tensor(mask_vals, dtype="bool", device=dev)
        rep = float(repetition_penalty)
        out = fire.where(seen_mask, fire.where(out > 0.0, out / rep, out * rep), out)
    if counts and (presence_penalty != 0.0 or frequency_penalty != 0.0):
        sub_vals = [0.0] * vocab_size
        for tid, cnt in counts.items():
            sub_vals[tid] = float(presence_penalty) + float(cnt) * float(frequency_penalty)
        out = out - fire.tensor(sub_vals, dtype="f32", device=dev)

    def banned_ngram_mask() -> fire.Tensor | None:
        if no_repeat_ngram_size < 2 or not allow_content or fsm_state in ("IN_TOOL", "AFTER_TOOL_END"):
            return None
        seq = [int(t) for t in generated_ids if tok_table.content_min_id <= int(t) < vocab_size]
        if len(seq) < no_repeat_ngram_size:
            return None
        n = no_repeat_ngram_size
        pfx = tuple(seq[-(n - 1) :])
        banned = {seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i : i + n - 1]) == pfx}
        if not banned or len(banned) >= vocab_size - tok_table.content_min_id:
            return None
        ban_vals = [False] * vocab_size
        for tid in banned:
            ban_vals[tid] = True
        return fire.tensor(ban_vals, dtype="bool", device=dev)

    if (ban_mask := banned_ngram_mask()) is not None:
        out = fire.where(ban_mask, fire.full_like(out, float("-inf")), out)

    allow = (ids >= tok_table.content_min_id) if allow_content else fire.zeros((vocab_size,), dtype="bool", device=dev)
    for sid in allowed_special:
        allow = allow | (ids == sid)
    return fire.where(allow, out, fire.full_like(out, float("-inf")))

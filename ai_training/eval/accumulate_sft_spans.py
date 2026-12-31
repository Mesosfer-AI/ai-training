"""Accumulate SFT per-span NLL, token counts, and exact-match hits via a state machine."""

from __future__ import annotations

from ai_training.types.special_tokens import SpecialTokenTable


def accumulate_sft_spans(
    inp_row: list[int],
    tgt_row: list[int],
    token_nlls: list[float],
    pred_ids: list[int],
    stats: dict[str, float],
    tokens: SpecialTokenTable,
) -> None:
    if not (len(inp_row) == len(tgt_row) == len(token_nlls) == len(pred_ids)):
        raise ValueError("SFT span inputs must all have equal length")

    transitions = {
        tokens.assistant_start_id: "PRE_THINK",
        tokens.think_start_id: "IN_THINK",
        tokens.think_end_id: "POST_THINK",
        tokens.tool_start_id: "IN_TOOL",
        tokens.tool_end_id: "AFTER_TOOL_END",
        tokens.assistant_end_id: "NONE",
    }
    state = "NONE"
    for inp_tok, tgt_tok, nll, pred_tok in zip(inp_row, tgt_row, token_nlls, pred_ids):
        state = transitions.get(inp_tok, state)
        if tgt_tok == -100:
            continue
        hit = 1.0 if pred_tok == tgt_tok else 0.0
        stats["total_nll"] = stats.get("total_nll", 0.0) + nll
        stats["total_cnt"] = stats.get("total_cnt", 0.0) + 1.0
        stats["total_hit"] = stats.get("total_hit", 0.0) + hit
        bucket = (
            "boundary"
            if tgt_tok < tokens.content_min_id
            else ("think" if state == "IN_THINK" else ("tool_call" if state == "IN_TOOL" else "reply"))
        )
        stats[f"{bucket}_nll"] = stats.get(f"{bucket}_nll", 0.0) + nll
        stats[f"{bucket}_cnt"] = stats.get(f"{bucket}_cnt", 0.0) + 1.0
        stats[f"{bucket}_hit"] = stats.get(f"{bucket}_hit", 0.0) + hit

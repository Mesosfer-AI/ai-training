"""Generate one assistant turn under the 5-state FSM with token-13 ingestion and clean rollback."""

from __future__ import annotations

from typing import Any

import fire
from tokenizers import Tokenizer

from ai_training.inference.apply_allowlist_and_penalties import apply_allowlist_and_penalties
from ai_training.inference.decode_next_token import decode_next_token
from ai_training.inference.sample_next_token import sample_next_token
from ai_training.model.llm_model import FireLLM
from ai_training.types.kv_cache_state import KVCacheState
from ai_training.types.special_tokens import SpecialTokenTable


def generate_turn(
    model: FireLLM, tokenizer: Tokenizer, cache: KVCacheState, prefill_ids: list[int],
    act_dtype: str, device: str, tools_enabled: bool, no_think: bool,
    max_new_tokens: int = 128, max_think_tokens: int = 1024, temperature: float = 0.0,
    top_k: int = 0, top_p: float = 1.0, repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0, max_parallel_calls: int = 8,
    frequency_penalty: float = 0.0, max_tool_tokens: int = 256, no_repeat_ngram_size: int = 0,
) -> dict[str, Any]:
    if cache.batch_size != 1:
        raise ValueError(f"generate_turn requires cache.batch_size == 1, got {cache.batch_size}")
    if not prefill_ids:
        raise ValueError("prefill_ids must be non-empty")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (max_new_tokens, max_think_tokens, max_parallel_calls, max_tool_tokens, no_repeat_ngram_size)):
        raise ValueError("max_new_tokens, max_think_tokens, max_parallel_calls, max_tool_tokens, and no_repeat_ngram_size must be ints")
    if max_new_tokens < 0 or max_think_tokens < 0 or max_parallel_calls < 1 or max_tool_tokens < 0 or no_repeat_ngram_size < 0 or no_repeat_ngram_size == 1:
        raise ValueError("max_new_tokens >= 0, max_think_tokens >= 0, max_parallel_calls >= 1, max_tool_tokens >= 0, and no_repeat_ngram_size in {0, >=2} required")
    _ = tokenizer

    tok_table = SpecialTokenTable()
    init_state = "POST_THINK" if no_think else "IN_THINK"
    logits = decode_next_token(model, prefill_ids, cache, act_dtype, device)
    if logits is None:
        return {"tokens": [], "state": init_state, "stop_reason": "max_seq_len", "rolled_back": False}

    post_prefill = int(cache.cache_seqlens.item())
    rollback_pos = post_prefill - 1 if (not no_think and prefill_ids[-1] == tok_table.think_start_id) else post_prefill
    generated: list[int] = []
    span_ids: list[int] = []
    state = init_state
    calls_in_turn, think_tokens, tool_tokens = 0, 0, 0
    tool_exhausted = False
    stop_reason = "max_new_tokens"

    def step_fsm(
        cur_state: str, tok: int, calls: int, think_cnt: int, rb_pos: int
    ) -> tuple[str, int, int, int, str | None, fire.Tensor | None]:
        if cur_state == "AFTER_TOOL_END" and tok == tok_table.assistant_end_id:
            nxt = decode_next_token(model, [tok], cache, act_dtype, device)
            if nxt is None:
                return cur_state, calls, think_cnt, rb_pos, "max_seq_len", None
            generated.append(tok)
            return cur_state, calls, think_cnt, rb_pos, "tool_turn", nxt
        if cur_state == "IN_REPLY" and tok == tok_table.assistant_end_id:
            generated.append(tok)
            if int(cache.cache_seqlens.item()) < cache.max_seq_len:
                decode_next_token(model, [tok], cache, act_dtype, device)
            return cur_state, calls, think_cnt, rb_pos, "assistant_end", None
        if cur_state == "POST_THINK" and tok == tok_table.tool_start_id:
            rb_pos = int(cache.cache_seqlens.item())
        nxt = decode_next_token(model, [tok], cache, act_dtype, device)
        if nxt is None:
            return cur_state, calls, think_cnt, rb_pos, "max_seq_len", None
        generated.append(tok)
        if cur_state == "IN_THINK":
            return ("POST_THINK", calls, think_cnt, rb_pos, None, nxt) if tok == tok_table.think_end_id else ("IN_THINK", calls, think_cnt + 1, rb_pos, None, nxt)
        if cur_state == "POST_THINK":
            return ("IN_TOOL", calls + 1, think_cnt, rb_pos, None, nxt) if tok == tok_table.tool_start_id else ("IN_REPLY", calls, think_cnt, rb_pos, None, nxt)
        if cur_state == "IN_TOOL":
            return ("AFTER_TOOL_END", calls, think_cnt, rb_pos, None, nxt) if tok == tok_table.tool_end_id else ("IN_TOOL", calls, think_cnt, rb_pos, None, nxt)
        if cur_state == "AFTER_TOOL_END":
            return "IN_TOOL", calls + 1, think_cnt, rb_pos, None, nxt
        return "IN_REPLY", calls, think_cnt, rb_pos, None, nxt

    bounded_tool = max_tool_tokens < max_new_tokens
    for step_idx in range(max_new_tokens):
        rem = max_new_tokens - step_idx
        if (state == "IN_TOOL" and (tool_tokens >= max_tool_tokens or (bounded_tool and rem <= 2))) or (state in ("POST_THINK", "AFTER_TOOL_END") and bounded_tool and rem <= 3):
            tool_exhausted = True
        min_think = (not no_think) and think_tokens == 0 and max_think_tokens > 0 and rem > 1
        masked = apply_allowlist_and_penalties(
            logits, state, tools_enabled=tools_enabled, no_think=no_think,
            think_budget_exhausted=(think_tokens >= max_think_tokens), calls_in_turn=calls_in_turn,
            generated_ids=span_ids, repetition_penalty=repetition_penalty, presence_penalty=presence_penalty,
            max_parallel_calls=max_parallel_calls, frequency_penalty=frequency_penalty, tool_budget_exhausted=tool_exhausted,
            min_think_unmet=min_think, no_repeat_ngram_size=no_repeat_ngram_size,
        )
        eff_temp = 0.0 if state == "AFTER_TOOL_END" else temperature
        tok = sample_next_token(masked, temperature=eff_temp, top_k=top_k, top_p=top_p)
        prev_state = state
        state, calls_in_turn, think_tokens, rollback_pos, done_reason, next_logits = step_fsm(state, tok, calls_in_turn, think_tokens, rollback_pos)
        if done_reason is not None:
            stop_reason = done_reason
            break
        if prev_state == "IN_TOOL" and tok != tok_table.tool_end_id:
            tool_tokens += 1
        elif tok == tok_table.tool_start_id and not tool_exhausted:
            tool_tokens = 0
        if tok in (tok_table.think_end_id, tok_table.tool_start_id, tok_table.tool_end_id):
            span_ids.clear()
        elif tok >= tok_table.content_min_id:
            span_ids.append(tok)
        logits = next_logits

    rolled_back = False
    if stop_reason != "tool_turn" and state in ("IN_THINK", "IN_TOOL", "AFTER_TOOL_END"):
        cache.cache_seqlens.copy_(fire.tensor([rollback_pos], dtype="i32", device=str(cache.cache_seqlens.device)))
        rolled_back = True
    return {"tokens": generated, "state": state, "stop_reason": stop_reason, "rolled_back": rolled_back}

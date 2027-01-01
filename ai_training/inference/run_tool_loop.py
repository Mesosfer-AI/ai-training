"""Run the Stage 4 multi-round KV-cache inference and zero-RCE offline tool loop."""

from __future__ import annotations

import json
from typing import Any

from tokenizers import Tokenizer

from ai_training.inference.allocate_kv_cache import allocate_kv_cache
from ai_training.inference.format_chat_prompt import format_chat_prompt
from ai_training.inference.generate_turn import generate_turn
from ai_training.inference.parse_tool_calls import parse_tool_calls
from ai_training.model.llm_model import FireLLM
from ai_training.sandbox.dispatch_tool_call import DEFAULT_TOOLS, dispatch_tool_call
from ai_training.tokenizer.encode_plain_text import encode_plain_text
from ai_training.types.special_tokens import SpecialTokenTable


def run_tool_loop(
    model: FireLLM, tokenizer: Tokenizer, prompt: str, act_dtype: str, device: str,
    max_seq_len: int = 512, max_new_tokens: int = 128, no_think: bool = False,
    tools_enabled: bool = False, temperature: float = 0.0, max_tool_rounds: int = 8,
    max_parallel_calls: int = 8, top_k: int = 0, top_p: float = 1.0,
    repetition_penalty: float = 1.0, presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0, max_think_tokens: int | None = None,
    max_tool_tokens: int | None = None, no_repeat_ngram_size: int = 0,
) -> dict[str, Any]:
    if max_tool_rounds < 0 or max_parallel_calls < 1:
        raise ValueError("max_tool_rounds must be >= 0 and max_parallel_calls >= 1")
    if any(v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0) for v in (max_think_tokens, max_tool_tokens)):
        raise ValueError(f"max_think_tokens and max_tool_tokens must be None or ints >= 0, got {(max_think_tokens, max_tool_tokens)!r}")
    if isinstance(no_repeat_ngram_size, bool) or not isinstance(no_repeat_ngram_size, int) or no_repeat_ngram_size < 0 or no_repeat_ngram_size == 1:
        raise ValueError(f"no_repeat_ngram_size must be 0 or an int >= 2, got {no_repeat_ngram_size!r}")

    tok_table = SpecialTokenTable()
    cache = allocate_kv_cache(model.cfg, max_seq_len=max_seq_len, device=device, dtype=act_dtype, batch_size=1)
    tools = DEFAULT_TOOLS if tools_enabled else None
    prefill_ids = format_chat_prompt(prompt, tokenizer, no_think=no_think, tools=tools, tokens=tok_table)
    if no_think or max_new_tokens == 0:
        eff_max_think = 0
    elif max_think_tokens is None:
        eff_max_think = min(1024, max(max_new_tokens // (3 if tools_enabled else 2), 1))
    else:
        eff_max_think = int(max_think_tokens)
    think_res, frame_res = (0 if no_think else min(eff_max_think, max_new_tokens // 2)), (3 if no_think else 4)
    eff_max_tool = (0 if max_new_tokens == 0 else min(128, max(max_new_tokens - think_res - frame_res, 1))) if max_tool_tokens is None else int(max_tool_tokens)

    def extract_think_and_tail(turn_tokens: list[int]) -> tuple[str, list[int]]:
        if no_think:
            return "", turn_tokens
        if tok_table.think_end_id not in turn_tokens:
            return "", []
        end_idx = turn_tokens.index(tok_table.think_end_id)
        think_ids = [t for t in turn_tokens[:end_idx] if t >= tok_table.content_min_id]
        return tokenizer.decode(think_ids, skip_special_tokens=False), turn_tokens[end_idx + 1 :]

    def build_signature(calls: list[dict[str, object]]) -> tuple[str, ...]:
        parts: list[str] = []
        for call in calls:
            name, args = str(call.get("name", "unknown")), call.get("arguments")
            parts.append(f"{name}:{json.dumps(args, sort_keys=True, allow_nan=False)}" if isinstance(args, dict) else "ERROR:malformed_json")
        return tuple(parts)

    def run_batch(calls: list[dict[str, object]], log: list[dict[str, Any]]) -> list[int]:
        next_ids: list[int] = []
        for call in calls:
            env = dispatch_tool_call(call)
            rec: dict[str, Any] = dict(env)
            if "arguments" in call:
                rec["arguments"] = call["arguments"]
            log.append(rec)
            payload = json.dumps(env, sort_keys=True, allow_nan=False)
            next_ids.extend([tok_table.output_start_id, *encode_plain_text(tokenizer, payload), tok_table.output_end_id])
        opener = [tok_table.assistant_start_id, tok_table.think_start_id] + ([tok_table.think_end_id] if no_think else [])
        next_ids.extend(opener)
        return next_ids

    tool_rounds, reply, stop_reason = 0, "", "max_tool_rounds"
    tool_calls: list[dict[str, Any]] = []
    think_parts: list[str] = []
    prev_sig: tuple[str, ...] | None = None

    for _ in range(max_tool_rounds + 1):
        turn = generate_turn(
            model, tokenizer, cache, prefill_ids, act_dtype=act_dtype, device=device,
            tools_enabled=tools_enabled, no_think=no_think, max_new_tokens=max_new_tokens,
            max_think_tokens=eff_max_think, temperature=temperature, top_k=top_k, top_p=top_p,
            repetition_penalty=repetition_penalty, presence_penalty=presence_penalty,
            max_parallel_calls=max_parallel_calls, frequency_penalty=frequency_penalty,
            max_tool_tokens=eff_max_tool, no_repeat_ngram_size=no_repeat_ngram_size,
        )
        if turn["state"] == "AFTER_TOOL_END" and turn["stop_reason"] == "tool_turn":
            if tool_rounds >= max_tool_rounds:
                stop_reason = "max_tool_rounds"
                break
            parsed = parse_tool_calls(turn["tokens"], tokenizer, tokens=tok_table)
            sig = build_signature(parsed)
            is_dup = prev_sig is not None and (sig == prev_sig or ("ERROR:malformed_json" in prev_sig and "ERROR:malformed_json" in sig))
            if is_dup:
                stop_reason = "duplicate_tool_call"
                break
            prev_sig = sig
            think_text, _ = extract_think_and_tail(turn["tokens"])
            if think_text:
                think_parts.append(think_text)
            prefill_ids = run_batch(parsed, tool_calls)
            tool_rounds += 1
            continue
        if not turn["rolled_back"]:
            think_text, tail = extract_think_and_tail(turn["tokens"])
            if think_text:
                think_parts.append(think_text)
            if turn["state"] == "IN_REPLY":
                reply = tokenizer.decode([t for t in tail if t >= tok_table.content_min_id], skip_special_tokens=False)
        stop_reason = str(turn["stop_reason"])
        break

    return {"reply": reply, "think": "\n".join(think_parts), "tool_rounds": tool_rounds, "tool_calls": tool_calls, "stop_reason": stop_reason}

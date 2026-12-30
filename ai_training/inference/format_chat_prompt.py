"""Format a Stage 4 user prompt using the exact Stage 3 EBNF special-token framing."""

from __future__ import annotations

import json

from tokenizers import Tokenizer

from ai_training.tokenizer.encode_plain_text import encode_plain_text
from ai_training.types.special_tokens import SpecialTokenTable


def format_chat_prompt(
    prompt: str,
    tokenizer: Tokenizer,
    no_think: bool = False,
    tools: list[dict[str, object]] | None = None,
    system_prompt: str = "You are a helpful assistant.",
    tokens: SpecialTokenTable | None = None,
) -> list[int]:
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a str")
    if not isinstance(system_prompt, str):
        raise TypeError("system_prompt must be a str")

    tok_table = tokens if tokens is not None else SpecialTokenTable()
    mode_str = "no_think" if no_think else "think"
    sys_text = f"mode: {mode_str}\n{system_prompt}"

    ids: list[int] = [tok_table.bos_id, tok_table.system_start_id, *encode_plain_text(tokenizer, sys_text)]
    if tools:
        tools_json = json.dumps(tools, sort_keys=True, allow_nan=False)
        ids.extend([tok_table.tool_def_start_id, *encode_plain_text(tokenizer, tools_json), tok_table.tool_def_end_id])
    ids.append(tok_table.system_end_id)
    ids.extend([tok_table.user_start_id, *encode_plain_text(tokenizer, prompt), tok_table.user_end_id])

    if no_think:
        ids.extend([tok_table.assistant_start_id, tok_table.think_start_id, tok_table.think_end_id])
    else:
        ids.extend([tok_table.assistant_start_id, tok_table.think_start_id])
    return ids

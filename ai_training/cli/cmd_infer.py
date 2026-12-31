"""Load a safetensors FireLLM checkpoint and run Stage 4 KV-cache tool-loop inference."""

from __future__ import annotations

import argparse
import json

from ai_training.checkpoint.load_inference_bundle import load_inference_bundle
from ai_training.inference.format_chat_prompt import format_chat_prompt
from ai_training.inference.run_tool_loop import DEFAULT_TOOLS, run_tool_loop


def cmd_infer(args: argparse.Namespace) -> int:
    if isinstance(args.max_new_tokens, bool) or args.max_new_tokens < 0:
        raise ValueError(f"--max-new-tokens must be >= 0, got {args.max_new_tokens!r}")

    model, _, tokenizer, device, act_dtype = load_inference_bundle(args.checkpoint, args.tokenizer)

    tools = DEFAULT_TOOLS if args.tools else None
    prompt_ids = format_chat_prompt(args.prompt, tokenizer, no_think=bool(args.no_think), tools=tools)
    headroom = 512 if args.tools else 128
    needed = len(prompt_ids) + int(args.max_new_tokens) + headroom
    aligned = ((needed + 31) // 32) * 32
    max_seq_len = min(max(512, aligned), 16384)

    result = run_tool_loop(
        model,
        tokenizer,
        args.prompt,
        act_dtype=act_dtype,
        device=device,
        max_seq_len=max_seq_len,
        max_new_tokens=int(args.max_new_tokens),
        no_think=bool(args.no_think),
        tools_enabled=bool(args.tools),
    )
    print(json.dumps(result, sort_keys=True))
    return 0

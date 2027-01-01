"""Load a safetensors FireLLM checkpoint and run Stage 4 KV-cache tool-loop inference."""

from __future__ import annotations

import argparse
import json
import math

from ai_training.checkpoint.load_inference_bundle import load_inference_bundle
from ai_training.inference.format_chat_prompt import format_chat_prompt
from ai_training.inference.run_tool_loop import DEFAULT_TOOLS, run_tool_loop


def cmd_infer(args: argparse.Namespace) -> int:
    max_new_raw = args.max_new_tokens
    if isinstance(max_new_raw, bool) or not isinstance(max_new_raw, int) or max_new_raw < 0:
        raise ValueError(f"--max-new-tokens must be >= 0, got {max_new_raw!r}")
    raw_temp = getattr(args, "temperature", None)
    temperature = (0.7 if args.no_think else 0.6) if raw_temp is None else raw_temp
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"--temperature must be finite and >= 0, got {temperature!r}")
    raw_top_k = getattr(args, "top_k", 20)
    top_k = 20 if raw_top_k is None else raw_top_k
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f"--top-k must be an int >= 0, got {top_k!r}")
    raw_top_p = getattr(args, "top_p", None)
    top_p = (0.9 if args.no_think else 0.95) if raw_top_p is None else raw_top_p
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError(f"--top-p must be finite in (0, 1], got {top_p!r}")
    rep_pen = getattr(args, "repetition_penalty", 1.1)
    if isinstance(rep_pen, bool) or not isinstance(rep_pen, (int, float)) or not math.isfinite(rep_pen) or rep_pen <= 0.0:
        raise ValueError(f"--repetition-penalty must be finite and > 0, got {rep_pen!r}")
    freq_pen = getattr(args, "frequency_penalty", 0.25)
    if isinstance(freq_pen, bool) or not isinstance(freq_pen, (int, float)) or not math.isfinite(freq_pen) or freq_pen < 0.0:
        raise ValueError(f"--frequency-penalty must be finite and >= 0, got {freq_pen!r}")
    max_think = getattr(args, "max_think_tokens", None)
    if max_think is not None and (isinstance(max_think, bool) or not isinstance(max_think, int) or max_think < 0):
        raise ValueError(f"--max-think-tokens must be an int >= 0, got {max_think!r}")

    model, _, tokenizer, device, act_dtype = load_inference_bundle(args.checkpoint, args.tokenizer)

    tools = DEFAULT_TOOLS if args.tools else None
    prompt_ids = format_chat_prompt(args.prompt, tokenizer, no_think=bool(args.no_think), tools=tools)
    max_new = int(max_new_raw)
    eff_max_think = (0 if max_new == 0 else min(1024, max(max_new // (3 if args.tools else 2), 1))) if max_think is None else int(max_think)
    headroom = 512 if args.tools else 128
    needed = len(prompt_ids) + max_new * (3 if args.tools else 1) + headroom
    aligned = ((needed + 31) // 32) * 32
    max_seq_len = min(max(512, aligned), 16384)

    result = run_tool_loop(
        model, tokenizer, args.prompt, act_dtype=act_dtype, device=device,
        max_seq_len=max_seq_len, max_new_tokens=max_new, no_think=bool(args.no_think),
        tools_enabled=bool(args.tools), temperature=float(temperature), top_k=int(top_k),
        top_p=float(top_p), repetition_penalty=float(rep_pen),
        frequency_penalty=float(freq_pen), max_think_tokens=eff_max_think,
        no_repeat_ngram_size=4,
    )
    print(json.dumps(result, sort_keys=True))
    return 0

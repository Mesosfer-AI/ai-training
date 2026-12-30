"""Load a safetensors FireLLM checkpoint and run Stage 4 KV-cache tool-loop inference."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import fire
from tokenizers import Tokenizer

from ai_training.checkpoint.load_safetensors_model import load_safetensors_model
from ai_training.inference.format_chat_prompt import format_chat_prompt
from ai_training.inference.run_tool_loop import DEFAULT_TOOLS, run_tool_loop
from ai_training.model.llm_model import FireLLM
from ai_training.types.model_config import ModelConfig


def cmd_infer(args: argparse.Namespace) -> int:
    if isinstance(args.max_new_tokens, bool) or args.max_new_tokens < 0:
        raise ValueError(f"--max-new-tokens must be >= 0, got {args.max_new_tokens!r}")

    ckpt_dir = Path(args.checkpoint)
    config_path = ckpt_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")

    raw_cfg: Any = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise ValueError("Invalid config.json: expected JSON object")
    if raw_cfg.get("schema_version") != 1 or isinstance(raw_cfg.get("schema_version"), bool):
        raise ValueError(f"Unsupported schema_version: {raw_cfg.get('schema_version')!r}")
    if raw_cfg.get("special_token_version") != 1 or isinstance(raw_cfg.get("special_token_version"), bool):
        raise ValueError(f"Unsupported special_token_version: {raw_cfg.get('special_token_version')!r}")

    valid_fields = {f.name for f in dataclasses.fields(ModelConfig)}
    model_cfg = ModelConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})

    tokenizer = Tokenizer.from_file(args.tokenizer)
    if tokenizer.get_vocab_size() > model_cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab ({tokenizer.get_vocab_size()}) exceeds model vocab ({model_cfg.vocab_size})"
        )

    device = "cuda:0" if fire.cuda.is_available() else "cpu"
    act_dtype = "f32" if device == "cpu" else ("bf16" if fire.cuda.is_bf16_supported() else "f16")

    model = FireLLM(model_cfg, device=device)
    load_safetensors_model(model, ckpt_dir, target_dtype=act_dtype)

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

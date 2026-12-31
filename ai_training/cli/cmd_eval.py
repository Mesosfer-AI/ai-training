"""Run standalone Stage 1-3 checkpoint evaluation and emit JSON metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_training.checkpoint.load_inference_bundle import load_inference_bundle
from ai_training.cli.cmd_train import STAGE_DEFAULTS
from ai_training.configs.load_mix_config import load_mix_config
from ai_training.eval.atomic_write_text import atomic_write_text
from ai_training.eval.build_eval_batches import build_eval_batches
from ai_training.eval.evaluate_stage import evaluate_stage


def cmd_eval(args: argparse.Namespace) -> int:
    if args.stage not in STAGE_DEFAULTS:
        raise ValueError(f"Unsupported stage: {args.stage!r}")
    if isinstance(args.eval_batches, bool) or not isinstance(args.eval_batches, int) or int(args.eval_batches) < 1:
        raise ValueError(f"--eval-batches must be >= 1, got {args.eval_batches!r}")
    if args.seq_len is not None and (isinstance(args.seq_len, bool) or not isinstance(args.seq_len, int)):
        raise ValueError(f"--seq-len must be an int, got {args.seq_len!r}")
    if args.output_json is not None and (not isinstance(args.output_json, (str, Path)) or not str(args.output_json).strip()):
        raise ValueError("--output-json must be a non-empty path")

    seq_len = int(STAGE_DEFAULTS[args.stage]["seq_len"]) if args.seq_len is None else int(args.seq_len)
    if seq_len <= 0 or seq_len % 32 != 0:
        raise ValueError(f"--seq-len must be a positive multiple of 32, got {seq_len}")

    mix_cfg = load_mix_config(args.mix_config)
    if mix_cfg.stage != args.stage:
        raise ValueError(f"Mix stage {mix_cfg.stage!r} does not match --stage {args.stage!r}")

    model, model_cfg, tokenizer, device, act_dtype = load_inference_bundle(args.checkpoint, args.tokenizer)
    batches = build_eval_batches(args.stage, mix_cfg, tokenizer, seq_len, int(args.eval_batches))
    report = evaluate_stage(model, model_cfg, batches, tokenizer, args.stage, act_dtype, device)

    if args.output_json is not None:
        atomic_write_text(args.output_json, json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n")

    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return 0

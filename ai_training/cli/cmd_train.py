"""Dispatch unified Stage 1-3 training runs with validated stage defaults and scale presets."""

from __future__ import annotations

import argparse
import json
import sys

from ai_training.configs.get_scale_data_budget import get_scale_data_budget
from ai_training.configs.get_scale_preset import get_scale_preset
from ai_training.trainer.run_training_stage import run_training_stage
from ai_training.types.train_config import TrainConfig

STAGE_DEFAULTS: dict[str, dict[str, float | int]] = {
    "pretrain": {"seq_len": 4096, "muon_lr": 1e-3, "adamw_lr": 3e-4, "warmup_ratio": 0.02, "fim_prob": 0.4},
    "midtrain": {"seq_len": 8192, "muon_lr": 1e-3, "adamw_lr": 3e-4, "warmup_ratio": 0.02, "fim_prob": 0.15},
    "sft": {"seq_len": 8192, "muon_lr": 8e-5, "adamw_lr": 6e-5, "warmup_ratio": 0.05, "fim_prob": 0.0},
}


def cmd_train(args: argparse.Namespace) -> int:
    if args.stage not in STAGE_DEFAULTS:
        raise ValueError(f"Unsupported stage: {args.stage!r}")
    if args.init_from is not None and args.resume is not None:
        raise ValueError("--init-from and --resume are mutually exclusive")

    defaults = STAGE_DEFAULTS[args.stage]
    seq_len = int(defaults["seq_len"]) if args.seq_len is None else int(args.seq_len)
    if seq_len <= 0 or seq_len % 32 != 0:
        raise ValueError(f"--seq-len must be a positive multiple of 32, got {seq_len}")

    micro_bs = getattr(args, "micro_batch_size", 1)
    if isinstance(micro_bs, bool) or not isinstance(micro_bs, int) or micro_bs < 1:
        raise ValueError(f"--micro-batch-size must be an int >= 1, got {micro_bs!r}")

    model_cfg = get_scale_preset(args.scale)
    budget = get_scale_data_budget(args.scale)
    grad_ckpt = (seq_len >= 8192) if args.grad_checkpointing is None else bool(args.grad_checkpointing)
    raw_gbs = budget["sft_global_batch_tokens" if args.stage == "sft" else "global_batch_tokens"]
    global_batch_tokens = max(raw_gbs, seq_len)
    if micro_bs * seq_len > global_batch_tokens:
        raise ValueError(f"--micro-batch-size * --seq-len ({micro_bs * seq_len}) exceeds global_batch_tokens ({global_batch_tokens})")

    max_tokens = args.max_tokens
    if args.max_steps is None and max_tokens is None:
        max_tokens = budget[f"{args.stage}_tokens"]
        if args.resume is not None:
            print(
                f"Notice: --resume without --max-steps or --max-tokens defaults to scale budget max_tokens={max_tokens}",
                file=sys.stderr,
            )

    train_cfg = TrainConfig(
        stage=args.stage,
        scale=args.scale,
        mix_config_path=args.mix_config,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        seq_len=seq_len,
        global_batch_tokens=global_batch_tokens,
        micro_batch_size=micro_bs,
        max_tokens=max_tokens,
        max_steps=args.max_steps,
        optimizer=args.optimizer,
        muon_lr=float(defaults["muon_lr"]),
        adamw_lr=float(defaults["adamw_lr"]),
        warmup_ratio=float(defaults["warmup_ratio"]),
        fim_prob=float(defaults["fim_prob"]),
        export_dtype=args.export_dtype,
        init_from=args.init_from,
        resume=args.resume,
        grad_checkpointing=grad_ckpt,
        save_every_steps=args.save_every_steps,
        val_mix_config_path=args.val_mix_config,
        eval_every_steps=args.eval_every_steps,
        eval_batches=args.eval_batches,
    )
    summary = run_training_stage(train_cfg, model_cfg, log_stream=sys.stderr)
    print(json.dumps(summary, allow_nan=False, sort_keys=True))
    return 0

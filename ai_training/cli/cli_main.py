"""Parse unified 4-stage train, eval, and infer CLI arguments and dispatch handlers."""

from __future__ import annotations

import argparse

from ai_training.cli.cmd_eval import cmd_eval
from ai_training.cli.cmd_infer import cmd_infer
from ai_training.cli.cmd_train import cmd_train
from ai_training.configs.get_scale_preset import SCALE_PRESETS

SCALE_CHOICES = tuple(SCALE_PRESETS)


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ai_training.cli",
        description="Unified 4-stage Fire-AI LLM training, evaluation, and lightweight inference CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="Run Stage 1 pretrain, Stage 2 midtrain, or Stage 3 sft.")
    train_p.add_argument("--stage", choices=("pretrain", "midtrain", "sft"), required=True)
    train_p.add_argument("--scale", choices=SCALE_CHOICES, default="1b")
    train_p.add_argument("--mix-config", type=str, required=True)
    train_p.add_argument("--tokenizer", type=str, required=True)
    train_p.add_argument("--output-dir", type=str, required=True)
    train_p.add_argument("--max-tokens", type=int, default=None)
    train_p.add_argument("--max-steps", type=int, default=None)
    train_p.add_argument("--seq-len", type=int, default=None)
    train_p.add_argument("--micro-batch-size", type=int, default=1, help="Sequences per micro-batch before gradient accumulation.")
    train_p.add_argument("--optimizer", choices=("muon-adamw", "adamw"), default="muon-adamw")
    train_p.add_argument("--export-dtype", choices=("bf16", "f32"), default="bf16")
    train_p.add_argument("--init-from", type=str, default=None)
    train_p.add_argument("--resume", type=str, default=None)
    train_p.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    train_p.add_argument(
        "--save-every-steps",
        type=int,
        default=100,
        help="Save rolling checkpoint every N steps (0 disables periodic saves; triggers validation when --val-mix-config is set).",
    )
    train_p.add_argument("--val-mix-config", type=str, default=None)
    train_p.add_argument(
        "--eval-every-steps",
        type=int,
        default=0,
        help="Additional periodic validation cadence in steps (0 relies on checkpoint and final-step validation).",
    )
    train_p.add_argument("--eval-batches", type=int, default=4, help="Validation sequences evaluated per source.")

    eval_p = subparsers.add_parser("eval", help="Evaluate Stage 1 pretrain, Stage 2 midtrain, or Stage 3 sft checkpoint.")
    eval_p.add_argument("--stage", choices=("pretrain", "midtrain", "sft"), required=True)
    eval_p.add_argument("--checkpoint", type=str, required=True)
    eval_p.add_argument("--mix-config", type=str, required=True)
    eval_p.add_argument("--tokenizer", type=str, required=True)
    eval_p.add_argument("--seq-len", type=int, default=None)
    eval_p.add_argument("--eval-batches", type=int, default=4, help="Validation sequences evaluated per source.")
    eval_p.add_argument("--output-json", type=str, default=None)

    infer_p = subparsers.add_parser("infer", help="Run Stage 4 KV-cache decoding and offline tool-loop inference.")
    infer_p.add_argument("--checkpoint", type=str, required=True)
    infer_p.add_argument("--tokenizer", type=str, required=True)
    infer_p.add_argument("--prompt", type=str, required=True)
    infer_p.add_argument("--no-think", action="store_true")
    infer_p.add_argument("--tools", action="store_true")
    infer_p.add_argument("--max-new-tokens", type=int, default=128)
    infer_p.add_argument("--temperature", type=float, default=None)
    infer_p.add_argument("--top-k", type=int, default=20)
    infer_p.add_argument("--top-p", type=float, default=None)
    infer_p.add_argument("--repetition-penalty", type=float, default=1.1)
    infer_p.add_argument("--frequency-penalty", type=float, default=0.25)
    infer_p.add_argument("--max-think-tokens", type=int, default=None)

    args = parser.parse_args(argv)
    if args.command == "train":
        return cmd_train(args)
    if args.command == "eval":
        return cmd_eval(args)
    if args.command == "infer":
        return cmd_infer(args)
    raise ValueError(f"Unsupported command: {args.command!r}")

"""CLI entrypoint for curating benchmark-clean multi-stage Parquet datasets and optional BPE tokenizer."""

from __future__ import annotations

import argparse
import json

from ai_training.configs.get_scale_preset import SCALE_PRESETS
from ai_training.data.run_dataset_curation import run_dataset_curation


def prepare_dataset_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Curate multi-stage train/val Parquet datasets and optional BPE tokenizer.")
    parser.add_argument("--scale", choices=tuple(SCALE_PRESETS), default="1b", help="Model scale preset (default: 1b).")
    parser.add_argument("--lang", choices=("en_id", "en_code"), default="en_id", help="Language mixture profile (default: en_id).")
    parser.add_argument("--stages", choices=("all", "pretrain", "midtrain", "sft"), default="all", help="Stages to curate (default: all).")
    parser.add_argument("--data-dir", type=str, default="data", help="Destination dataset root directory (default: data).")
    parser.add_argument("--budget-ratio", type=float, default=1.0, help="Fraction of scale token budget in (0, 1] (default: 1.0).")
    parser.add_argument("--tokenizer-out", type=str, default=None, help="Optional output path to train Stage 1 BPE tokenizer.json.")
    parser.add_argument("--vocab-size", type=int, default=65536, help="BPE vocabulary size when --tokenizer-out is set (default: 65536).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic curation seed (default: 42).")
    parser.add_argument("--overwrite", action="store_true", help="Reset prior curation state and shards for selected stages.")
    args = parser.parse_args(argv)

    summary = run_dataset_curation(
        args.scale,
        lang=args.lang,
        stages=args.stages,
        data_dir=args.data_dir,
        budget_ratio=args.budget_ratio,
        tokenizer_out=args.tokenizer_out,
        vocab_size=args.vocab_size,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(prepare_dataset_cli())

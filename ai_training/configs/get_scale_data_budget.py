"""Resolve Chinchilla-aware 95/5 token budgets and global batch sizes across --scale presets."""

from __future__ import annotations

from ai_training.configs.get_scale_preset import SCALE_PRESETS

SCALE_VAL_BUDGETS: dict[str, tuple[int, int, int, int, int]] = {
    "tiny": (65_536, 16_384, 23_000_000, 3_000_000, 1_000_000),
    "1b": (524_288, 32_768, 1_300_000_000, 150_000_000, 3_000_000),
    "3b": (1_048_576, 65_536, 3_800_000_000, 450_000_000, 6_000_000),
    "7b": (2_097_152, 131_072, 9_000_000_000, 1_000_000_000, 10_000_000),
    "14b": (4_194_304, 196_608, 18_000_000_000, 2_000_000_000, 15_000_000),
    "1b-moe": (524_288, 32_768, 1_500_000_000, 180_000_000, 3_000_000),
    "3b-moe": (1_048_576, 65_536, 4_000_000_000, 450_000_000, 6_000_000),
    "8b-moe": (2_097_152, 131_072, 10_000_000_000, 1_100_000_000, 10_000_000),
}

if set(SCALE_VAL_BUDGETS) != set(SCALE_PRESETS):
    raise RuntimeError("SCALE_VAL_BUDGETS out of sync with SCALE_PRESETS")


def get_scale_data_budget(scale: str = "1b") -> dict[str, int]:
    if not isinstance(scale, str) or scale not in SCALE_VAL_BUDGETS:
        valid = ", ".join(SCALE_VAL_BUDGETS)
        raise ValueError(f"Unknown scale preset {scale!r}; expected one of: {valid}")
    global_batch_tokens, sft_global_batch_tokens, pretrain_val, midtrain_val, sft_val = SCALE_VAL_BUDGETS[scale]
    return {
        "global_batch_tokens": global_batch_tokens,
        "sft_global_batch_tokens": sft_global_batch_tokens,
        "pretrain_tokens": 19 * pretrain_val,
        "pretrain_val_tokens": pretrain_val,
        "midtrain_tokens": 19 * midtrain_val,
        "midtrain_val_tokens": midtrain_val,
        "sft_tokens": 19 * sft_val,
        "sft_val_tokens": sft_val,
    }

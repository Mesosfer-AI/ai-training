"""Warmup-Stable-Decay learning-rate schedule for pretrain, midtrain, and sft stages."""

from __future__ import annotations

import math


def wsd_lr_schedule(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    stage: str,
) -> float:
    if stage not in ("pretrain", "midtrain", "sft"):
        raise ValueError(f"Unsupported stage: {stage}")
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")

    if warmup_steps > 0 and step < warmup_steps:
        return float(peak_lr) * float(step + 1) / float(warmup_steps)
    if stage == "pretrain":
        return float(peak_lr)

    rem_steps = max(total_steps - warmup_steps, 0)
    stable_steps = int(rem_steps * 0.20) if stage == "sft" else 0
    decay_start = warmup_steps + stable_steps
    if step < decay_start:
        return float(peak_lr)
    if step >= total_steps:
        return 0.0
    decay_steps = max(total_steps - decay_start, 1)
    progress = min(max(float(step - decay_start) / float(decay_steps), 0.0), 1.0)
    return float(peak_lr) * (1.0 - math.sqrt(progress))

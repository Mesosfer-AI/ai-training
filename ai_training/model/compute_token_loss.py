"""Compute chunked FP32 summed linear cross-entropy loss with ignore_index=-100."""

from __future__ import annotations

import fire
import fire.nn.functional as F


def compute_token_loss(
    h_final: fire.Tensor,
    head_weight: fire.Tensor,
    targets: fire.Tensor,
    chunk_size: int = 512,
) -> fire.Tensor:
    flat_h = h_final.reshape(-1, int(h_final.shape[-1]))
    h_f32 = flat_h if flat_h.dtype == "f32" else flat_h.to(dtype="f32")
    w_f32 = head_weight if head_weight.dtype == "f32" else head_weight.to(dtype="f32")
    flat_targets = targets.reshape(-1)
    return F.linear_cross_entropy(
        h_f32,
        w_f32,
        flat_targets,
        ignore_index=-100,
        reduction="sum",
        chunk_size=chunk_size,
    )

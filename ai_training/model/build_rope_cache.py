"""Build cached half-split RoPE cosine and sine tables in FP32 and cast to target dtype."""

from __future__ import annotations

import math

import fire


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: str,
    dtype: str,
) -> tuple[fire.Tensor, fire.Tensor]:
    if seq_len <= 0 or head_dim <= 0 or head_dim % 2 != 0 or theta <= 0.0:
        raise ValueError(f"Invalid RoPE args: seq_len={seq_len}, head_dim={head_dim}, theta={theta}")
    with fire.no_grad():
        half = head_dim // 2
        idx = fire.arange(0, half, dtype="f32", device=device)
        inv_freq = (idx * (-2.0 * math.log(theta) / float(head_dim))).exp()
        pos = fire.arange(0, seq_len, dtype="f32", device=device)
        angles = pos.unsqueeze(1) * inv_freq.unsqueeze(0)
        cos = angles.cos().unsqueeze(0).unsqueeze(2)
        sin = angles.sin().unsqueeze(0).unsqueeze(2)
        if dtype != "f32":
            cos = cos.to(dtype=dtype)
            sin = sin.to(dtype=dtype)
    return (cos, sin)

"""Quintic Newton-Schulz orthogonalization with f32 Frobenius pre-normalization."""

from __future__ import annotations

import fire


def newton_schulz5(
    grad: fire.Tensor,
    steps: int = 5,
    compute_dtype: str = "f32",
) -> fire.Tensor:
    if grad.ndim != 2:
        raise ValueError(f"newton_schulz5 requires a 2D tensor, got ndim={grad.ndim}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if compute_dtype not in ("f32", "bf16", "f16"):
        raise ValueError(f"Unsupported compute_dtype: {compute_dtype}")

    g_f32 = grad.to(dtype="f32")
    x = g_f32 / (g_f32.vector_norm() + 1e-7)
    if compute_dtype != "f32":
        x = x.to(dtype=compute_dtype)

    transposed = int(x.shape[0]) > int(x.shape[1])
    if transposed:
        x = x.transpose(0, 1)

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        a_mat = x @ x.transpose(0, 1)
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.transpose(0, 1)
    return x if str(x.dtype) == "f32" else x.to(dtype="f32")

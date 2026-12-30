"""Dense SwiGLU feed-forward network with strict weight-dtype mixed-precision dispatch."""

from __future__ import annotations

import math

import fire
import fire.nn.functional as F

from ai_training.types.model_config import ModelConfig


class DenseSwiGLU(fire.nn.Module):
    def __init__(self, cfg: ModelConfig, device: str = "cpu") -> None:
        super().__init__()
        std = 0.02
        down_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        if device == "meta":
            gu = fire.empty((2 * cfg.d_ff, cfg.dim), dtype="f32", device=device)
            dn = fire.empty((cfg.dim, cfg.d_ff), dtype="f32", device=device)
        else:
            gu = fire.randn((2 * cfg.d_ff, cfg.dim), dtype="f32", device=device) * std
            dn = fire.randn((cfg.dim, cfg.d_ff), dtype="f32", device=device) * down_std
        self.w_gate_up = fire.nn.Parameter(gu)
        self.w_down = fire.nn.Parameter(dn)

    def forward(self, x: fire.Tensor, act_dtype: str) -> fire.Tensor:
        if self.w_gate_up.dtype == "f32" and act_dtype != "f32":
            proj = F.linear_fp32_grad(x, self.w_gate_up)
        else:
            proj = F.linear(x, self.w_gate_up)
        gate, up = proj.chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        if self.w_down.dtype == "f32" and act_dtype != "f32":
            return F.linear_fp32_grad(hidden, self.w_down)
        return F.linear(hidden, self.w_down)

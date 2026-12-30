"""Pre-norm Transformer block switching DenseSwiGLU vs FineGrainedMoE from ModelConfig."""

from __future__ import annotations

import fire
import fire.nn.functional as F

from ai_training.model.dense_swiglu import DenseSwiGLU
from ai_training.model.fine_grained_moe import FineGrainedMoE
from ai_training.model.gqa_attention import GQAAttention
from ai_training.types.kv_cache_state import KVCacheState
from ai_training.types.model_config import ModelConfig


class TransformerBlock(fire.nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int, device: str = "cpu") -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.rms_norm_eps = cfg.rms_norm_eps
        self.norm1_gamma = fire.nn.Parameter(fire.ones((cfg.dim,), dtype="f32", device=device))
        self.norm2_gamma = fire.nn.Parameter(fire.ones((cfg.dim,), dtype="f32", device=device))
        self.attn = GQAAttention(cfg, layer_idx, device=device)
        self.is_moe = cfg.num_routed_experts > 0 and layer_idx >= cfg.first_k_dense_layers
        self.ffn: fire.nn.Module = (
            FineGrainedMoE(cfg, device=device) if self.is_moe else DenseSwiGLU(cfg, device=device)
        )

    def forward(
        self,
        x: fire.Tensor,
        cos: fire.Tensor,
        sin: fire.Tensor,
        act_dtype: str,
        cache: KVCacheState | None = None,
        nonpad_mask: fire.Tensor | None = None,
    ) -> tuple[fire.Tensor, fire.Tensor | None]:
        g1 = self.norm1_gamma if self.norm1_gamma.dtype == act_dtype else self.norm1_gamma.to(dtype=act_dtype)
        h1 = F.rms_norm(x, g1, eps=self.rms_norm_eps)
        x = x + self.attn(h1, cos, sin, act_dtype, cache=cache)
        g2 = self.norm2_gamma if self.norm2_gamma.dtype == act_dtype else self.norm2_gamma.to(dtype=act_dtype)
        h2 = F.rms_norm(x, g2, eps=self.rms_norm_eps)
        if self.is_moe:
            ffn_out, load_counts = self.ffn(h2, act_dtype, nonpad_mask=nonpad_mask)
            return (x + ffn_out, load_counts)
        return (x + self.ffn(h2, act_dtype), None)

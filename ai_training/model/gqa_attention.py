"""Grouped-Query Attention with 3:1 SWA/Global interleaving, QK-RoPE-RMSNorm, and Qwen3 G1 gate."""

from __future__ import annotations

import math

import fire
import fire.nn.functional as F

from ai_training.types.kv_cache_state import KVCacheState
from ai_training.types.model_config import ModelConfig


class GQAAttention(fire.nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int, device: str = "cpu") -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.rms_norm_eps = cfg.rms_norm_eps
        self.sliding_window = cfg.sliding_window
        self.attn_output_gate = cfg.attn_output_gate
        self.is_global = (
            cfg.swa_ratio == 0
            or (layer_idx + 1) % (cfg.swa_ratio + 1) == 0
            or layer_idx == cfg.n_layers - 1
        )
        q_dim = cfg.n_heads * cfg.head_dim
        kv_dim = cfg.n_kv_heads * cfg.head_dim
        std = 0.02
        out_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        self.w_q = self._make_param((q_dim, cfg.dim), std, device)
        self.w_k = self._make_param((kv_dim, cfg.dim), std, device)
        self.w_v = self._make_param((kv_dim, cfg.dim), std, device)
        self.w_o = self._make_param((cfg.dim, q_dim), out_std, device)
        if cfg.attn_output_gate:
            self.w_gate = self._make_param((cfg.n_heads, cfg.dim), std, device)

    def _make_param(self, shape: tuple[int, ...], std: float, device: str) -> fire.nn.Parameter:
        if device == "meta":
            return fire.nn.Parameter(fire.empty(shape, dtype="f32", device=device))
        return fire.nn.Parameter(fire.randn(shape, dtype="f32", device=device) * std)

    def forward(
        self,
        h_norm: fire.Tensor,
        cos: fire.Tensor,
        sin: fire.Tensor,
        act_dtype: str,
        cache: KVCacheState | None = None,
    ) -> fire.Tensor:
        bsz, seq_len, _ = h_norm.shape
        if self.w_q.dtype == "f32" and act_dtype != "f32":
            q, k, v = F.qkv_linear_fp32_grad(h_norm, self.w_q, self.w_k, self.w_v)
        else:
            q = F.linear(h_norm, self.w_q)
            k = F.linear(h_norm, self.w_k)
            v = F.linear(h_norm, self.w_v)

        q = q.reshape(bsz, seq_len, self.n_heads, self.head_dim)
        k = k.reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = v.reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)

        if cos.ndim == 2 and cache is None:
            cos = cos.unsqueeze(0).unsqueeze(2)
            sin = sin.unsqueeze(0).unsqueeze(2)

        seqlens = cache.cache_seqlens if cache is not None else None
        q, k = F.qk_rope_rms_norm(q, k, cos, sin, eps=self.rms_norm_eps, cache_seqlens=seqlens)

        if cache is None:
            win = None if self.is_global else self.sliding_window
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=True,
                enable_gqa=(self.n_heads != self.n_kv_heads),
                window_size=win,
            ).transpose(1, 2)
        else:
            kv_win = (-1, 0) if self.is_global else (self.sliding_window - 1, 0)
            attn_out = F.flash_attn_with_kvcache(
                q,
                cache.k_caches[self.layer_idx],
                cache.v_caches[self.layer_idx],
                k=k,
                v=v,
                cache_seqlens=cache.cache_seqlens,
                causal=True,
                window_size=kv_win,
            )

        if self.attn_output_gate:
            gate_proj = (
                F.linear_fp32_grad(h_norm, self.w_gate)
                if (self.w_gate.dtype == "f32" and act_dtype != "f32")
                else F.linear(h_norm, self.w_gate)
            )
            attn_out = attn_out * F.sigmoid(gate_proj).unsqueeze(-1)

        merged = attn_out.reshape(bsz, seq_len, self.n_heads * self.head_dim)
        if self.w_o.dtype == "f32" and act_dtype != "f32":
            return F.linear_fp32_grad(merged, self.w_o)
        return F.linear(merged, self.w_o)

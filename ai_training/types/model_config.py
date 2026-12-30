"""Frozen model architecture schema for Dense and Fine-Grained MoE FireLLM presets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    vocab_size: int
    n_layers: int
    dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    tie_word_embeddings: bool
    swa_ratio: int = 3
    sliding_window: int = 2048
    rope_theta_local: float = 10_000.0
    rope_theta_global: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    attn_output_gate: bool = True
    qk_norm: bool = True
    num_routed_experts: int = 0
    num_shared_experts: int = 0
    top_k: int = 0
    d_moe: int = 0
    first_k_dense_layers: int = 0
    schema_version: int = 1
    special_token_version: int = 1

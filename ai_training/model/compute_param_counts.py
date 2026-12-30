"""Compute closed-form total and active parameter counts for any ModelConfig preset."""

from __future__ import annotations

from ai_training.types.model_config import ModelConfig


def compute_param_counts(cfg: ModelConfig) -> tuple[int, int]:
    emb_mult = 1 if cfg.tie_word_embeddings else 2
    p_emb = cfg.vocab_size * cfg.dim * emb_mult + cfg.dim
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    gate_params = cfg.dim * cfg.n_heads if cfg.attn_output_gate else 0
    p_attn = cfg.dim * (q_dim + 2 * kv_dim) + q_dim * cfg.dim + gate_params + 2 * cfg.dim
    p_ffn_dense = 3 * cfg.dim * cfg.d_ff

    if cfg.num_routed_experts > 0:
        n_dense = min(cfg.first_k_dense_layers, cfg.n_layers)
        n_moe = cfg.n_layers - n_dense
        p_ffn_moe_tot = (
            3 * cfg.dim * cfg.d_moe * (cfg.num_routed_experts + cfg.num_shared_experts)
            + cfg.dim * cfg.num_routed_experts
        )
        p_ffn_moe_act = (
            3 * cfg.dim * cfg.d_moe * (cfg.top_k + cfg.num_shared_experts)
            + cfg.dim * cfg.num_routed_experts
        )
    else:
        n_dense = cfg.n_layers
        n_moe = 0
        p_ffn_moe_tot = 0
        p_ffn_moe_act = 0

    total_params = p_emb + n_dense * (p_attn + p_ffn_dense) + n_moe * (p_attn + p_ffn_moe_tot)
    active_params = p_emb + n_dense * (p_attn + p_ffn_dense) + n_moe * (p_attn + p_ffn_moe_act)
    return (total_params, active_params)

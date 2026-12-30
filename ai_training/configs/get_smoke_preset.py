"""Resolve frozen CPU micro-smoke ModelConfig fixtures for Rule 3 Gate 3 tests."""

from __future__ import annotations

from ai_training.types.model_config import ModelConfig

SMOKE_PRESETS: dict[str, ModelConfig] = {
    "smoke-dense": ModelConfig(
        name="smoke-dense",
        vocab_size=512,
        n_layers=2,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        tie_word_embeddings=True,
        swa_ratio=1,
        sliding_window=16,
    ),
    "smoke-moe": ModelConfig(
        name="smoke-moe",
        vocab_size=512,
        n_layers=2,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        tie_word_embeddings=True,
        swa_ratio=1,
        sliding_window=16,
        num_routed_experts=4,
        num_shared_experts=2,
        top_k=2,
        d_moe=32,
        first_k_dense_layers=1,
    ),
}


def get_smoke_preset(variant: str = "smoke-dense") -> ModelConfig:
    if variant not in SMOKE_PRESETS:
        valid = ", ".join(SMOKE_PRESETS)
        raise ValueError(f"Unknown smoke preset {variant!r}; expected one of: {valid}")
    return SMOKE_PRESETS[variant]

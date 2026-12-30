"""Resolve frozen production ModelConfig presets across Dense and MoE --scale tiers."""

from __future__ import annotations

from ai_training.types.model_config import ModelConfig

SCALE_PRESETS: dict[str, ModelConfig] = {
    "tiny": ModelConfig(
        name="tiny",
        vocab_size=65536,
        n_layers=4,
        dim=256,
        n_heads=2,
        n_kv_heads=1,
        head_dim=128,
        d_ff=768,
        tie_word_embeddings=True,
    ),
    "1b": ModelConfig(
        name="1b",
        vocab_size=65536,
        n_layers=20,
        dim=2048,
        n_heads=16,
        n_kv_heads=4,
        head_dim=128,
        d_ff=5376,
        tie_word_embeddings=True,
    ),
    "3b": ModelConfig(
        name="3b",
        vocab_size=65536,
        n_layers=28,
        dim=3072,
        n_heads=24,
        n_kv_heads=8,
        head_dim=128,
        d_ff=8192,
        tie_word_embeddings=True,
    ),
    "7b": ModelConfig(
        name="7b",
        vocab_size=65536,
        n_layers=32,
        dim=4096,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ff=12800,
        tie_word_embeddings=False,
    ),
    "14b": ModelConfig(
        name="14b",
        vocab_size=65536,
        n_layers=40,
        dim=5120,
        n_heads=40,
        n_kv_heads=8,
        head_dim=128,
        d_ff=17408,
        tie_word_embeddings=False,
    ),
    "1b-moe": ModelConfig(
        name="1b-moe",
        vocab_size=65536,
        n_layers=20,
        dim=1024,
        n_heads=8,
        n_kv_heads=4,
        head_dim=128,
        d_ff=3072,
        tie_word_embeddings=True,
        num_routed_experts=32,
        num_shared_experts=2,
        top_k=4,
        d_moe=512,
        first_k_dense_layers=1,
    ),
    "3b-moe": ModelConfig(
        name="3b-moe",
        vocab_size=65536,
        n_layers=24,
        dim=1536,
        n_heads=12,
        n_kv_heads=4,
        head_dim=128,
        d_ff=4096,
        tie_word_embeddings=True,
        num_routed_experts=32,
        num_shared_experts=2,
        top_k=4,
        d_moe=768,
        first_k_dense_layers=1,
    ),
    "8b-moe": ModelConfig(
        name="8b-moe",
        vocab_size=65536,
        n_layers=28,
        dim=2048,
        n_heads=16,
        n_kv_heads=4,
        head_dim=128,
        d_ff=5632,
        tie_word_embeddings=False,
        num_routed_experts=64,
        num_shared_experts=2,
        top_k=6,
        d_moe=768,
        first_k_dense_layers=4,
    ),
}


def get_scale_preset(scale: str = "1b") -> ModelConfig:
    if scale not in SCALE_PRESETS:
        valid = ", ".join(SCALE_PRESETS)
        raise ValueError(f"Unknown scale preset {scale!r}; expected one of: {valid}")
    return SCALE_PRESETS[scale]

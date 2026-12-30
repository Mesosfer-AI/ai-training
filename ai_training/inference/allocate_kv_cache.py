"""Allocate uniform single-stream BTHD linear KV-cache buffers for Stage 4 inference."""

from __future__ import annotations

import fire

from ai_training.types.kv_cache_state import KVCacheState
from ai_training.types.model_config import ModelConfig


def allocate_kv_cache(
    cfg: ModelConfig,
    max_seq_len: int,
    device: str,
    dtype: str,
    batch_size: int = 1,
) -> KVCacheState:
    if isinstance(batch_size, bool) or batch_size != 1:
        raise ValueError(f"Stage 4 KV-cache requires batch_size == 1, got {batch_size!r}")
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be a positive int, got {max_seq_len!r}")

    shape = (batch_size, max_seq_len, cfg.n_kv_heads, cfg.head_dim)
    k_caches = tuple(fire.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.n_layers))
    v_caches = tuple(fire.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.n_layers))
    cache_seqlens = fire.zeros((batch_size,), dtype="i32", device=device)
    return KVCacheState(
        k_caches=k_caches,
        v_caches=v_caches,
        cache_seqlens=cache_seqlens,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
    )

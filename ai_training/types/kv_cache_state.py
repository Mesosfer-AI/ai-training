"""Frozen uniform linear KV-cache state container for Stage 4 inference."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KVCacheState:
    k_caches: tuple[object, ...]
    v_caches: tuple[object, ...]
    cache_seqlens: object
    max_seq_len: int
    batch_size: int = 1

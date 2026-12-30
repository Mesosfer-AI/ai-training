"""Run one overflow-guarded KV-cache prefill or single-token decode step returning f32 logits."""

from __future__ import annotations

import fire

from ai_training.model.llm_model import FireLLM
from ai_training.types.kv_cache_state import KVCacheState


def decode_next_token(
    model: FireLLM,
    token_ids: list[int],
    cache: KVCacheState,
    act_dtype: str,
    device: str,
) -> fire.Tensor | None:
    if cache.batch_size != 1:
        raise ValueError(f"decode_next_token requires cache.batch_size == 1, got {cache.batch_size}")
    if not token_ids:
        raise ValueError("token_ids must be non-empty")

    cur_len = int(cache.cache_seqlens.item())
    if cur_len + len(token_ids) > cache.max_seq_len:
        return None

    with fire.no_grad():
        ids_t = fire.tensor([token_ids], dtype="i32", device=device)
        logits_b1v, _ = model(ids_t, act_dtype=act_dtype, cache=cache, return_last_logits=True)
        cache.cache_seqlens.copy_(fire.tensor([cur_len + len(token_ids)], dtype="i32", device=str(cache.cache_seqlens.device)))
        return logits_b1v.reshape(-1).to(dtype="f32")

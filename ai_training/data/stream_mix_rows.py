"""Mix multiple canonical Parquet row streams with deterministic in-memory cursor state."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator

from ai_training.data.iter_parquet_source import iter_parquet_source
from ai_training.types.mix_config import MixConfig


def stream_mix_rows(
    mix_cfg: MixConfig,
    cursor_state: dict[str, object],
) -> Iterator[tuple[dict[str, object], dict[str, object]]]:
    if not isinstance(cursor_state, dict):
        raise ValueError("cursor_state must be a dict")
    if isinstance(mix_cfg.seed, bool) or not isinstance(mix_cfg.seed, int):
        raise ValueError("mix_cfg.seed must be an int")
    if not mix_cfg.sources or len(mix_cfg.sources) != len(mix_cfg.weights):
        raise ValueError("mix_cfg must have non-empty sources matching weights length")
    if any(isinstance(w, bool) or not math.isfinite(w) or w <= 0.0 for w in mix_cfg.weights):
        raise ValueError("mix_cfg weights must all be finite and positive")

    def init_rng(seed: int, saved: object) -> random.Random:
        rng_obj = random.Random(seed)
        if saved is None:
            return rng_obj
        if not isinstance(saved, (list, tuple)) or len(saved) != 3:
            raise ValueError("cursor_state['mixer_rng_state'] must be a 3-element sequence")
        version, state_seq, gauss_next = saved
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError("mixer_rng_state version must be an int")
        if not isinstance(state_seq, (list, tuple)) or any(
            isinstance(x, bool) or not isinstance(x, int) for x in state_seq
        ):
            raise ValueError("mixer_rng_state internal state must be a sequence of ints")
        if gauss_next is not None and (
            isinstance(gauss_next, bool) or not isinstance(gauss_next, (int, float)) or not math.isfinite(gauss_next)
        ):
            raise ValueError("mixer_rng_state gauss_next must be None or a finite float")
        gauss_val = None if gauss_next is None else float(gauss_next)
        rng_obj.setstate((version, tuple(state_seq), gauss_val))
        return rng_obj

    rng = init_rng(mix_cfg.seed, cursor_state.get("mixer_rng_state"))
    cursor_state["mixer_rng_state"] = rng.getstate()

    sources_map = cursor_state.setdefault("sources", {})
    if not isinstance(sources_map, dict):
        raise ValueError("cursor_state['sources'] must be a dict")

    sources = mix_cfg.sources
    weights = mix_cfg.weights
    seen_ids: set[str] = set()
    iters: list[Iterator[dict[str, object]]] = []
    for src in sources:
        sid = src.get("source_id")
        if not isinstance(sid, str) or not sid.strip() or sid in seen_ids:
            raise ValueError(f"Invalid or duplicate source_id: {sid!r}")
        seen_ids.add(sid)
        src_cur = sources_map.get(sid)
        if src_cur is None:
            src_cur = {"shard_idx": 0, "row_group": 0, "row_offset": 0}
            sources_map[sid] = src_cur
        elif not isinstance(src_cur, dict):
            raise ValueError(f"Cursor for source {sid!r} must be a dict")
        iters.append(iter_parquet_source(src, src_cur))

    indices = range(len(sources))

    def stream() -> Iterator[tuple[dict[str, object], dict[str, object]]]:
        while True:
            idx = rng.choices(indices, weights=weights, k=1)[0]
            row = next(iters[idx])
            cursor_state["mixer_rng_state"] = rng.getstate()
            yield row, sources[idx]

    return stream()

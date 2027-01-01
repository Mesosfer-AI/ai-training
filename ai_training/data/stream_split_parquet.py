"""Stream weighted sub-sources into deduplicated, deterministically split Parquet shards."""

from __future__ import annotations

import math, os, random
from collections.abc import Callable, Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def stream_split_parquet(sub_factories: list[Callable[[int], Iterator[dict[str, object]]]], weights: list[float], *, seen_or_add: Callable[[bytes], bool], train_dir: Path, val_dir: Path, train_target_chars: int, val_target_chars: int, max_epochs: float, out_schema: pa.Schema, seed: int = 42, balance_by_docs: bool = False) -> dict[str, object]:
    if not sub_factories or len(sub_factories) != len(weights):
        raise ValueError("sub_factories and weights must have equal non-zero length")
    if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0.0 for w in weights):
        raise ValueError("weights must be positive finite numbers")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (train_target_chars, val_target_chars)):
        raise ValueError("train_target_chars and val_target_chars must be ints >= 1")
    if isinstance(max_epochs, bool) or not isinstance(max_epochs, (int, float)) or not math.isfinite(max_epochs) or max_epochs < 1.0:
        raise ValueError("max_epochs must be a finite number >= 1.0")
    if isinstance(seed, bool) or not isinstance(seed, int) or not isinstance(out_schema, pa.Schema):
        raise ValueError("seed must be an int and out_schema must be a pyarrow.Schema")
    if not isinstance(balance_by_docs, bool):
        raise ValueError("balance_by_docs must be a bool")
    train_path, val_path = Path(train_dir), Path(val_dir)
    if train_path.resolve() == val_path.resolve():
        raise ValueError("train_dir and val_dir must be distinct directories")

    def prepare_dir(directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for pattern in ("*.parquet", "*.tmp"):
            for path in directory.glob(pattern):
                if path.is_file() or path.is_symlink():
                    path.unlink(missing_ok=True)
    def flush_split(state: dict[str, object]) -> None:
        buf = state["buf"]
        if not buf:
            return
        shard_idx, out_dir = int(state["shards"]), Path(state["dir"])
        random.Random(seed ^ (shard_idx * 0x9E3779B1)).shuffle(buf)
        tmp_path = out_dir / f"shard_{shard_idx:05d}.parquet.tmp"
        try:
            pq.write_table(pa.Table.from_pylist(buf, schema=out_schema), tmp_path, compression="zstd")
            os.replace(tmp_path, out_dir / f"shard_{shard_idx:05d}.parquet")
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        buf.clear()
        state["buf_chars"], state["shards"] = 0, shard_idx + 1
    def close_iters(it_list: list[Iterator[dict[str, object]]]) -> None:
        for it in it_list:
            close_fn = getattr(it, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
    def pull_next(idx: int) -> tuple[bool, dict[str, object] | None]:
        try:
            return True, next(iters[idx])
        except StopIteration:
            epochs[idx] += 1
            if epochs[idx] < max_full_epochs and sub_docs[idx] > 0:
                iters[idx] = sub_factories[idx](epochs[idx])
            else:
                active.remove(idx)
            return False, None

    for target_dir in (train_path, val_path):
        prepare_dir(target_dir)
    total_w = sum(float(w) for w in weights)
    norm_weights = [float(w) / total_w for w in weights]
    n_subs = len(sub_factories)
    epochs, sub_chars, sub_docs, active = [0] * n_subs, [0] * n_subs, [0] * n_subs, list(range(n_subs))
    iters: list[Iterator[dict[str, object]]] = []
    max_full_epochs, dup_dropped = max(int(math.ceil(max_epochs)), 1), 0
    train_st: dict[str, object] = {"buf": [], "buf_chars": 0, "chars": 0, "docs": 0, "shards": 0, "dir": train_path, "target": train_target_chars}
    val_st: dict[str, object] = {"buf": [], "buf_chars": 0, "chars": 0, "docs": 0, "shards": 0, "dir": val_path, "target": val_target_chars}

    def run_loop() -> None:
        nonlocal dup_dropped
        for factory in sub_factories:
            iters.append(factory(0))
        while active and (int(train_st["chars"]) < train_target_chars or int(val_st["chars"]) < val_target_chars):
            idx = min(active, key=lambda i: (sub_docs[i] if balance_by_docs else sub_chars[i]) / norm_weights[i])
            ok, item = pull_next(idx)
            if not ok or item is None:
                continue
            split = val_st if (int.from_bytes(item["route_digest"][:4], "little") % 20 == 0) else train_st
            if int(split["chars"]) >= int(split["target"]):
                continue
            if seen_or_add(item["dedup_digest"]):
                dup_dropped += 1
                continue
            chars = int(item["chars"])
            split["buf"].append(item["row"])
            split["buf_chars"], split["chars"], split["docs"] = int(split["buf_chars"]) + chars, int(split["chars"]) + chars, int(split["docs"]) + 1
            sub_chars[idx], sub_docs[idx] = sub_chars[idx] + chars, sub_docs[idx] + 1
            if len(split["buf"]) >= 16_384 or int(split["buf_chars"]) >= 64_000_000:
                flush_split(split)

    try:
        run_loop()
    finally:
        close_iters(iters)
    for st in (train_st, val_st):
        flush_split(st)
    if int(train_st["docs"]) == 0 or int(val_st["docs"]) == 0 or any(d == 0 for d in sub_docs):
        raise ValueError("Curated split produced zero docs for train, val, or a sub-source")
    return {
        "train_docs": int(train_st["docs"]), "val_docs": int(val_st["docs"]), "train_chars": int(train_st["chars"]),
        "val_chars": int(val_st["chars"]), "dup_dropped": dup_dropped, "sub_docs": sub_docs, "sub_chars": sub_chars,
        "train_shards": int(train_st["shards"]), "val_shards": int(val_st["shards"]),
    }

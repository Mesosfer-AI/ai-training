"""Stream rows infinitely from canonical local or HuggingFace Parquet shards with in-memory cursor updates."""

from __future__ import annotations

import glob
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem


def iter_parquet_source(
    source: dict[str, object],
    source_cursor: dict[str, int],
) -> Iterator[dict[str, object]]:
    if not isinstance(source, dict):
        raise ValueError("source must be a dict")
    path_spec = source.get("path")
    if not isinstance(path_spec, str) or not path_spec.strip():
        raise ValueError("source['path'] must be a non-empty string")
    if not isinstance(source_cursor, dict):
        raise ValueError("source_cursor must be a dict")

    def parse_cursor_int(key: str) -> int:
        val = source_cursor.get(key, 0)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"source_cursor[{key!r}] must be a non-negative int")
        return val

    def resolve_shards(spec: str) -> tuple[list[str], object | None]:
        if spec.startswith("hf://"):
            fs = HfFileSystem()
            entries = fs.glob(spec, detail=True)
            found = sorted(p for p, info in entries.items() if info.get("type") == "file")
            if not found:
                raise FileNotFoundError(f"No Parquet shards matched: {spec}")
            return found, fs
        is_literal = False
        try:
            is_literal = Path(spec).is_file()
        except OSError:
            is_literal = False
        if is_literal:
            return [spec], None
        found = sorted(p for p in glob.glob(spec, recursive=True) if Path(p).is_file())
        if not found:
            raise FileNotFoundError(f"No Parquet shards matched: {spec}")
        return found, None

    def next_position(
        shard_i: int, rg_i: int, row_i: int, n_rows: int, n_rgs: int, n_shards: int
    ) -> tuple[int, int, int]:
        if row_i + 1 < n_rows:
            return shard_i, rg_i, row_i + 1
        if rg_i + 1 < n_rgs:
            return shard_i, rg_i + 1, 0
        return (shard_i + 1) % n_shards, 0, 0

    def read_row_group(
        shard: str, meta: object, rg_i: int, fs: object | None
    ) -> list[dict[str, object]]:
        with pq.ParquetFile(shard, metadata=meta, filesystem=fs) as pf:
            return pf.read_row_group(rg_i).to_pylist()

    shard_idx = parse_cursor_int("shard_idx")
    row_group = parse_cursor_int("row_group")
    row_offset = parse_cursor_int("row_offset")
    shards, fs = resolve_shards(path_spec)
    num_shards = len(shards)
    if shard_idx >= num_shards:
        shard_idx, row_group, row_offset = 0, 0, 0
    source_cursor["shard_idx"] = shard_idx
    source_cursor["row_group"] = row_group
    source_cursor["row_offset"] = row_offset

    def stream() -> Iterator[dict[str, object]]:
        cur_shard = shard_idx
        cur_rg = row_group
        cur_off = row_offset
        empty_shards = 0
        while True:
            shard = shards[cur_shard]
            with pq.ParquetFile(shard, filesystem=fs) as pf:
                meta = pf.metadata
            num_rgs = meta.num_row_groups
            yielded = False
            for rg_i in range(cur_rg, num_rgs):
                rows = read_row_group(shard, meta, rg_i, fs)
                start = cur_off if rg_i == cur_rg else 0
                n_rows = len(rows)
                for row_i in range(start, n_rows):
                    nxt_s, nxt_rg, nxt_off = next_position(
                        cur_shard, rg_i, row_i, n_rows, num_rgs, num_shards
                    )
                    source_cursor["shard_idx"] = nxt_s
                    source_cursor["row_group"] = nxt_rg
                    source_cursor["row_offset"] = nxt_off
                    yielded = True
                    empty_shards = 0
                    yield rows[row_i]
            if not yielded:
                empty_shards += 1
                if empty_shards > num_shards:
                    raise ValueError(f"Parquet source contains 0 rows: {path_spec}")
            cur_shard = (cur_shard + 1) % num_shards
            cur_rg = 0
            cur_off = 0

    return stream()

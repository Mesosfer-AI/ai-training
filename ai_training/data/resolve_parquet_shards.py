"""Resolve local or HuggingFace Parquet shard globs into canonical sorted paths."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfFileSystem


def resolve_parquet_shards(
    spec: str,
    fs: object | None = None,
) -> tuple[list[str], object | None]:
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("spec must be a non-empty string")
    if spec.startswith("hf://"):
        active_fs: Any = HfFileSystem() if fs is None else fs
        entries = active_fs.glob(spec, detail=True)
        found = [
            "hf://" + str(p).removeprefix("hf://").lstrip("/")
            for p, info in entries.items()
            if info.get("type") == "file"
        ]
        if not found:
            raise FileNotFoundError(f"No Parquet shards matched: {spec}")
        return sorted(set(found)), active_fs
    is_literal = False
    try:
        is_literal = Path(spec).is_file()
    except OSError:
        is_literal = False
    raw = [spec] if is_literal else [p for p in glob.glob(spec, recursive=True) if Path(p).is_file()]
    if not raw:
        raise FileNotFoundError(f"No Parquet shards matched: {spec}")
    found = [os.path.normcase(str(Path(p).resolve())) for p in raw]
    return sorted(set(found)), None

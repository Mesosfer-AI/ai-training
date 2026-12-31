"""Sample a leak-free Stage 1 train-only text corpus for BPE tokenizer training."""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq

from ai_training.configs.load_mix_config import load_mix_config
from ai_training.eval.atomic_write_text import atomic_write_text


def sample_stage1_bpe_corpus(
    data_dir: Path,
    stage1_mix_path: Path,
    out_path: Path,
    *,
    max_chars: int = 64_000_000,
    seed: int = 42,
) -> dict[str, int]:
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be an int >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")

    mix_cfg = load_mix_config(stage1_mix_path)
    if mix_cfg.stage != "pretrain":
        raise ValueError(f"Expected pretrain mix for BPE sampling, got stage {mix_cfg.stage!r}")

    base_dir = Path(data_dir).resolve()
    pretrain_root = (base_dir / "pretrain").resolve()
    val_root = (base_dir / "val").resolve()

    def resolve_source_dir(raw_path: str) -> Path:
        candidate = (base_dir / Path(raw_path[5:]).parent) if raw_path.startswith("data/") else Path(raw_path).parent
        resolved = candidate.resolve()
        if resolved == val_root or val_root in resolved.parents:
            raise ValueError(f"Validation directory prohibited in BPE sampling: {resolved}")
        if resolved != pretrain_root and pretrain_root not in resolved.parents:
            raise ValueError(f"Source directory must live under Stage 1 train pretrain/: {resolved}")
        return resolved

    def clean_values(values: list[object]) -> list[str]:
        out: list[str] = []
        for raw_text in values:
            if isinstance(raw_text, str):
                cleaned = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
                if cleaned:
                    out.append(cleaned)
        return out

    def iter_shard_texts(shard: Path) -> Iterator[str]:
        with pq.ParquetFile(shard) as pf:
            for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
                yield from clean_values(batch.column(0).to_pylist())

    def read_source_docs(src_dir: Path, target_chars: int) -> tuple[list[str], int]:
        shards = sorted(p for p in src_dir.glob("*.parquet") if p.is_file())
        if not shards:
            raise FileNotFoundError(f"No Stage 1 Parquet shards found in {src_dir}")
        picked, chars = [], 0
        for shard in shards:
            for cleaned in iter_shard_texts(shard):
                piece = cleaned if len(cleaned) <= target_chars - chars else cleaned[: target_chars - chars].rstrip()
                if piece:
                    picked.append(piece)
                    chars += len(piece)
                if chars >= target_chars:
                    return picked, chars
        return picked, chars

    docs: list[str] = []
    total_chars = 0
    for src, weight in zip(mix_cfg.sources, mix_cfg.weights):
        if total_chars >= max_chars:
            break
        src_dir = resolve_source_dir(str(src["path"]))
        quota = min(max(int(round(max_chars * float(weight))), 1), max_chars - total_chars)
        src_docs, src_chars = read_source_docs(src_dir, quota)
        docs.extend(src_docs)
        total_chars += src_chars

    if not docs:
        raise ValueError("Stage 1 BPE corpus sampling produced zero documents")
    random.Random(seed).shuffle(docs)
    atomic_write_text(out_path, "\n".join(docs) + "\n")
    return {"docs": len(docs), "chars": total_chars}

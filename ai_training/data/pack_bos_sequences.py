"""Pack tokenized Stage 1/2 documents into pre-shifted BOS-aligned best-fit sequences."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator

from tokenizers import Tokenizer

from ai_training.data.apply_fim_transform import apply_fim_transform
from ai_training.tokenizer.encode_plain_text import encode_plain_text
from ai_training.types.special_tokens import SpecialTokenTable

POOL_SIZE = 32


def pack_bos_sequences(
    row_stream: Iterator[tuple[dict[str, object], dict[str, object]]],
    tokenizer: Tokenizer,
    seq_len: int,
    fim_prob: float,
    seed: int = 42,
) -> Iterator[tuple[list[int], list[int]]]:
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0 or seq_len % 32 != 0:
        raise ValueError(f"seq_len must be a positive multiple of 32, got {seq_len!r}")
    if isinstance(fim_prob, bool) or not math.isfinite(fim_prob) or not (0.0 <= fim_prob <= 1.0):
        raise ValueError(f"fim_prob must be finite in [0.0, 1.0], got {fim_prob!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")

    tokens = SpecialTokenTable()
    rng = random.Random(seed)
    target_len = seq_len + 1
    bos_id = tokens.bos_id
    eos_id = tokens.eos_id

    def next_doc() -> list[int] | None:
        try:
            row, source_meta = next(row_stream)
        except StopIteration:
            return None
        text = row.get("text")
        if not isinstance(text, str):
            raise ValueError("Stage 1/2 row requires string 'text'")
        ids = encode_plain_text(tokenizer, text)
        row_is_code = row.get("is_code")
        is_code = bool(source_meta.get("is_code", False) if row_is_code is None else row_is_code)
        if is_code:
            ids = apply_fim_transform(ids, rng, fim_prob, tokens)
        return [bos_id, *ids, eos_id]

    def refill(pool: list[list[int]]) -> None:
        while len(pool) < POOL_SIZE:
            doc = next_doc()
            if doc is None:
                return
            pool.append(doc)

    def take_chunk(pool: list[list[int]], rem: int) -> list[int]:
        if rem == 1:
            return [bos_id]
        best_idx = -1
        best_len = -1
        for idx, doc in enumerate(pool):
            doc_len = len(doc)
            if best_len < doc_len <= rem:
                best_idx = idx
                best_len = doc_len
        if best_idx >= 0:
            return pool.pop(best_idx)
        short_idx = min(range(len(pool)), key=lambda i: len(pool[i]))
        return pool.pop(short_idx)[:rem]

    def pack() -> Iterator[tuple[list[int], list[int]]]:
        pool: list[list[int]] = []
        while True:
            refill(pool)
            if not pool:
                return
            buf: list[int] = []
            while len(buf) < target_len:
                refill(pool)
                rem = target_len - len(buf)
                if rem > 1 and not pool:
                    return
                buf.extend(take_chunk(pool, rem))
            input_ids = buf[:seq_len]
            targets = [-100 if buf[i + 1] == bos_id else buf[i + 1] for i in range(seq_len)]
            yield input_ids, targets

    return pack()

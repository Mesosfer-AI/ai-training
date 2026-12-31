"""Build deterministic PSM Fill-in-the-Middle evaluation batches from code sources."""

from __future__ import annotations

import itertools
import random

from tokenizers import Tokenizer

from ai_training.data.iter_parquet_source import iter_parquet_source
from ai_training.tokenizer.encode_plain_text import encode_plain_text
from ai_training.types.mix_config import MixConfig
from ai_training.types.special_tokens import SpecialTokenTable


def build_fim_eval_batches(
    mix_cfg: MixConfig,
    tokenizer: Tokenizer,
    seq_len: int,
    eval_batches: int,
) -> list[tuple[list[int], list[int]]]:
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0 or seq_len % 32 != 0:
        raise ValueError(f"seq_len must be a positive multiple of 32, got {seq_len!r}")
    if isinstance(eval_batches, bool) or not isinstance(eval_batches, int) or eval_batches < 1:
        raise ValueError(f"eval_batches must be >= 1, got {eval_batches!r}")

    code_sources = [s for s in mix_cfg.sources if bool(s.get("is_code", False))]
    if not code_sources:
        return []

    tokens = SpecialTokenTable()
    rng = random.Random(mix_cfg.seed)
    max_scan = max(eval_batches * 256, 256)

    def collect_source(src: dict[str, object]) -> list[tuple[list[int], list[int]]]:
        pairs: list[tuple[list[int], list[int]]] = []
        for row in itertools.islice(iter_parquet_source(src, {}), max_scan):
            text = row.get("text")
            if not isinstance(text, str):
                raise ValueError("Code eval row requires string 'text'")
            doc_ids = encode_plain_text(tokenizer, text)[: seq_len - 5]
            if len(doc_ids) < 4:
                continue
            cut_a, cut_b = sorted(rng.sample(range(1, len(doc_ids)), 2))
            prefix, middle, suffix = doc_ids[:cut_a], doc_ids[cut_a:cut_b], doc_ids[cut_b:]
            buf = [
                tokens.bos_id, tokens.fim_prefix_id, *prefix,
                tokens.fim_suffix_id, *suffix, tokens.fim_middle_id, *middle, tokens.eos_id,
            ]
            padded_len = ((len(buf) + 31) // 32) * 32
            inp_row = buf + [tokens.pad_id] * (padded_len - len(buf))
            m_idx = 3 + len(prefix) + len(suffix)
            end_idx = m_idx + len(middle)
            tgt_row = [buf[i + 1] if m_idx <= i <= end_idx else -100 for i in range(padded_len)]
            pairs.append((inp_row, tgt_row))
            if len(pairs) >= eval_batches:
                break
        return pairs

    batches: list[tuple[list[int], list[int]]] = []
    for src in code_sources:
        batches.extend(collect_source(src))
    return batches

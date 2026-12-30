"""Build pre-shifted stage micro-batches for pretrain, midtrain, and SFT training loops."""

from __future__ import annotations

from collections.abc import Iterator

from tokenizers import Tokenizer

from ai_training.data.encode_sft_conversation import encode_sft_conversation
from ai_training.data.pack_bos_sequences import pack_bos_sequences
from ai_training.data.stream_mix_rows import stream_mix_rows
from ai_training.types.mix_config import MixConfig
from ai_training.types.special_tokens import SpecialTokenTable

VALID_STAGES = frozenset({"pretrain", "midtrain", "sft"})
MAX_CONSECUTIVE_SFT_SKIPS = 10_000


def build_stage_batches(
    stage: str,
    mix_cfg: MixConfig,
    tokenizer: Tokenizer,
    seq_len: int,
    micro_batch_size: int,
    fim_prob: float,
    cursor_state: dict[str, object],
    seed: int = 42,
) -> Iterator[tuple[list[list[int]], list[list[int]]]]:
    if stage not in VALID_STAGES:
        raise ValueError(f"Unsupported stage: {stage!r}")
    if (stage == "sft") != (mix_cfg.stage == "sft"):
        raise ValueError(f"Mix stage {mix_cfg.stage!r} is incompatible with trainer stage {stage!r}")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0 or seq_len % 32 != 0:
        raise ValueError(f"seq_len must be a positive multiple of 32, got {seq_len!r}")
    if isinstance(micro_batch_size, bool) or not isinstance(micro_batch_size, int) or micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")

    rows = stream_mix_rows(mix_cfg, cursor_state)

    def iter_packed(
        packed: Iterator[tuple[list[int], list[int]]],
    ) -> Iterator[tuple[list[list[int]], list[list[int]]]]:
        batch_in: list[list[int]] = []
        batch_tgt: list[list[int]] = []
        for inp, tgt in packed:
            batch_in.append(inp)
            batch_tgt.append(tgt)
            if len(batch_in) == micro_batch_size:
                yield batch_in, batch_tgt
                batch_in, batch_tgt = [], []

    def iter_sft() -> Iterator[tuple[list[list[int]], list[list[int]]]]:
        tokens = SpecialTokenTable()
        pad_id = tokens.pad_id
        batch_in: list[list[int]] = []
        batch_tgt: list[list[int]] = []
        skips = 0
        for row, source_meta in rows:
            raw_mt = row.get("max_think_tokens")
            if raw_mt is None:
                raw_mt = source_meta.get("max_think_tokens", 1024)
            if isinstance(raw_mt, bool) or not isinstance(raw_mt, int):
                raise ValueError(f"max_think_tokens must be an int, got {raw_mt!r}")
            encoded = encode_sft_conversation(
                row,
                tokenizer,
                max_seq_len=seq_len,
                max_think_tokens=raw_mt,
                tokens=tokens,
            )
            if encoded is None:
                skips += 1
                if skips >= MAX_CONSECUTIVE_SFT_SKIPS:
                    raise ValueError(f"No valid SFT records found after {skips} consecutive rows")
                continue
            skips = 0
            batch_in.append(encoded[0])
            batch_tgt.append(encoded[1])
            if len(batch_in) == micro_batch_size:
                max_len = max(len(seq) for seq in batch_in)
                pad_in = [seq + [pad_id] * (max_len - len(seq)) for seq in batch_in]
                pad_tgt = [seq + [-100] * (max_len - len(seq)) for seq in batch_tgt]
                yield pad_in, pad_tgt
                batch_in, batch_tgt = [], []

    if stage in ("pretrain", "midtrain"):
        packed_stream = pack_bos_sequences(rows, tokenizer, seq_len=seq_len, fim_prob=fim_prob, seed=seed)
        return iter_packed(packed_stream)
    return iter_sft()

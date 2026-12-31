"""Build deterministic per-source evaluation batches and optional FIM batches for a stage."""

from __future__ import annotations

import itertools

from tokenizers import Tokenizer

from ai_training.data.encode_sft_conversation import encode_sft_conversation
from ai_training.data.iter_parquet_source import iter_parquet_source
from ai_training.eval.build_fim_eval_batches import build_fim_eval_batches
from ai_training.trainer.build_stage_batches import build_stage_batches
from ai_training.types.mix_config import MixConfig
from ai_training.types.special_tokens import SpecialTokenTable


def build_eval_batches(
    stage: str,
    mix_cfg: MixConfig,
    tokenizer: Tokenizer,
    seq_len: int,
    eval_batches: int,
) -> dict[str, object]:
    if stage not in ("pretrain", "midtrain", "sft"):
        raise ValueError(f"Unsupported stage: {stage!r}")
    if mix_cfg.stage != stage:
        raise ValueError(f"Mix stage {mix_cfg.stage!r} does not match eval stage {stage!r}")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0 or seq_len % 32 != 0:
        raise ValueError(f"seq_len must be a positive multiple of 32, got {seq_len!r}")
    if isinstance(eval_batches, bool) or not isinstance(eval_batches, int) or eval_batches < 1:
        raise ValueError(f"eval_batches must be >= 1, got {eval_batches!r}")
    if len(mix_cfg.sources) != len(mix_cfg.weights):
        raise ValueError("mix_cfg sources and weights must have equal length")

    tokens = SpecialTokenTable()

    def collect_lm(src: dict[str, object]) -> list[tuple[list[int], list[int]]]:
        single_mix = MixConfig(
            stage=stage,
            name=str(src["source_id"]),
            sources=(src,),
            weights=(1.0,),
            seed=mix_cfg.seed,
        )
        stream = build_stage_batches(stage, single_mix, tokenizer, seq_len, 1, 0.0, {}, seed=mix_cfg.seed)
        return [(inp_rows[0], tgt_rows[0]) for inp_rows, tgt_rows in itertools.islice(stream, eval_batches)]

    def collect_sft(src: dict[str, object]) -> list[tuple[list[int], list[int]]]:
        pairs: list[tuple[list[int], list[int]]] = []
        skips = 0
        max_skips = max(eval_batches * 256, 1024)
        for row in iter_parquet_source(src, {}):
            raw_mt = row.get("max_think_tokens")
            raw_mt = src.get("max_think_tokens", 1024) if raw_mt is None else raw_mt
            if isinstance(raw_mt, bool) or not isinstance(raw_mt, int):
                raise ValueError(f"max_think_tokens must be an int, got {raw_mt!r}")
            encoded = encode_sft_conversation(
                row, tokenizer, max_seq_len=seq_len, max_think_tokens=raw_mt, tokens=tokens
            )
            skips = skips + 1 if encoded is None else 0
            if skips >= max_skips:
                break
            if encoded is not None:
                pairs.append(encoded)
            if len(pairs) >= eval_batches:
                break
        return pairs

    collector = collect_sft if stage == "sft" else collect_lm
    source_entries: list[tuple[str, float, list[tuple[list[int], list[int]]]]] = [
        (str(src["source_id"]), float(weight), collector(src))
        for src, weight in zip(mix_cfg.sources, mix_cfg.weights)
    ]
    fim_batches = (
        build_fim_eval_batches(mix_cfg, tokenizer, seq_len, eval_batches)
        if stage in ("pretrain", "midtrain")
        else []
    )
    return {"sources": source_entries, "fim_batches": fim_batches}

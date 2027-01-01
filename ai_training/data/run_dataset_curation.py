"""Orchestrate resumable multi-stage dataset curation, mix localization, and optional BPE training."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa

from ai_training.data.adapt_sft_row import adapt_sft_row
from ai_training.data.build_curation_plan import build_curation_plan
from ai_training.data.commit_curation_state import commit_curation_state
from ai_training.data.iter_id_cot_sft_records import iter_id_cot_sft_records
from ai_training.data.iter_once_parquet_rows import iter_once_parquet_rows
from ai_training.data.iter_prose_candidates import iter_prose_candidates
from ai_training.data.iter_tool_sft_records import iter_tool_sft_records
from ai_training.data.load_curation_state import load_curation_state
from ai_training.data.make_dedup_filter import make_dedup_filter
from ai_training.data.sample_stage1_bpe_corpus import sample_stage1_bpe_corpus
from ai_training.data.stream_split_parquet import stream_split_parquet
from ai_training.data.write_localized_mixes import write_localized_mixes
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer

PROSE_SCHEMA = pa.schema([("text", pa.string())])
SFT_SCHEMA = pa.schema([("mode", pa.string()), ("system", pa.string()), ("tools", pa.string()), ("turns", pa.string()), ("max_think_tokens", pa.int32())])


def run_dataset_curation(scale: str, *, lang: str = "en_id", stages: str = "all", data_dir: str | Path = "data", budget_ratio: float = 1.0, tokenizer_out: str | Path | None = None, vocab_size: int = 65536, seed: int = 42, overwrite: bool = False, catalog_path: str | Path | None = None, fs: object | None = None) -> dict[str, object]:
    if tokenizer_out is not None and stages not in ("all", "pretrain"):
        raise ValueError("tokenizer_out requires 'pretrain' in active stages")
    plan: dict[str, Any] = build_curation_plan(scale, lang=lang, stages=stages, budget_ratio=budget_ratio, catalog_path=catalog_path, fs=fs)
    base_dir, state_dir = Path(data_dir), Path(data_dir) / ".curation_state"

    def make_prose_factory(sub: dict[str, Any]) -> Callable[[int], Iterator[dict[str, object]]]:
        shards = list(sub["shards"])
        return lambda ep: iter_prose_candidates(
            shards,
            text_col=str(sub.get("text_col", "text")),
            messages_col=str(sub["messages_col"]) if sub.get("messages_col") else None,
            min_chars=int(sub.get("min_chars", 200)),
            is_code=bool(sub.get("is_code", False)),
            exclude_url=str(sub["exclude_url"]) if sub.get("exclude_url") else None,
            min_int_score=int(sub["min_int_score"]) if sub.get("min_int_score") is not None else None,
            max_int_score=int(sub["max_int_score"]) if sub.get("max_int_score") is not None else None,
            epoch=ep,
            fs=fs,
        )

    def sft_cols(sub: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        fmt = str(sub.get("format", "messages"))
        if fmt == "pair":
            return (str(sub.get("input_col", "inputs")), str(sub.get("output_col", "targets"))), ("split", "dataset_name", "language_code", "language")
        if fmt == "tool_trace":
            return ("messages",), ("tools", "chat_template_kwargs", "split", "dataset_name")
        if fmt == "canonical":
            return ("turns",), ("mode", "system", "tools", "split", "dataset_name", "_route_group")
        return (str(sub.get("messages_col", "messages")),), ("split", "dataset_name")

    def make_sft_factory(sub: dict[str, Any], max_think: int) -> Callable[[int], Iterator[dict[str, object]]]:
        builtin = str(sub.get("builtin", ""))
        if builtin.startswith("builtin://tool_sft_") or builtin == "builtin://id_cot_qa":
            def stream_builtin(ep: int) -> Iterator[dict[str, object]]:
                src = iter_id_cot_sft_records(seed=seed, epoch=ep) if builtin == "builtin://id_cot_qa" else iter_tool_sft_records("positive" if builtin.endswith("_positive") else "negative", seed=seed, epoch=ep)
                for rec in src:
                    adapted = adapt_sft_row(rec, sub, max_think_tokens=max_think, epoch=ep)
                    if adapted is not None:
                        yield adapted
            return stream_builtin
        shards, (req_cols, opt_cols) = list(sub["shards"]), sft_cols(sub)
        def stream_parquet(ep: int) -> Iterator[dict[str, object]]:
            for row in iter_once_parquet_rows(shards, required_cols=req_cols, optional_cols=opt_cols, fs=fs, shuffle_seed=seed + ep * 10007):
                adapted = adapt_sft_row(row, sub, max_think_tokens=max_think, epoch=ep)
                if adapted is not None:
                    yield adapted
        return stream_parquet

    def run_stage(stage: str) -> dict[str, object]:
        domains = plan["stage_plans"][stage]
        exp_docs = int(plan["sft_expected_docs"] if stage == "sft" else plan["prose_expected_docs"])
        _, probe_buf, _, k = make_dedup_filter(exp_docs)
        n_bytes = len(probe_buf)
        del probe_buf
        domain_dirs = {str(d["domain"]): (base_dir / str(d["rel_train_dir"]), base_dir / str(d["rel_val_dir"])) for d in domains}
        pretrain_req = set(plan["planned_pretrain_domains"]) if stage == "midtrain" else None
        loaded_buf, completed = load_curation_state(
            state_dir, stage, expected_n_bytes=n_bytes, expected_k=k, fingerprint=plan["fingerprint"],
            domain_dirs=domain_dirs, overwrite=overwrite, planned_pretrain_domains=pretrain_req,
        )
        seen_or_add, dedup_buf, est_fpr, _ = make_dedup_filter(exp_docs, init_buf=loaded_buf)
        schema, stage_stats = (SFT_SCHEMA if stage == "sft" else PROSE_SCHEMA), {}
        for dom in domains:
            name = str(dom["domain"])
            if name in completed:
                stage_stats[name] = {"skipped": True}
                continue
            train_dir, val_dir = domain_dirs[name]
            subs = dom["sub_sources"]
            factories = [make_sft_factory(s, int(dom["max_think_tokens"])) if stage == "sft" else make_prose_factory(s) for s in subs]
            stats = stream_split_parquet(
                factories, [float(s["norm_weight"]) for s in subs], seen_or_add=seen_or_add,
                train_dir=train_dir, val_dir=val_dir, train_target_chars=int(dom["train_target_chars"]),
                val_target_chars=int(dom["val_target_chars"]), max_epochs=float(dom["max_epochs"]),
                out_schema=schema, seed=seed, balance_by_docs=(stage == "sft"),
            )
            commit_curation_state(state_dir, stage, name, train_dir, stats, dedup_buf, completed, n_bytes=n_bytes, k=k, fingerprint=plan["fingerprint"])
            completed.add(name)
            stage_stats[name] = stats
        return {"n_bytes": n_bytes, "k": k, "est_fpr": est_fpr, "domains": stage_stats}

    stages_report = {st: run_stage(st) for st in plan["stages"]}
    mixes = write_localized_mixes(base_dir, lang=lang)
    tok_report: dict[str, object] | None = None
    if tokenizer_out is not None and "pretrain" in plan["stages"]:
        sample_path = state_dir / f"bpe_stage1_{lang}.txt"
        bpe_stats = sample_stage1_bpe_corpus(base_dir, Path(mixes[f"pretrain_{lang}"]), sample_path, max_chars=int(plan["bpe_sample_max_chars"]), seed=seed)
        tok = train_bpe_tokenizer([str(sample_path)], str(tokenizer_out), vocab_size=vocab_size)
        tok_report = {"path": str(tokenizer_out), "vocab_size": int(tok.get_vocab_size()), **bpe_stats}
    return {"scale": scale, "lang": lang, "stages": list(plan["stages"]), "data_dir": str(base_dir.resolve()), "catalog_sha256": plan["catalog_sha256"], "stage_reports": stages_report, "mixes": mixes, "tokenizer": tok_report}

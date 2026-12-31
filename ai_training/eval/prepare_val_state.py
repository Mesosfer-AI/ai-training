"""Validate anti-leakage eval config, pre-tokenize val batches, and load resume eval history."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from tokenizers import Tokenizer

from ai_training.configs.load_mix_config import load_mix_config
from ai_training.data.resolve_parquet_shards import resolve_parquet_shards
from ai_training.eval.atomic_write_text import atomic_write_text
from ai_training.eval.build_eval_batches import build_eval_batches
from ai_training.trainer.validate_eval_config import validate_eval_config
from ai_training.types.mix_config import MixConfig
from ai_training.types.train_config import TrainConfig

HF_REV = r"(?:refs(?:/|%2[fF])(?:convert(?:/|%2[fF])[^/]+|(?:pr|heads|tags)(?:/|%2[fF])[^/]+)|[^/]+)"
HF_TAIL_RE = re.compile(rf"^([^/@]+)/([^/@]+)(?:@{HF_REV})?/(.*)$")
HF_SINGLE_RE = re.compile(rf"^([^/@]+)@{HF_REV}/(.*)$")


def prepare_val_state(
    train_cfg: TrainConfig,
    train_mix_cfg: MixConfig,
    tokenizer: Tokenizer,
    step: int,
    same_resume_dir: bool,
) -> dict[str, object] | None:
    validate_eval_config(train_cfg)
    if train_cfg.val_mix_config_path is None:
        return None

    train_mix_norm = os.path.normcase(str(Path(train_cfg.mix_config_path).resolve()))
    val_mix_norm = os.path.normcase(str(Path(train_cfg.val_mix_config_path).resolve()))
    if val_mix_norm == train_mix_norm:
        raise ValueError("val_mix_config_path must differ from mix_config_path")

    val_mix_cfg = load_mix_config(train_cfg.val_mix_config_path)
    if val_mix_cfg.stage != train_cfg.stage:
        raise ValueError(f"Validation mix stage {val_mix_cfg.stage!r} does not match training stage {train_cfg.stage!r}")

    def norm_hf(uri: str) -> str:
        raw = uri.removeprefix("hf://").lstrip("/")
        head, sep, rest = raw.partition("/")
        is_kind = bool(sep) and head.lower() in ("datasets", "models", "spaces")
        kind, tail = (head.lower(), rest.lstrip("/")) if is_kind else ("models", raw)
        match = HF_TAIL_RE.match(tail)
        if match is not None:
            sub = "/".join(p for p in match.group(3).split("/") if p)
            return f"hf://{kind}/{match.group(1).lower()}/{match.group(2).lower()}/{sub}"
        single = HF_SINGLE_RE.match(tail)
        if single is not None:
            sub = "/".join(p for p in single.group(2).split("/") if p)
            return f"hf://{kind}/{single.group(1).lower()}/{sub}"
        return f"hf://{kind}/{tail}"

    def collect_shards(mix: MixConfig, include_hf: bool, fs: object | None) -> tuple[set[str], object | None]:
        out: set[str] = set()
        for src in mix.sources:
            spec = str(src["path"])
            is_hf = spec.startswith("hf://")
            if is_hf and not include_hf:
                continue
            shards, active_fs = resolve_parquet_shards(spec, fs=fs if is_hf else None)
            if active_fs is not None:
                fs = active_fs
            out.update(norm_hf(p) if is_hf else p for p in shards)
        return out, fs

    def load_jsonl(path: Path) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        prev_step = -1
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            step_val = item.get("step") if isinstance(item, dict) else None
            if not isinstance(item, dict) or isinstance(step_val, bool) or not isinstance(step_val, int) or step_val <= prev_step:
                raise ValueError(f"Invalid eval_history entry in {path}")
            prev_step = step_val
            rows.append(item)
        return rows

    both_hf = any(str(s["path"]).startswith("hf://") for s in train_mix_cfg.sources) and any(
        str(s["path"]).startswith("hf://") for s in val_mix_cfg.sources
    )
    train_shards, fs = collect_shards(train_mix_cfg, both_hf, None)
    val_shards, _ = collect_shards(val_mix_cfg, both_hf, fs)
    if train_shards & val_shards:
        raise ValueError("Validation mix shares Parquet shards with training mix")

    batches = build_eval_batches(train_cfg.stage, val_mix_cfg, tokenizer, train_cfg.seq_len, train_cfg.eval_batches)
    out_hist = Path(train_cfg.output_dir) / "eval_history.jsonl"

    if train_cfg.resume is None:
        if out_hist.is_file():
            out_hist.unlink()
        history: list[dict[str, object]] = []
        last_eval_step: int | None = None
    else:
        res_hist = Path(train_cfg.resume) / "eval_history.jsonl"
        src_hist = res_hist if res_hist.is_file() else None
        loaded = load_jsonl(src_hist) if src_hist is not None else []
        history = [r for r in loaded if int(r["step"]) <= step]
        pruned = len(history) < len(loaded)
        last_eval_step = step if (history and int(history[-1]["step"]) == step) else None
        if (not same_resume_dir and bool(history)) or (same_resume_dir and pruned):
            text = "".join(json.dumps(r, allow_nan=False, sort_keys=True) + "\n" for r in history)
            atomic_write_text(out_hist, text)
        elif not same_resume_dir and out_hist.is_file():
            out_hist.unlink()

    return {"batches": batches, "history": history, "last_eval_step": last_eval_step, "eval_runs": 0, "history_path": out_hist}

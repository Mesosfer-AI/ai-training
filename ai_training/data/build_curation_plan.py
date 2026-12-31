"""Build a deterministic, benchmark-clean, shard-disjoint multi-stage curation plan."""

from __future__ import annotations

import hashlib, json, math
from pathlib import Path, PurePosixPath
from typing import Any

from ai_training.configs.get_scale_data_budget import get_scale_data_budget
from ai_training.configs.get_scale_preset import SCALE_PRESETS
from ai_training.configs.load_mix_config import load_mix_config
from ai_training.data.resolve_parquet_shards import resolve_parquet_shards

VALID_LANGS = ("en_id", "en_code")
ALL_STAGES = ("pretrain", "midtrain", "sft")
BAD_SPLIT_DIRS = frozenset({"test", "val", "validation", "dev", "eval", "bench", "benchmark"})
BAD_STEM_PREFIXES = ("test-", "val-", "validation-", "dev-", "eval-", "bench-", "test_", "val_", "validation_", "dev_", "eval_", "bench_")
BAD_BENCH_TOKENS = ("mceval", "mmlu", "humaneval", "mbpp", "gsm8k_test", "belebele", "xcopa", "xnli", "flores")


def build_curation_plan(scale: str, lang: str = "en_id", stages: str = "all", budget_ratio: float = 1.0, *, catalog_path: str | Path | None = None, fs: object | None = None) -> dict[str, object]:
    if not isinstance(scale, str) or scale not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale preset: {scale!r}")
    if lang not in VALID_LANGS or (stages != "all" and stages not in ALL_STAGES):
        raise ValueError(f"Invalid lang {lang!r} or stages {stages!r}")
    if isinstance(budget_ratio, bool) or not isinstance(budget_ratio, (int, float)) or not math.isfinite(budget_ratio) or not (0.0 < float(budget_ratio) <= 1.0):
        raise ValueError("budget_ratio must be a finite number in (0.0, 1.0]")

    repo_root = Path(__file__).resolve().parents[2]
    cat_path = Path(catalog_path) if catalog_path is not None else repo_root / "configs" / "curation_sources.json"
    raw_bytes = cat_path.read_bytes()
    catalog_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    catalog: dict[str, Any] = json.loads(raw_bytes.decode("utf-8"))
    pools_cfg, domains_cfg, scale_epochs = catalog["pools"], catalog["domains"], catalog["max_epochs_by_scale"][scale]
    active_stages = ALL_STAGES if stages == "all" else (stages,)
    budget = get_scale_data_budget(scale)
    val_toks = {"pretrain": budget["pretrain_val_tokens"], "midtrain": budget["midtrain_val_tokens"], "sft": budget["sft_val_tokens"]}

    def check_shard_clean(shard: str) -> None:
        body = shard[5:] if shard.startswith("hf://") else ""
        rel = (body.split("@", 1)[1].split("/", 1)[1] if "@" in body and "/" in body.split("@", 1)[1] else body) if body else Path(shard).as_posix()
        parts = [p.lower() for p in PurePosixPath(rel).parts if p not in ("", "/")]
        stem, low = (PurePosixPath(parts[-1]).stem if parts else ""), rel.lower()
        if any(d in BAD_SPLIT_DIRS for d in parts[:-1]) or stem in BAD_SPLIT_DIRS or stem.startswith(BAD_STEM_PREFIXES) or any(tok in low for tok in BAD_BENCH_TOKENS):
            raise ValueError(f"Benchmark or non-train shard prohibited in curation: {shard}")
    def build_domain(st: str, src: dict[str, object]) -> dict[str, Any]:
        dom_id, raw_path = str(src["source_id"]), str(src["path"])
        if not raw_path.startswith("data/"):
            raise ValueError(f"Expected mix path starting with 'data/': {raw_path!r}")
        rel_dir, w = Path(raw_path[5:]).parent.as_posix(), float(src["weight"])
        val_chars = max(int(round(val_toks[st] * float(budget_ratio) * w * 3.8)), 4096)
        train_chars = 19 * val_chars
        dom_spec = domains_cfg[dom_id]
        raw_subs = dom_spec[lang] if lang in dom_spec else dom_spec["default"]
        if not isinstance(raw_subs, list) or not raw_subs or any(isinstance(s.get("weight"), bool) or not isinstance(s.get("weight"), (int, float)) or not math.isfinite(s["weight"]) or s["weight"] <= 0.0 for s in raw_subs):
            raise ValueError(f"Invalid sub-source weights in domain {dom_id!r}")
        total_sw, subs = sum(float(s["weight"]) for s in raw_subs), []
        for s in raw_subs:
            rate = s.get("est_pass_rate", 1.0)
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or not (0.0 < float(rate) <= 1.0):
                raise ValueError(f"Invalid est_pass_rate {rate!r} in domain {dom_id!r}")
            norm_sw = float(s["weight"]) / total_sw
            subs.append({**s, "norm_weight": norm_sw, "raw_demand": (train_chars + val_chars) * norm_sw / float(rate)})
        max_ep = scale_epochs[dom_id]
        if isinstance(max_ep, bool) or not isinstance(max_ep, (int, float)) or not math.isfinite(max_ep) or float(max_ep) < 1.0:
            raise ValueError(f"Invalid max_epochs {max_ep!r} in domain {dom_id!r}")
        return {"domain": dom_id, "rel_train_dir": rel_dir, "rel_val_dir": f"val/{rel_dir}", "weight": w, "train_target_chars": train_chars, "val_target_chars": val_chars, "max_epochs": float(max_ep), "max_think_tokens": int(src.get("max_think_tokens", 1024)), "sub_sources": subs}
    def collect_pools(stage_plans: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
        consumers: dict[str, list[dict[str, Any]]] = {}
        active: set[str] = set()
        for st in ALL_STAGES:
            for dom in stage_plans[st]:
                for sub in (s for s in dom["sub_sources"] if "pool" in s):
                    pid = str(sub["pool"])
                    consumers.setdefault(pid, []).append(sub)
                    active.update([pid] if st in active_stages else [])
        return consumers, active
    def partition_pool(pid: str, shards: list[str], consumers: list[dict[str, Any]]) -> None:
        n_cons = len(consumers)
        if len(shards) < n_cons:
            raise ValueError(f"Pool {pid!r} has {len(shards)} shards for {n_cons} consumers")
        demands = [float(c["raw_demand"]) for c in consumers]
        total_demand = sum(demands)
        if not math.isfinite(total_demand) or total_demand <= 0.0:
            raise ValueError(f"Invalid total demand for pool {pid!r}")
        rem = len(shards) - n_cons
        exact = [rem * (d / total_demand) for d in demands]
        extras = [math.floor(x) for x in exact]
        for idx in sorted(range(n_cons), key=lambda i: (-(exact[i] - extras[i]), i))[: rem - sum(extras)]:
            extras[idx] += 1
        offset, assigned = 0, set()
        for cons, extra in zip(consumers, extras):
            slc = shards[offset : offset + 1 + extra]
            if not slc or any(s in assigned for s in slc):
                raise ValueError(f"Overlapping or empty shard slice in pool {pid!r}")
            assigned.update(slc)
            cons["shards"] = slc
            offset += len(slc)

    mix_names = {"pretrain": f"pretrain_{lang}", "midtrain": f"midtrain_{lang}", "sft": "sft_default"}
    stage_plans = {st: [build_domain(st, s) for s in load_mix_config(repo_root / "configs" / "mixes" / f"{mix_names[st]}.json").sources] for st in ALL_STAGES}
    pool_consumers, active_pools = collect_pools(stage_plans)
    active_fs = fs
    for pid in sorted(active_pools):
        shards, resolved_fs = resolve_parquet_shards(str(pools_cfg[pid]["spec"]), fs=active_fs)
        active_fs = resolved_fs if resolved_fs is not None else active_fs
        for shard in shards:
            check_shard_clean(shard)
        partition_pool(pid, shards, pool_consumers[pid])

    total_s1_s2 = sum(d["train_target_chars"] + d["val_target_chars"] for st in ("pretrain", "midtrain") for d in stage_plans[st])
    total_sft = sum(d["train_target_chars"] + d["val_target_chars"] for d in stage_plans["sft"])
    fp = {"scale": scale, "lang": lang, "budget_ratio": float(budget_ratio), "catalog_sha256": catalog_sha256}
    return {"scale": scale, "lang": lang, "stages": list(active_stages), "budget_ratio": float(budget_ratio), "catalog_path": str(cat_path), "catalog_sha256": catalog_sha256, "fingerprint": fp, "prose_expected_docs": max(total_s1_s2 // 1500, 1024), "sft_expected_docs": max(total_sft // 1000, 1024), "bpe_sample_max_chars": 64_000_000, "planned_pretrain_domains": [d["domain"] for d in stage_plans["pretrain"]], "stage_plans": {st: stage_plans[st] for st in active_stages}}

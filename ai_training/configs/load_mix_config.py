"""Load and validate a declarative JSON dataset mix configuration."""

from __future__ import annotations

import json
import math
from pathlib import Path

from ai_training.types.mix_config import MixConfig

VALID_STAGES = frozenset({"pretrain", "midtrain", "sft"})


def load_mix_config(path: str | Path) -> MixConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Mix config root must be a JSON object")

    stage = raw.get("stage")
    if not isinstance(stage, str) or stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage {stage!r}; expected one of {sorted(VALID_STAGES)}")

    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Mix config 'name' must be a non-empty string")

    seed = raw.get("seed", 42)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Mix config 'seed' must be an int")

    raw_sources = raw.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("Mix config 'sources' must be a non-empty list")

    seen_ids: set[str] = set()
    parsed_sources: list[dict[str, object]] = []
    raw_weights: list[float] = []
    for idx, src in enumerate(raw_sources):
        if not isinstance(src, dict):
            raise ValueError(f"Source at index {idx} must be a JSON object")

        source_id = src.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(f"Source at index {idx} requires a non-empty string 'source_id'")
        if source_id in seen_ids:
            raise ValueError(f"Duplicate source_id {source_id!r} in mix config")
        seen_ids.add(source_id)

        src_path = src.get("path")
        if not isinstance(src_path, str) or not src_path.strip():
            raise ValueError(f"Source {source_id!r} requires a non-empty string 'path'")

        weight = src.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(f"Source {source_id!r} requires a numeric 'weight'")
        try:
            weight_f = float(weight)
        except OverflowError as exc:
            raise ValueError(f"Source {source_id!r} 'weight' overflows float range") from exc
        if not math.isfinite(weight_f) or weight_f <= 0.0:
            raise ValueError(f"Source {source_id!r} 'weight' must be finite and positive")

        if stage in ("pretrain", "midtrain") and not isinstance(src.get("is_code"), bool):
            raise ValueError(f"Source {source_id!r} requires boolean 'is_code' for stage {stage!r}")

        max_think = src.get("max_think_tokens")
        if stage == "sft" and (
            isinstance(max_think, bool) or not isinstance(max_think, int) or max_think <= 0
        ):
            raise ValueError(f"Source {source_id!r} requires positive int 'max_think_tokens' for stage 'sft'")

        raw_weights.append(weight_f)
        parsed_sources.append(dict(src))

    total_weight = sum(raw_weights)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError("Total source weight must be finite and positive")

    norm_weights = tuple(w / total_weight for w in raw_weights)
    if any(not math.isfinite(w) or w <= 0.0 for w in norm_weights):
        raise ValueError("Normalized source weights must all be finite and positive")
    norm_sources = tuple({**entry, "weight": w} for entry, w in zip(parsed_sources, norm_weights))
    return MixConfig(stage=stage, name=name, sources=norm_sources, weights=norm_weights, seed=seed)

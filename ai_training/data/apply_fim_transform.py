"""Apply stochastic 50/50 PSM/SPM Fill-in-the-Middle token reordering to code documents."""

from __future__ import annotations

import math
import random

from ai_training.types.special_tokens import SpecialTokenTable


def apply_fim_transform(
    doc_ids: list[int],
    rng: random.Random,
    fim_prob: float,
    tokens: SpecialTokenTable,
) -> list[int]:
    if isinstance(fim_prob, bool) or not math.isfinite(fim_prob) or not (0.0 <= fim_prob <= 1.0):
        raise ValueError(f"fim_prob must be finite in [0.0, 1.0], got {fim_prob!r}")
    if fim_prob <= 0.0 or len(doc_ids) < 4 or rng.random() >= fim_prob:
        return list(doc_ids)
    cut_a, cut_b = sorted(rng.sample(range(1, len(doc_ids)), 2))
    prefix = doc_ids[:cut_a]
    middle = doc_ids[cut_a:cut_b]
    suffix = doc_ids[cut_b:]
    if rng.random() < 0.5:
        return [
            tokens.fim_prefix_id,
            *prefix,
            tokens.fim_suffix_id,
            *suffix,
            tokens.fim_middle_id,
            *middle,
        ]
    return [
        tokens.fim_prefix_id,
        tokens.fim_suffix_id,
        *suffix,
        tokens.fim_middle_id,
        *prefix,
        *middle,
    ]

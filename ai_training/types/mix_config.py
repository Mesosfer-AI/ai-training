"""Frozen declarative dataset mixture configuration loaded from JSON."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MixConfig:
    stage: str
    name: str
    sources: tuple[dict[str, object], ...]
    weights: tuple[float, ...]
    seed: int = 42

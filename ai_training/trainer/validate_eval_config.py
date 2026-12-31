"""Validate optional periodic evaluation fields on TrainConfig."""

from __future__ import annotations

from ai_training.types.train_config import TrainConfig


def validate_eval_config(train_cfg: TrainConfig) -> None:
    if isinstance(train_cfg.eval_every_steps, bool) or not isinstance(train_cfg.eval_every_steps, int) or train_cfg.eval_every_steps < 0:
        raise ValueError(f"eval_every_steps must be >= 0, got {train_cfg.eval_every_steps!r}")
    if isinstance(train_cfg.eval_batches, bool) or not isinstance(train_cfg.eval_batches, int) or train_cfg.eval_batches < 1:
        raise ValueError(f"eval_batches must be >= 1, got {train_cfg.eval_batches!r}")
    if train_cfg.val_mix_config_path is not None and (
        not isinstance(train_cfg.val_mix_config_path, str) or not train_cfg.val_mix_config_path.strip()
    ):
        raise ValueError("val_mix_config_path must be a non-empty path")
    if train_cfg.eval_every_steps > 0 and train_cfg.val_mix_config_path is None:
        raise ValueError("val_mix_config_path is required when eval_every_steps > 0")

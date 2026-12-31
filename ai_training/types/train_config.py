"""Frozen training configuration schema shared across Stages 1, 2, and 3."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    stage: str
    scale: str
    mix_config_path: str
    tokenizer_path: str
    output_dir: str
    seq_len: int
    global_batch_tokens: int
    micro_batch_size: int = 1
    max_tokens: int | None = None
    max_steps: int | None = None
    optimizer: str = "muon-adamw"
    muon_lr: float = 1e-3
    adamw_lr: float = 3e-4
    muon_momentum: float = 0.95
    ns_steps: int = 5
    adamw_betas: tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = 1e-8
    weight_decay: float = 0.1
    grad_clip_norm: float = 1.0
    warmup_ratio: float = 0.02
    expert_bias_gamma: float = 1e-3
    fim_prob: float = 0.4
    export_dtype: str = "bf16"
    init_from: str | None = None
    resume: str | None = None
    grad_checkpointing: bool = False
    save_every_steps: int = 100
    seed: int = 42
    val_mix_config_path: str | None = None
    eval_every_steps: int = 0
    eval_batches: int = 4

"""Initialize FireLLM runtime, optimizers, DynamicScaler, and stage handoff or resume state."""

from __future__ import annotations

import math

import fire

from ai_training.checkpoint.load_safetensors_model import load_safetensors_model
from ai_training.checkpoint.load_train_checkpoint import load_train_checkpoint
from ai_training.model.llm_model import FireLLM
from ai_training.optim.partition_params import partition_params
from ai_training.trainer.validate_eval_config import validate_eval_config
from ai_training.types.model_config import ModelConfig
from ai_training.types.train_config import TrainConfig

VALID_STAGES = frozenset({"pretrain", "midtrain", "sft"})
VALID_EXPORT_DTYPES = frozenset({"bf16", "f32"})


def setup_train_runtime(
    train_cfg: TrainConfig,
    model_cfg: ModelConfig,
    device: str | None = None,
) -> dict[str, object]:
    if train_cfg.stage not in VALID_STAGES:
        raise ValueError(f"Unsupported stage: {train_cfg.stage!r}")
    if train_cfg.export_dtype not in VALID_EXPORT_DTYPES:
        raise ValueError(f"Unsupported export_dtype: {train_cfg.export_dtype!r}")
    for lr_name, lr_val in (("muon_lr", train_cfg.muon_lr), ("adamw_lr", train_cfg.adamw_lr)):
        if isinstance(lr_val, bool) or not isinstance(lr_val, (int, float)) or not math.isfinite(lr_val) or lr_val < 0.0:
            raise ValueError(f"{lr_name} must be finite and >= 0.0, got {lr_val!r}")
    if isinstance(train_cfg.seq_len, bool) or not isinstance(train_cfg.seq_len, int):
        raise ValueError(f"seq_len must be an int, got {train_cfg.seq_len!r}")
    if train_cfg.seq_len <= 0 or train_cfg.seq_len % 32 != 0:
        raise ValueError(f"seq_len must be a positive multiple of 32, got {train_cfg.seq_len}")
    if isinstance(train_cfg.micro_batch_size, bool) or not isinstance(train_cfg.micro_batch_size, int) or train_cfg.micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {train_cfg.micro_batch_size!r}")
    min_batch_tokens = train_cfg.micro_batch_size * train_cfg.seq_len
    if isinstance(train_cfg.global_batch_tokens, bool) or not isinstance(train_cfg.global_batch_tokens, int) or train_cfg.global_batch_tokens < min_batch_tokens:
        raise ValueError(f"global_batch_tokens must be >= {min_batch_tokens}, got {train_cfg.global_batch_tokens!r}")
    if train_cfg.max_steps is not None and (isinstance(train_cfg.max_steps, bool) or not isinstance(train_cfg.max_steps, int) or train_cfg.max_steps < 1):
        raise ValueError(f"max_steps must be a positive int, got {train_cfg.max_steps!r}")
    if train_cfg.max_tokens is not None and (isinstance(train_cfg.max_tokens, bool) or not isinstance(train_cfg.max_tokens, int) or train_cfg.max_tokens < 1):
        raise ValueError(f"max_tokens must be a positive int, got {train_cfg.max_tokens!r}")
    if isinstance(train_cfg.warmup_ratio, bool) or not math.isfinite(train_cfg.warmup_ratio) or not (0.0 <= train_cfg.warmup_ratio <= 1.0):
        raise ValueError(f"warmup_ratio must be finite in [0.0, 1.0], got {train_cfg.warmup_ratio!r}")
    if isinstance(train_cfg.grad_clip_norm, bool) or not math.isfinite(train_cfg.grad_clip_norm) or train_cfg.grad_clip_norm <= 0.0:
        raise ValueError(f"grad_clip_norm must be finite and > 0.0, got {train_cfg.grad_clip_norm!r}")
    if isinstance(train_cfg.save_every_steps, bool) or not isinstance(train_cfg.save_every_steps, int) or train_cfg.save_every_steps < 0:
        raise ValueError(f"save_every_steps must be >= 0, got {train_cfg.save_every_steps!r}")
    if isinstance(train_cfg.seed, bool) or not isinstance(train_cfg.seed, int):
        raise ValueError(f"seed must be an int, got {train_cfg.seed!r}")
    if train_cfg.init_from is not None and train_cfg.resume is not None:
        raise ValueError("init_from and resume are mutually exclusive")
    if train_cfg.init_from is not None and not str(train_cfg.init_from).strip():
        raise ValueError("init_from must be a non-empty path")
    if train_cfg.resume is not None and not str(train_cfg.resume).strip():
        raise ValueError("resume must be a non-empty path")
    validate_eval_config(train_cfg)

    resolved_device = ("cuda:0" if fire.cuda.is_available() else "cpu") if device is None else str(device)
    act_dtype = ("bf16" if fire.cuda.is_bf16_supported() else "f16") if resolved_device.startswith("cuda") else "f32"

    fire.manual_seed(int(train_cfg.seed))
    model = FireLLM(model_cfg, device=resolved_device)
    groups = partition_params(model, optimizer=train_cfg.optimizer)
    adamw_groups: list[dict[str, object]] = []
    if groups["adamw_decay"]:
        adamw_groups.append({"params": [p for _, p in groups["adamw_decay"]], "weight_decay": train_cfg.weight_decay})
    if groups["adamw_no_decay"]:
        adamw_groups.append({"params": [p for _, p in groups["adamw_no_decay"]], "weight_decay": 0.0})

    adamw_opt = fire.optim.AdamW(adamw_groups, lr=train_cfg.adamw_lr, betas=train_cfg.adamw_betas, eps=train_cfg.adamw_eps)
    muon_params = groups["muon"]
    muon_state: dict[str, fire.Tensor] = {}
    scaler = fire.amp.DynamicScaler(model, init_scale=256.0, enabled=(act_dtype == "f16"))

    if train_cfg.max_steps is not None:
        computed_total_steps = max(int(train_cfg.max_steps), 1)
    elif train_cfg.max_tokens is not None:
        computed_total_steps = max(math.ceil(train_cfg.max_tokens / max(train_cfg.global_batch_tokens, 1)), 1)
    else:
        computed_total_steps = 1
    computed_warmup_steps = min(max(int(round(computed_total_steps * train_cfg.warmup_ratio)), 0), computed_total_steps)
    total_steps, warmup_steps = computed_total_steps, computed_warmup_steps
    step, tokens_seen = 0, 0
    cursor_state: dict[str, object] = {}

    if train_cfg.init_from is not None:
        load_safetensors_model(model, train_cfg.init_from, target_dtype="f32")
    elif train_cfg.resume is not None:
        resumed = load_train_checkpoint(train_cfg.resume, model, adamw_opt, scaler)
        rcfg = resumed["train_cfg"]
        if rcfg.get("stage") != train_cfg.stage:
            raise ValueError(f"Cross-stage resume ({rcfg.get('stage')!r} -> {train_cfg.stage!r}) requires init_from")
        step, muon_state = int(resumed["step"]), resumed["muon_state"]
        tokens_seen, cursor_state = int(resumed["tokens_seen"]), dict(resumed["cursor_state"])
        prev_wr = rcfg.get("warmup_ratio")
        same_budget = (
            rcfg.get("max_steps") == train_cfg.max_steps
            and rcfg.get("max_tokens") == train_cfg.max_tokens
            and rcfg.get("global_batch_tokens") == train_cfg.global_batch_tokens
            and isinstance(prev_wr, (int, float))
            and not isinstance(prev_wr, bool)
            and math.isclose(float(train_cfg.warmup_ratio), float(prev_wr), rel_tol=1e-6, abs_tol=1e-12)
        )
        if same_budget:
            total_steps, warmup_steps = int(resumed["total_steps"]), int(resumed["warmup_steps"])
        else:
            total_steps = max(computed_total_steps, step + 1)
            warmup_steps = min(max(int(round(total_steps * train_cfg.warmup_ratio)), 0), total_steps)

    return {
        "model": model, "model_cfg": model_cfg, "train_cfg": train_cfg, "device": resolved_device, "act_dtype": act_dtype,
        "muon_params": muon_params, "muon_state": muon_state, "adamw_opt": adamw_opt, "scaler": scaler,
        "step": step, "warmup_steps": warmup_steps, "total_steps": total_steps, "tokens_seen": tokens_seen, "cursor_state": cursor_state,
    }

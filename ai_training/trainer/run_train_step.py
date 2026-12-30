"""Execute one prefetch-counted gradient-accumulation training step with DynamicScaler safety."""

from __future__ import annotations

from typing import Any

import fire

from ai_training.model.compute_token_loss import compute_token_loss
from ai_training.model.llm_model import FireLLM
from ai_training.optim.step_muon_group import step_muon_group
from ai_training.optim.update_expert_bias import update_expert_bias
from ai_training.optim.wsd_lr_schedule import wsd_lr_schedule
from ai_training.types.model_config import ModelConfig
from ai_training.types.train_config import TrainConfig


def run_train_step(
    runtime: dict[str, object],
    micro_batches: list[tuple[list[list[int]], list[list[int]]]],
    step: int,
    total_steps: int,
    warmup_steps: int,
) -> dict[str, float | bool]:
    if not micro_batches:
        raise ValueError("micro_batches must be non-empty")
    if any(not inp or len(inp) != len(tgt) for inp, tgt in micro_batches):
        raise ValueError("Each micro-batch must have non-empty matching input and target rows")

    rt: dict[str, Any] = runtime
    model: FireLLM = rt["model"]
    model_cfg: ModelConfig = rt["model_cfg"]
    train_cfg: TrainConfig = rt["train_cfg"]
    device = str(rt["device"])
    act_dtype = str(rt["act_dtype"])
    muon_params: list[tuple[str, fire.Tensor]] = rt["muon_params"]
    muon_state: dict[str, fire.Tensor] = rt["muon_state"]
    adamw_opt: Any = rt["adamw_opt"]
    scaler: Any = rt["scaler"]

    adamw_lr = wsd_lr_schedule(step, total_steps, warmup_steps, train_cfg.adamw_lr, train_cfg.stage)
    muon_lr = wsd_lr_schedule(step, total_steps, warmup_steps, train_cfg.muon_lr, train_cfg.stage)

    def clear_grads() -> None:
        adamw_opt.zero_grad()
        for param in model.parameters():
            param.grad = None

    def accum_loads(
        load_acc: dict[int, fire.Tensor],
        layer_loads: dict[int, fire.Tensor],
    ) -> None:
        with fire.no_grad():
            for layer_idx, counts in layer_loads.items():
                detached = counts.detach()
                load_acc[layer_idx] = (
                    detached if layer_idx not in load_acc else load_acc[layer_idx] + detached
                )

    raw_valid = sum(
        1 for _, tgt_rows in micro_batches for seq in tgt_rows for tok in seq if tok != -100
    )
    global_valid_tokens = max(raw_valid, 1)
    head_w = model.tok_emb.weight if model_cfg.tie_word_embeddings else model.lm_head.weight

    clear_grads()
    loss_sum_val = 0.0
    load_acc: dict[int, fire.Tensor] = {}
    scale_val = float(scaler.scale)

    for inp_rows, tgt_rows in micro_batches:
        input_ids = fire.tensor(inp_rows, dtype="i32", device=device)
        targets = fire.tensor(tgt_rows, dtype="i32", device=device)
        nonpad_mask = (input_ids != 0).to(dtype="f32")
        h_final, layer_loads = model(
            input_ids,
            act_dtype=act_dtype,
            nonpad_mask=nonpad_mask,
            grad_checkpointing=train_cfg.grad_checkpointing,
        )
        loss_m = compute_token_loss(h_final, head_w, targets)
        loss_sum_val += float(loss_m.detach().item())
        ((loss_m / float(global_valid_tokens)) * scale_val).backward()
        if layer_loads:
            accum_loads(load_acc, layer_loads)

    is_finite = bool(scaler.unscale())

    if is_finite:
        fire.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
        adamw_opt.set_lr(adamw_lr)
        adamw_opt.step()
        if muon_params:
            step_muon_group(
                muon_params,
                muon_state,
                lr=muon_lr,
                momentum=train_cfg.muon_momentum,
                weight_decay=train_cfg.weight_decay,
                ns_steps=train_cfg.ns_steps,
                compute_dtype=act_dtype,
            )
        if load_acc:
            update_expert_bias(
                model,
                load_acc,
                gamma=train_cfg.expert_bias_gamma,
                in_cooldown=(step >= int(0.9 * total_steps)),
            )

    clear_grads()
    return {
        "loss": loss_sum_val / float(global_valid_tokens),
        "valid_tokens": float(raw_valid),
        "is_finite": is_finite,
        "adamw_lr": float(adamw_lr),
        "muon_lr": float(muon_lr),
    }

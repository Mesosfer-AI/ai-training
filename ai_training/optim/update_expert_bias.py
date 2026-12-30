"""Auxiliary-loss-free MoE expert bias update with zero-centering and cooldown freeze."""

from __future__ import annotations

import fire

from ai_training.model.llm_model import FireLLM


def update_expert_bias(
    model: FireLLM,
    load_counts_by_layer: dict[int, fire.Tensor],
    gamma: float = 1e-3,
    in_cooldown: bool = False,
) -> None:
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0.0, got {gamma}")
    if in_cooldown or gamma == 0.0 or not load_counts_by_layer:
        return

    with fire.no_grad():
        for layer_idx, counts in load_counts_by_layer.items():
            bias = model.layers[layer_idx].ffn.expert_bias
            c = counts.detach().to(dtype="f32", device=str(bias.device))
            mean_load = c.mean()
            bias.add_((mean_load - c).sign(), alpha=gamma)
            bias.sub_(bias.mean())

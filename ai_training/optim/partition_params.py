"""Partition FireLLM parameters into Muon, AdamW-decay, and AdamW-no-decay groups."""

from __future__ import annotations

import fire

from ai_training.model.llm_model import FireLLM

MUON_LEAVES = frozenset(
    {
        "w_q",
        "w_k",
        "w_v",
        "w_o",
        "w_gate_up",
        "w_down",
        "shared_w_gate_up",
        "shared_w_down",
    }
)


def partition_params(
    model: FireLLM,
    optimizer: str = "muon-adamw",
) -> dict[str, list[tuple[str, fire.Tensor]]]:
    if optimizer not in ("muon-adamw", "adamw"):
        raise ValueError(f"Unsupported optimizer: {optimizer}")

    groups: dict[str, list[tuple[str, fire.Tensor]]] = {
        "muon": [],
        "adamw_decay": [],
        "adamw_no_decay": [],
    }
    for name, param in model.named_parameters():
        if param.ndim < 2:
            groups["adamw_no_decay"].append((name, param))
        elif optimizer == "adamw":
            groups["adamw_decay"].append((name, param))
        elif param.ndim == 2 and name.rsplit(".", 1)[-1] in MUON_LEAVES:
            groups["muon"].append((name, param))
        else:
            groups["adamw_decay"].append((name, param))
    return groups

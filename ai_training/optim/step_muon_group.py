"""Functional Muon step with Nesterov momentum, decoupled decay, and Moonshot RMS scaling."""

from __future__ import annotations

import math

import fire

from ai_training.optim.newton_schulz5 import newton_schulz5


def step_muon_group(
    muon_params: list[tuple[str, fire.Tensor]],
    muon_state: dict[str, fire.Tensor],
    lr: float,
    momentum: float = 0.95,
    weight_decay: float = 0.1,
    ns_steps: int = 5,
    compute_dtype: str = "f32",
) -> None:
    if lr < 0.0:
        raise ValueError(f"lr must be >= 0.0, got {lr}")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0.0, got {weight_decay}")
    if not (0.0 <= momentum < 1.0):
        raise ValueError(f"momentum must be in [0, 1), got {momentum}")

    with fire.no_grad():
        for name, param in muon_params:
            if param.grad is None:
                continue
            g = param.grad.detach().to(dtype="f32")
            buf = muon_state.get(name)
            if buf is None:
                buf = g.clone()
            elif str(buf.device) != str(g.device) or str(buf.dtype) != "f32":
                buf = buf.to(device=str(g.device), dtype="f32").mul_(momentum).add_(g)
            else:
                buf.mul_(momentum).add_(g)
            muon_state[name] = buf

            nesterov = g + momentum * buf
            orth = newton_schulz5(nesterov, steps=ns_steps, compute_dtype=compute_dtype)
            if weight_decay > 0.0:
                param.mul_(1.0 - lr * weight_decay)
            eff_lr = 0.2 * lr * math.sqrt(max(int(param.shape[0]), int(param.shape[1])))
            update = orth if str(param.dtype) == "f32" else orth.to(dtype=str(param.dtype))
            param.add_(update, alpha=-eff_lr)

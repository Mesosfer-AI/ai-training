"""Restore highest complete step-paired training checkpoint and dataloader cursor."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import fire

from ai_training.model.llm_model import FireLLM

CKPT_RE = re.compile(r"^checkpoint_step_(\d{6,})\.safetensors$")
CURSOR_RE = re.compile(r"^dataloader_cursor_step_(\d{6,})\.json$")


def load_train_checkpoint(
    resume_dir: str | Path,
    model: FireLLM,
    adamw_opt: object,
    scaler: object,
) -> dict[str, Any]:
    res_dir = Path(resume_dir)
    if not res_dir.is_dir():
        raise FileNotFoundError(f"Resume directory not found: {res_dir}")

    ckpt_steps: dict[int, Path] = {}
    cursor_steps: dict[int, Path] = {}
    for entry in res_dir.iterdir():
        if not entry.is_file():
            continue
        m_ckpt = CKPT_RE.match(entry.name)
        m_cur = CURSOR_RE.match(entry.name)
        if m_ckpt is not None:
            ckpt_steps[int(m_ckpt.group(1))] = entry
        elif m_cur is not None:
            cursor_steps[int(m_cur.group(1))] = entry

    complete_steps = sorted(set(ckpt_steps) & set(cursor_steps))
    if not complete_steps:
        raise FileNotFoundError(f"No complete checkpoint and cursor pair found in {res_dir}")

    selected_step = complete_steps[-1]
    ckpt: dict[str, Any] = fire.load(ckpt_steps[selected_step], map_location="cpu")
    cursor: dict[str, Any] = json.loads(cursor_steps[selected_step].read_text(encoding="utf-8"))

    if "step" not in ckpt or "step" not in cursor:
        raise ValueError(f"Missing step metadata in checkpoint/cursor pair for step {selected_step}")
    ckpt_step, cursor_step = int(ckpt["step"]), int(cursor["step"])
    if ckpt_step != selected_step or cursor_step != selected_step:
        raise ValueError(f"Step mismatch: pair={selected_step}, ckpt={ckpt_step}, cursor={cursor_step}")

    saved_params: dict[str, fire.Tensor] = ckpt["model_params"]
    saved_buffers: dict[str, fire.Tensor] = ckpt["model_buffers"]
    named_params = list(model.named_parameters())
    named_buffers = [
        (name, buf)
        for name, buf in model.named_buffers()
        if name.endswith(".expert_bias") or name == "expert_bias"
    ]

    for name, param in named_params:
        if str(param.dtype) != "f32":
            raise ValueError(f"Training master weight {name} must be f32, got {param.dtype}")
        if name not in saved_params:
            raise KeyError(f"Missing parameter in training checkpoint: {name}")
        if tuple(saved_params[name].shape) != tuple(param.shape):
            raise ValueError(f"Shape mismatch for {name}: {saved_params[name].shape} != {param.shape}")

    for name, buf in named_buffers:
        if name not in saved_buffers:
            raise KeyError(f"Missing buffer in training checkpoint: {name}")
        if tuple(saved_buffers[name].shape) != tuple(buf.shape):
            raise ValueError(f"Shape mismatch for {name}: {saved_buffers[name].shape} != {buf.shape}")

    def replace_buffer(name: str, src: fire.Tensor) -> None:
        parts = name.split(".")
        parent: Any = model
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        parent.register_buffer(parts[-1], src)

    param_devices: dict[str, str] = {}
    with fire.no_grad():
        for name, param in named_params:
            dev = str(param.device)
            param_devices[name] = dev
            param.copy_(saved_params[name].detach().to(device=dev, dtype="f32"))

        for name, buf in named_buffers:
            src = saved_buffers[name].detach().to(device=str(buf.device), dtype="f32")
            if str(buf.dtype) == "f32":
                buf.copy_(src)
            else:
                replace_buffer(name, src)

    adamw_opt.load_state_dict(ckpt["adamw_state"])
    scaler.load_state_dict(ckpt["scaler_state"])

    default_dev = next(iter(param_devices.values()), "cpu")
    muon_state: dict[str, fire.Tensor] = {
        name: tensor.detach().to(device=param_devices.get(name, default_dev), dtype="f32")
        for name, tensor in ckpt["muon_state"].items()
    }
    return {
        "step": selected_step,
        "muon_state": muon_state,
        "warmup_steps": int(ckpt["warmup_steps"]),
        "total_steps": int(ckpt["total_steps"]),
        "tokens_seen": int(ckpt["tokens_seen"]),
        "cursor_state": cursor,
        "train_cfg": dict(ckpt["train_cfg"]),
    }

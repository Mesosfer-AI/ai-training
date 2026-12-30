"""Load FireLLM weights with explicit target_dtype while preserving f32 expert_bias buffers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import fire

from ai_training.model.llm_model import FireLLM


def load_safetensors_model(
    model: FireLLM,
    checkpoint_dir: str | Path,
    target_dtype: str,
) -> dict[str, Any]:
    if target_dtype not in ("f32", "bf16", "f16"):
        raise ValueError(f"Unsupported target_dtype: {target_dtype}")

    ckpt_dir = Path(checkpoint_dir)
    config_path = ckpt_dir / "config.json"
    weights_path = ckpt_dir / "model.safetensors"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors in {ckpt_dir}")

    cfg_dict: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg_dict, dict):
        raise ValueError("Invalid config.json: expected JSON object")
    if cfg_dict.get("schema_version") != 1 or isinstance(cfg_dict.get("schema_version"), bool):
        raise ValueError(f"Unsupported schema_version: {cfg_dict.get('schema_version')}")
    if cfg_dict.get("special_token_version") != 1 or isinstance(cfg_dict.get("special_token_version"), bool):
        raise ValueError(f"Unsupported special_token_version: {cfg_dict.get('special_token_version')}")
    named_params = list(model.named_parameters())
    named_buffers = [
        (name, buf)
        for name, buf in model.named_buffers()
        if name.endswith(".expert_bias") or name == "expert_bias"
    ]
    load_device = str(named_params[0][1].device) if named_params else "cpu"
    loaded = fire.safetensors.load_file(weights_path, device=load_device)

    for name, param in named_params:
        if name not in loaded:
            raise KeyError(f"Missing parameter in model.safetensors: {name}")
        if tuple(loaded[name].shape) != tuple(param.shape):
            raise ValueError(f"Shape mismatch for {name}: {loaded[name].shape} != {param.shape}")

    for name, buf in named_buffers:
        if name not in loaded:
            raise KeyError(f"Missing buffer in model.safetensors: {name}")
        if tuple(loaded[name].shape) != tuple(buf.shape):
            raise ValueError(f"Shape mismatch for {name}: {loaded[name].shape} != {buf.shape}")

    def replace_buffer(name: str, src: fire.Tensor) -> None:
        parts = name.split(".")
        parent: Any = model
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        parent.register_buffer(parts[-1], src)

    with fire.no_grad():
        for name, param in named_params:
            src = loaded[name].detach().to(device=str(param.device), dtype=target_dtype)
            if str(param.dtype) == target_dtype:
                param.copy_(src)
            else:
                param.data = src

        for name, buf in named_buffers:
            src = loaded[name].detach().to(device=str(buf.device), dtype="f32")
            if str(buf.dtype) == "f32":
                buf.copy_(src)
            else:
                replace_buffer(name, src)

    return cfg_dict

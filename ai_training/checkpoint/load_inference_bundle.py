"""Load an exported FireLLM checkpoint, ModelConfig, tokenizer, and runtime device/dtype."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import fire
from tokenizers import Tokenizer

from ai_training.checkpoint.load_safetensors_model import load_safetensors_model
from ai_training.model.llm_model import FireLLM
from ai_training.types.model_config import ModelConfig


def load_inference_bundle(
    checkpoint_dir: str | Path,
    tokenizer_path: str | Path,
    device: str | None = None,
) -> tuple[FireLLM, ModelConfig, Tokenizer, str, str]:
    ckpt_dir = Path(checkpoint_dir)
    config_path = ckpt_dir / "config.json"
    weights_path = ckpt_dir / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Exported model.safetensors and config.json are required in {ckpt_dir}")
    tok_path = Path(tokenizer_path)
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer file: {tok_path}")
    raw_cfg: Any = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise ValueError("Invalid config.json: expected JSON object")
    schema_ver = raw_cfg.get("schema_version")
    if isinstance(schema_ver, bool) or schema_ver != 1:
        raise ValueError(f"Unsupported schema_version: {schema_ver!r}")
    tok_ver = raw_cfg.get("special_token_version")
    if isinstance(tok_ver, bool) or tok_ver != 1:
        raise ValueError(f"Unsupported special_token_version: {tok_ver!r}")

    valid_fields = {f.name for f in dataclasses.fields(ModelConfig)}
    model_cfg = ModelConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
    tokenizer = Tokenizer.from_file(str(tok_path))
    if tokenizer.get_vocab_size() > model_cfg.vocab_size:
        raise ValueError(f"Tokenizer vocab ({tokenizer.get_vocab_size()}) exceeds model vocab ({model_cfg.vocab_size})")
    resolved_device = ("cuda:0" if fire.cuda.is_available() else "cpu") if device is None else str(device)
    act_dtype = ("bf16" if fire.cuda.is_bf16_supported() else "f16") if resolved_device.startswith("cuda") else "f32"
    model = FireLLM(model_cfg, device=resolved_device)
    load_safetensors_model(model, ckpt_dir, target_dtype=act_dtype)
    return model, model_cfg, tokenizer, resolved_device, act_dtype

"""Atomically export FireLLM weights, f32 expert_bias, config.json, and optional tokenizer."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable

import fire

from ai_training.model.llm_model import FireLLM
from ai_training.types.model_config import ModelConfig


def save_safetensors_model(
    model: FireLLM,
    model_cfg: ModelConfig,
    output_dir: str | Path,
    export_dtype: str = "bf16",
    tokenizer_path: str | None = None,
) -> Path:
    if export_dtype not in ("bf16", "f32"):
        raise ValueError(f"Unsupported export_dtype: {export_dtype}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def atomic_write(target: Path, prefix: str, writer: Callable[[Path], None]) -> None:
        fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix=prefix, suffix=".tmp")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            writer(tmp_path)
            os.replace(tmp_path, target)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    tensors: dict[str, fire.Tensor] = {}
    for name, param in model.named_parameters():
        if model_cfg.tie_word_embeddings and name == "lm_head.weight":
            continue
        tensors[name] = param.detach().to(device="cpu", dtype=export_dtype)

    for name, buf in model.named_buffers():
        if name.endswith(".expert_bias") or name == "expert_bias":
            tensors[name] = buf.detach().to(device="cpu", dtype="f32")

    atomic_write(out_dir / "model.safetensors", ".model_", lambda p: fire.safetensors.save_file(tensors, p))

    cfg_dict = dataclasses.asdict(model_cfg)
    cfg_dict["schema_version"] = 1
    cfg_dict["special_token_version"] = 1
    cfg_text = json.dumps(cfg_dict, indent=2, sort_keys=True) + "\n"
    atomic_write(out_dir / "config.json", ".config_", lambda p: p.write_text(cfg_text, encoding="utf-8"))

    if tokenizer_path is not None:
        src_tok = Path(tokenizer_path).resolve()
        if not src_tok.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {src_tok}")
        dst_tok = (out_dir / "tokenizer.json").resolve()
        if src_tok != dst_tok:
            atomic_write(out_dir / "tokenizer.json", ".tok_", lambda p: shutil.copyfile(src_tok, p))

    return out_dir

"""Atomically persist pickle-free training checkpoint bundle followed by dataloader cursor."""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import fire

from ai_training.model.llm_model import FireLLM
from ai_training.types.train_config import TrainConfig


def save_train_checkpoint(
    output_dir: str | Path,
    step: int,
    model: FireLLM,
    adamw_opt: object,
    muon_state: dict[str, fire.Tensor],
    scaler: object,
    train_cfg: TrainConfig,
    warmup_steps: int,
    total_steps: int,
    tokens_seen: int,
    cursor_state: dict[str, object],
) -> tuple[Path, Path]:
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")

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

    train_cfg_dict = dataclasses.asdict(train_cfg) if dataclasses.is_dataclass(train_cfg) else dict(train_cfg)
    bundle: dict[str, Any] = {
        "model_params": {
            name: param.detach().to(device="cpu", dtype="f32")
            for name, param in model.named_parameters()
        },
        "model_buffers": {
            name: buf.detach().to(device="cpu", dtype="f32")
            for name, buf in model.named_buffers()
            if name.endswith(".expert_bias") or name == "expert_bias"
        },
        "adamw_state": adamw_opt.state_dict(),
        "muon_state": {
            name: tensor.detach().to(device="cpu", dtype="f32")
            for name, tensor in muon_state.items()
        },
        "scaler_state": scaler.state_dict(),
        "step": int(step),
        "warmup_steps": int(warmup_steps),
        "total_steps": int(total_steps),
        "tokens_seen": int(tokens_seen),
        "train_cfg": train_cfg_dict,
    }

    ckpt_path = out_dir / f"checkpoint_step_{step:06d}.safetensors"
    atomic_write(ckpt_path, ".ckpt_", lambda p: fire.save(bundle, p))

    cursor_state["step"] = int(step)
    cursor_text = json.dumps(cursor_state, indent=2, sort_keys=True) + "\n"
    cursor_path = out_dir / f"dataloader_cursor_step_{step:06d}.json"
    atomic_write(cursor_path, ".cursor_", lambda p: p.write_text(cursor_text, encoding="utf-8"))

    return (ckpt_path, cursor_path)

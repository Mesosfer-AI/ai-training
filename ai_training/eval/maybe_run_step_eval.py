"""Run periodic or final stage validation and atomically update eval_history.jsonl."""

from __future__ import annotations

import json
from typing import Any

from tokenizers import Tokenizer

from ai_training.eval.atomic_write_text import atomic_write_text
from ai_training.eval.evaluate_stage import evaluate_stage
from ai_training.types.train_config import TrainConfig


def maybe_run_step_eval(
    val_state: dict[str, object] | None,
    runtime: dict[str, object],
    tokenizer: Tokenizer,
    step: int,
    tokens_seen: int,
    is_final: bool = False,
) -> None:
    if val_state is None:
        return
    train_cfg: Any = runtime["train_cfg"]
    if not isinstance(train_cfg, TrainConfig):
        raise TypeError("runtime['train_cfg'] must be a TrainConfig")
    every = int(train_cfg.eval_every_steps)
    due = (val_state["last_eval_step"] != step) if is_final else (every > 0 and step > 0 and step % every == 0)
    if not due:
        return

    model: Any = runtime["model"]
    model_cfg: Any = runtime["model_cfg"]
    batches: Any = val_state["batches"]
    report = evaluate_stage(
        model, model_cfg, batches, tokenizer, train_cfg.stage, str(runtime["act_dtype"]), str(runtime["device"])
    )
    entry: dict[str, object] = {"step": int(step), "tokens_seen": int(tokens_seen), **report}
    prev_history: Any = val_state["history"]
    history: list[dict[str, object]] = [r for r in prev_history if int(r["step"]) < step] + [entry]
    text = "".join(json.dumps(r, allow_nan=False, sort_keys=True) + "\n" for r in history)
    history_path: Any = val_state["history_path"]
    atomic_write_text(history_path, text)
    prev_runs: Any = val_state["eval_runs"]
    val_state["history"] = history
    val_state["last_eval_step"] = int(step)
    val_state["eval_runs"] = int(prev_runs) + 1

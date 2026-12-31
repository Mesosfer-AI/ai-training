"""Run periodic, checkpoint-aligned, or final stage validation and update eval_history.jsonl."""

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
    on_checkpoint: bool = False,
) -> tuple[dict[str, object] | None, bool]:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be >= 0, got {step!r}")
    if isinstance(tokens_seen, bool) or not isinstance(tokens_seen, int) or tokens_seen < 0:
        raise ValueError(f"tokens_seen must be >= 0, got {tokens_seen!r}")
    if val_state is None:
        return (None, False)
    train_cfg: Any = runtime["train_cfg"]
    if not isinstance(train_cfg, TrainConfig):
        raise TypeError("runtime['train_cfg'] must be a TrainConfig")
    every = int(train_cfg.eval_every_steps)
    trigger_due = bool(is_final) or bool(on_checkpoint) or (every > 0 and step > 0 and step % every == 0)
    if not trigger_due:
        return (None, False)

    last_eval = val_state.get("last_eval_step")
    prev_history: Any = val_state["history"]
    last_row = prev_history[-1] if prev_history else None
    last_step = last_row.get("step") if isinstance(last_row, dict) else None
    already_done = (
        not isinstance(last_eval, bool) and isinstance(last_eval, int) and last_eval == step
        and not isinstance(last_step, bool) and isinstance(last_step, int) and last_step == step
    )
    if already_done:
        return (last_row, False)

    model: Any = runtime["model"]
    model_cfg: Any = runtime["model_cfg"]
    batches: Any = val_state["batches"]
    report = evaluate_stage(
        model, model_cfg, batches, tokenizer, train_cfg.stage, str(runtime["act_dtype"]), str(runtime["device"])
    )
    entry: dict[str, object] = {"step": int(step), "tokens_seen": int(tokens_seen), **report}
    history: list[dict[str, object]] = [r for r in prev_history if int(r["step"]) < step] + [entry]
    text = "".join(json.dumps(r, allow_nan=False, sort_keys=True) + "\n" for r in history)
    history_path: Any = val_state["history_path"]
    atomic_write_text(history_path, text)
    prev_runs: Any = val_state["eval_runs"]
    val_state["history"] = history
    val_state["last_eval_step"] = int(step)
    val_state["eval_runs"] = int(prev_runs) + 1
    return (entry, True)

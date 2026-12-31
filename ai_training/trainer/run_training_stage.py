"""Run a complete single-GPU Pretrain, Mid-Train, or SFT stage with atomic checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from ai_training.checkpoint.save_safetensors_model import save_safetensors_model
from ai_training.checkpoint.save_train_checkpoint import save_train_checkpoint
from ai_training.configs.load_mix_config import load_mix_config
from ai_training.eval.maybe_run_step_eval import maybe_run_step_eval
from ai_training.eval.prepare_val_state import prepare_val_state
from ai_training.model.llm_model import FireLLM
from ai_training.trainer.build_stage_batches import build_stage_batches
from ai_training.trainer.run_train_step import run_train_step
from ai_training.trainer.setup_train_runtime import setup_train_runtime
from ai_training.types.model_config import ModelConfig
from ai_training.types.train_config import TrainConfig


def run_training_stage(
    train_cfg: TrainConfig,
    model_cfg: ModelConfig,
    device: str | None = None,
) -> dict[str, object]:
    if train_cfg.max_steps is None and train_cfg.max_tokens is None:
        raise ValueError("At least one of max_steps or max_tokens must be set")

    runtime = setup_train_runtime(train_cfg, model_cfg, device=device)
    mix_cfg = load_mix_config(train_cfg.mix_config_path)
    tokenizer = Tokenizer.from_file(train_cfg.tokenizer_path)

    model: FireLLM = runtime["model"]
    adamw_opt: Any = runtime["adamw_opt"]
    muon_state: dict[str, Any] = runtime["muon_state"]
    scaler: Any = runtime["scaler"]
    cursor_state: dict[str, object] = runtime["cursor_state"]
    step = int(runtime["step"])
    warmup_steps = int(runtime["warmup_steps"])
    total_steps = int(runtime["total_steps"])
    tokens_seen = int(runtime["tokens_seen"])

    batch_iter = build_stage_batches(
        train_cfg.stage, mix_cfg, tokenizer, train_cfg.seq_len,
        train_cfg.micro_batch_size, train_cfg.fim_prob, cursor_state, seed=train_cfg.seed,
    )

    max_steps = train_cfg.max_steps
    max_tokens = train_cfg.max_tokens
    micro_tokens = train_cfg.micro_batch_size * train_cfg.seq_len

    def compute_n_micro(cur_step: int, cur_tokens: int) -> int:
        if max_steps is not None and max_tokens is not None:
            rem_steps = max(max_steps - cur_step, 1)
            rem_tokens = max(max_tokens - cur_tokens, micro_tokens)
            raw_target = min(train_cfg.global_batch_tokens, max(micro_tokens, rem_tokens // rem_steps))
        elif max_tokens is not None:
            rem_tokens = max(max_tokens - cur_tokens, micro_tokens)
            raw_target = min(train_cfg.global_batch_tokens, rem_tokens)
        else:
            raw_target = max(train_cfg.global_batch_tokens, micro_tokens)
        return max(raw_target // micro_tokens, 1)

    def pull_batches(count: int) -> list[tuple[list[list[int]], list[list[int]]]]:
        pulled: list[tuple[list[list[int]], list[list[int]]]] = []
        for _ in range(count):
            batch = next(batch_iter, None)
            if batch is None:
                break
            pulled.append(batch)
        return pulled

    last_loss = 0.0
    same_resume_dir = train_cfg.resume is not None and Path(train_cfg.resume).resolve() == Path(train_cfg.output_dir).resolve()
    last_saved_step: int | None = step if same_resume_dir else None
    val_state = prepare_val_state(train_cfg, mix_cfg, tokenizer, step, same_resume_dir)

    while (max_steps is None or step < max_steps) and (max_tokens is None or tokens_seen < max_tokens):
        micro_batches = pull_batches(compute_n_micro(step, tokens_seen))
        if not micro_batches:
            break
        metrics = run_train_step(runtime, micro_batches, step, total_steps, warmup_steps)
        last_loss = float(metrics["loss"])
        step += 1
        tokens_seen += sum(len(seq) for inp_rows, _ in micro_batches for seq in inp_rows)
        runtime["step"] = step
        runtime["tokens_seen"] = tokens_seen
        maybe_run_step_eval(val_state, runtime, tokenizer, step, tokens_seen, is_final=False)
        if train_cfg.save_every_steps > 0 and step % train_cfg.save_every_steps == 0:
            save_train_checkpoint(
                train_cfg.output_dir, step, model, adamw_opt, muon_state, scaler,
                train_cfg, warmup_steps, total_steps, tokens_seen, cursor_state,
            )
            last_saved_step = step

    if last_saved_step != step:
        save_train_checkpoint(
            train_cfg.output_dir, step, model, adamw_opt, muon_state, scaler,
            train_cfg, warmup_steps, total_steps, tokens_seen, cursor_state,
        )

    maybe_run_step_eval(val_state, runtime, tokenizer, step, tokens_seen, is_final=True)
    save_safetensors_model(
        model, model_cfg, train_cfg.output_dir, export_dtype=train_cfg.export_dtype, tokenizer_path=train_cfg.tokenizer_path,
    )
    summary: dict[str, object] = {"step": step, "tokens_seen": tokens_seen, "last_loss": last_loss, "output_dir": str(train_cfg.output_dir)}
    if val_state is not None:
        hist: Any = val_state["history"]
        summary["eval_runs"] = val_state["eval_runs"]
        summary["eval_history_len"] = len(hist)
        summary["last_eval"] = hist[-1] if hist else None
    return summary

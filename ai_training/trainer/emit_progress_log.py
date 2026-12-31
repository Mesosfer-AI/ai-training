"""Format and flush a live checkpoint or validation progress telemetry line."""

from __future__ import annotations

import math
from typing import Any


def emit_progress_log(
    log_stream: Any,
    stage: str,
    is_checkpoint: bool,
    step: int,
    tokens_seen: int,
    train_loss: float | None,
    eval_entry: dict[str, object] | None,
) -> None:
    if log_stream is None:
        return

    def fmt_metric(val: object, prec: str) -> str:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return "n/a"
        try:
            num = float(val)
        except OverflowError:
            return "n/a"
        return format(num, prec) if math.isfinite(num) else "n/a"

    prefix = f"[{stage}] saved checkpoint_step_{step:06d}" if is_checkpoint else f"[{stage}] eval step_{step:06d}"
    parts: list[str] = [prefix, f"tokens={tokens_seen}"]
    if train_loss is not None:
        parts.append(f"train_loss={fmt_metric(train_loss, '.4f')}")
    if eval_entry is not None:
        parts.append(f"val_loss={fmt_metric(eval_entry.get('loss'), '.4f')}")
        parts.append(f"val_bpb={fmt_metric(eval_entry.get('bpb'), '.4f')}")
        parts.append(f"val_ppl={fmt_metric(eval_entry.get('ppl'), '.2f')}")
    log_stream.write(" | ".join(parts) + "\n")
    log_stream.flush()

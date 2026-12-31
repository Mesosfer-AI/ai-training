"""Accumulate micro-batches up to the step token target counting strictly non-pad tokens."""

from __future__ import annotations

from collections.abc import Iterator


def pull_token_batches(
    batch_iter: Iterator[tuple[list[list[int]], list[list[int]]]],
    cur_step: int,
    cur_tokens: int,
    global_batch_tokens: int,
    max_steps: int | None,
    max_tokens: int | None,
) -> tuple[list[tuple[list[list[int]], list[list[int]]]], int]:
    if isinstance(global_batch_tokens, bool) or not isinstance(global_batch_tokens, int) or global_batch_tokens < 1:
        raise ValueError(f"global_batch_tokens must be >= 1, got {global_batch_tokens!r}")
    if isinstance(cur_step, bool) or not isinstance(cur_step, int) or cur_step < 0:
        raise ValueError(f"cur_step must be >= 0, got {cur_step!r}")
    if isinstance(cur_tokens, bool) or not isinstance(cur_tokens, int) or cur_tokens < 0:
        raise ValueError(f"cur_tokens must be >= 0, got {cur_tokens!r}")

    if max_steps is not None and max_tokens is not None:
        rem_steps = max(max_steps - cur_step, 1)
        rem_tokens = max(max_tokens - cur_tokens, 1)
        target = min(global_batch_tokens, max(1, rem_tokens // rem_steps))
    elif max_tokens is not None:
        target = min(global_batch_tokens, max(max_tokens - cur_tokens, 1))
    else:
        target = max(global_batch_tokens, 1)

    pulled: list[tuple[list[list[int]], list[list[int]]]] = []
    acc = 0
    while acc < target:
        batch = next(batch_iter, None)
        if batch is None:
            break
        mb_toks = sum(1 for seq in batch[0] for tok in seq if tok != 0)
        if mb_toks <= 0:
            raise ValueError("Micro-batch contains 0 non-pad tokens")
        pulled.append(batch)
        acc += mb_toks
    return pulled, acc

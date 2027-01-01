"""Warm-initialize unseen Stage 3 SFT special-token rows in-place preserving parameter handles."""

from __future__ import annotations

import fire

from ai_training.model.llm_model import FireLLM

SFT_OPEN_IDS = frozenset({8, 9, 10, 11, 12, 16, 24, 26, 27, 28, 29})
SFT_MID_CLOSE_IDS = frozenset({17, 25})
SFT_TURN_CLOSE_ID = 13
SFT_ALL_IDS = SFT_OPEN_IDS | SFT_MID_CLOSE_IDS | {SFT_TURN_CLOSE_ID}


def init_sft_special_tokens(model: FireLLM, seed: int = 42) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")

    targets: list[tuple[fire.Tensor, int, bool]] = [
        (model.tok_emb.weight, int(seed), bool(model.cfg.tie_word_embeddings))
    ]
    if not model.cfg.tie_word_embeddings:
        targets.append((model.lm_head.weight, int(seed) + 10007, True))

    for param, p_seed, is_out_head in targets:
        if param.ndim != 2 or str(param.dtype) != "f32" or int(param.shape[0]) <= 64:
            raise ValueError(
                f"Expected 2D f32 embedding with vocab_size > 64, got shape={tuple(param.shape)}, dtype={param.dtype}"
            )
        if str(param.device) == "meta":
            continue
        with fire.no_grad():
            dev = str(param.device)
            vocab_size, dim = int(param.shape[0]), int(param.shape[1])
            base = param.detach()
            prefix_64 = base.narrow(0, 0, 64)
            content = base.narrow(0, 64, vocab_size - 64)
            mean_row = content.mean(dim=0, keepdim=True)
            diff = content - mean_row
            std_row = (diff * diff).mean(dim=0, keepdim=True).sqrt().clamp(min=1e-6)
            eos_row = base.narrow(0, 2, 1)
            noise_64 = fire.randn((64, dim), seed=(p_seed & 0xFFFFFFFFFFFFFFFF), dtype="f32", device=dev)
            open_rows = mean_row + noise_64 * (std_row * 0.50)
            if not is_out_head:
                all_mask = fire.tensor([[idx in SFT_ALL_IDS] for idx in range(64)], dtype="bool", device=dev)
                new_prefix = fire.where(all_mask, open_rows, prefix_64)
            else:
                open_mask = fire.tensor([[idx in SFT_OPEN_IDS] for idx in range(64)], dtype="bool", device=dev)
                mid_mask = fire.tensor([[idx in SFT_MID_CLOSE_IDS] for idx in range(64)], dtype="bool", device=dev)
                turn_mask = fire.tensor([[idx == SFT_TURN_CLOSE_ID] for idx in range(64)], dtype="bool", device=dev)
                mid_rows = eos_row * 0.20 + mean_row * 0.80 + noise_64 * (std_row * 0.25)
                turn_rows = eos_row * 0.50 + mean_row * 0.50 + noise_64 * (std_row * 0.25)
                new_prefix = fire.where(open_mask, open_rows, prefix_64)
                new_prefix = fire.where(mid_mask, mid_rows, new_prefix)
                new_prefix = fire.where(turn_mask, turn_rows, new_prefix)
            new_full = fire.cat([new_prefix, content], dim=0)
            param.copy_(new_full)

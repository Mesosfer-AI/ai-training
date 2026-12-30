"""Sample the next token ID via greedy argmax or temperature, top-k, and top-p multinomial."""

from __future__ import annotations

import math

import fire
import fire.nn.functional as F


def sample_next_token(
    logits_f32: fire.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> int:
    if logits_f32.ndim != 1 or int(logits_f32.shape[0]) == 0:
        raise ValueError(f"logits_f32 must be non-empty 1D [V], got shape {tuple(logits_f32.shape)}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f"top_k must be a non-negative int, got {top_k!r}")
    if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p!r}")

    logits = logits_f32.to(dtype="f32")
    if float(fire.isnan(logits).to(dtype="f32").sum().item()) > 0.0:
        raise ValueError("logits contain NaN")
    if float(((logits > 0.0) & fire.isinf(logits)).to(dtype="f32").sum().item()) > 0.0:
        raise ValueError("logits contain +inf")
    if float(fire.isfinite(logits).to(dtype="f32").sum().item()) == 0.0:
        raise ValueError("all logits are non-finite")
    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())

    scaled = (logits - logits.max()) / float(temperature)
    vocab_size = int(scaled.shape[0])
    use_topk = 0 < top_k < vocab_size
    if not use_topk and top_p == 1.0:
        return int(fire.multinomial(F.softmax(scaled, dim=-1), 1).item())

    dev = str(scaled.device)
    if use_topk:
        vals, idxs = scaled.topk(top_k, dim=-1)
    else:
        vals, idxs = scaled.sort(dim=-1, descending=True)

    if top_p < 1.0:
        probs = F.softmax(vals, dim=-1)
        cum = fire.cumsum(probs, dim=-1)
        shifted = fire.cat([fire.zeros((1,), dtype="f32", device=dev), cum[:-1]], dim=0)
        first_mask = fire.arange(0, int(vals.shape[0]), dtype="i32", device=dev) == 0
        keep = ((shifted < float(top_p)) | first_mask) & fire.isfinite(vals)
        vals = fire.where(keep, vals, fire.full_like(vals, float("-inf")))

    final_probs = F.softmax(vals, dim=-1)
    picked = int(fire.multinomial(final_probs, 1).item())
    return int(idxs[picked].item())

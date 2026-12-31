"""Score one pre-shifted evaluation sequence for per-token NLL and optional argmax predictions."""

from __future__ import annotations

import fire
import fire.nn.functional as F

from ai_training.model.llm_model import FireLLM


def score_eval_batch(
    model: FireLLM,
    head_w: fire.Tensor,
    head_w_f32: fire.Tensor,
    inp_row: list[int],
    tgt_row: list[int],
    act_dtype: str,
    device: str,
    need_preds: bool = False,
) -> tuple[list[float], list[int]]:
    if not inp_row or len(inp_row) != len(tgt_row):
        raise ValueError("inp_row and tgt_row must be non-empty and have equal length")

    def compute_preds(flat_h: fire.Tensor) -> list[int]:
        n_tok = len(tgt_row)
        preds = [-1] * n_tok
        for start in range(0, n_tok, 512):
            end = min(start + 512, n_tok)
            if all(t == -100 for t in tgt_row[start:end]):
                continue
            h_c = flat_h.narrow(0, start, end - start)
            if head_w.dtype == "f32" and act_dtype != "f32":
                logits_c = F.linear_fp32_grad(h_c, head_w, fp32_out=True)
            else:
                raw_c = F.linear(h_c, head_w)
                logits_c = raw_c if raw_c.dtype == "f32" else raw_c.to(dtype="f32")
            preds[start:end] = [int(p) for p in logits_c.argmax(dim=-1).detach().to(device="cpu").tolist()]
        return preds

    with fire.no_grad():
        input_ids = fire.tensor([inp_row], dtype="i32", device=device)
        targets = fire.tensor(tgt_row, dtype="i32", device=device)
        nonpad_mask = (input_ids != 0).to(dtype="f32")
        h_final, _ = model(input_ids, act_dtype=act_dtype, nonpad_mask=nonpad_mask, grad_checkpointing=False)
        flat_h = h_final.reshape(-1, int(h_final.shape[-1]))
        h_f32 = flat_h if flat_h.dtype == "f32" else flat_h.to(dtype="f32")
        nll_t = F.linear_cross_entropy(
            h_f32, head_w_f32, targets, ignore_index=-100, reduction="none", chunk_size=512
        )
        token_nlls = [float(v) for v in nll_t.detach().to(device="cpu").tolist()]
        if not need_preds:
            return token_nlls, []
        return token_nlls, compute_preds(flat_h)

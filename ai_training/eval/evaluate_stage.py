"""Evaluate a FireLLM checkpoint over pre-built stage batches with algebraic metrics."""

from __future__ import annotations

import math
from typing import Any

from tokenizers import Tokenizer

from ai_training.eval.accumulate_sft_spans import accumulate_sft_spans
from ai_training.eval.build_token_byte_table import build_token_byte_table
from ai_training.eval.score_eval_batch import score_eval_batch
from ai_training.model.llm_model import FireLLM
from ai_training.types.model_config import ModelConfig
from ai_training.types.special_tokens import SpecialTokenTable


def evaluate_stage(
    model: FireLLM,
    model_cfg: ModelConfig,
    batches: dict[str, object],
    tokenizer: Tokenizer,
    stage: str,
    act_dtype: str,
    device: str,
) -> dict[str, object]:
    if stage not in ("pretrain", "midtrain", "sft"):
        raise ValueError(f"Unsupported stage: {stage!r}")
    head_w = model.tok_emb.weight if model_cfg.tie_word_embeddings else model.lm_head.weight
    head_w_f32 = head_w if head_w.dtype == "f32" else head_w.to(dtype="f32")
    byte_table = build_token_byte_table(tokenizer, model_cfg.vocab_size)
    table_len, ln2, is_sft, tokens = len(byte_table), math.log(2.0), stage == "sft", SpecialTokenTable()

    def summarize(nll_sum: float, valid_cnt: int, byte_cnt: int) -> dict[str, object]:
        loss = (nll_sum / valid_cnt) if valid_cnt > 0 else None
        ppl = math.exp(min(loss, 80.0)) if loss is not None else None
        bpb = (nll_sum / (byte_cnt * ln2)) if (valid_cnt > 0 and byte_cnt > 0) else None
        return {"loss": loss, "ppl": ppl, "bpb": bpb, "valid_tokens": valid_cnt, "target_bytes": byte_cnt}

    def tally_row(tgt_row: list[int], token_nlls: list[float], halves: list[float] | None) -> tuple[float, int, int]:
        nll_sum, valid_cnt, byte_cnt, half = 0.0, 0, 0, len(tgt_row) // 2
        for idx, (tid, nll) in enumerate(zip(tgt_row, token_nlls)):
            if tid == -100:
                continue
            nll_sum += nll
            valid_cnt += 1
            byte_cnt += byte_table[tid] if 0 <= tid < table_len else 0
            if halves is not None:
                off = 0 if idx < half else 2
                halves[off] += nll
                halves[off + 1] += 1.0
        return nll_sum, valid_cnt, byte_cnt

    def score_pairs(
        pairs: list[tuple[list[int], list[int]]], halves: list[float] | None, sft_stats: dict[str, float] | None
    ) -> tuple[float, int, int]:
        nll_sum, valid_cnt, byte_cnt = 0.0, 0, 0
        for inp_row, tgt_row in pairs:
            token_nlls, pred_ids = score_eval_batch(
                model, head_w, head_w_f32, inp_row, tgt_row, act_dtype, device, need_preds=(sft_stats is not None)
            )
            r_nll, r_cnt, r_bytes = tally_row(tgt_row, token_nlls, halves)
            nll_sum, valid_cnt, byte_cnt = nll_sum + r_nll, valid_cnt + r_cnt, byte_cnt + r_bytes
            if sft_stats is not None:
                accumulate_sft_spans(inp_row, tgt_row, token_nlls, pred_ids, sft_stats, tokens)
        return nll_sum, valid_cnt, byte_cnt

    def build_stage_metrics(
        halves: list[float], sft_stats: dict[str, float], fim_pairs: list[tuple[list[int], list[int]]]
    ) -> dict[str, object]:
        if is_sft:
            total_cnt = int(sft_stats.get("total_cnt", 0.0))
            out: dict[str, object] = {"token_acc": (sft_stats["total_hit"] / total_cnt) if total_cnt > 0 else None}
            for name in ("think", "tool_call", "reply", "boundary"):
                cnt = int(sft_stats.get(f"{name}_cnt", 0.0))
                out[f"{name}_loss"] = (sft_stats[f"{name}_nll"] / cnt) if cnt > 0 else None
                out[f"{name}_token_acc"] = (sft_stats[f"{name}_hit"] / cnt) if cnt > 0 else None
                out[f"{name}_valid_tokens"] = cnt
            return out
        e_cnt, l_cnt = int(halves[1]), int(halves[3])
        e_loss = (halves[0] / e_cnt) if e_cnt > 0 else None
        l_loss = (halves[2] / l_cnt) if l_cnt > 0 else None
        gain = (e_loss - l_loss) if (e_loss is not None and l_loss is not None) else None
        fim_sum = summarize(*score_pairs(fim_pairs, None, None))
        return {
            "early_loss": e_loss, "late_loss": l_loss, "long_context_gain": gain,
            "early_valid_tokens": e_cnt, "late_valid_tokens": l_cnt,
            "fim_loss": fim_sum["loss"], "fim_ppl": fim_sum["ppl"],
            "fim_bpb": fim_sum["bpb"], "fim_valid_tokens": fim_sum["valid_tokens"],
        }

    sources: Any = batches.get("sources", [])
    fim_pairs: Any = batches.get("fim_batches", [])
    halves: list[float] = [0.0, 0.0, 0.0, 0.0]
    sft_stats: dict[str, float] = {}
    by_source: dict[str, dict[str, object]] = {}
    tot_nll, tot_cnt, tot_bytes, w_num, w_sum = 0.0, 0, 0, 0.0, 0.0
    for sid, weight, pairs in sources:
        s_nll, s_cnt, s_bytes = score_pairs(pairs, None if is_sft else halves, sft_stats if is_sft else None)
        src_sum = summarize(s_nll, s_cnt, s_bytes)
        by_source[str(sid)] = src_sum
        tot_nll, tot_cnt, tot_bytes = tot_nll + s_nll, tot_cnt + s_cnt, tot_bytes + s_bytes
        if src_sum["loss"] is not None:
            w_val = float(weight)
            w_num, w_sum = w_num + w_val * float(src_sum["loss"]), w_sum + w_val
    top = summarize(tot_nll, tot_cnt, tot_bytes)
    return {
        "stage": stage, "loss": top["loss"], "weighted_loss": (w_num / w_sum) if w_sum > 0.0 else None,
        "ppl": top["ppl"], "bpb": top["bpb"], "valid_tokens": top["valid_tokens"],
        "target_bytes": top["target_bytes"], "by_source": by_source,
        "stage_metrics": build_stage_metrics(halves, sft_stats, fim_pairs),
    }

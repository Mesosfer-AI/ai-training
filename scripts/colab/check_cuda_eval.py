"""Verify CUDA periodic stage eval, exported pretrain FIM eval, and MoE SFT argmax eval with zero CPU fallback."""

from __future__ import annotations

import json, math, sys, tempfile
from pathlib import Path
from typing import Any

import fire, pyarrow as pa, pyarrow.parquet as pq

from ai_training.checkpoint.load_inference_bundle import load_inference_bundle
from ai_training.checkpoint.save_safetensors_model import save_safetensors_model
from ai_training.configs.get_scale_preset import get_scale_preset
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.configs.load_mix_config import load_mix_config
from ai_training.eval.build_eval_batches import build_eval_batches
from ai_training.eval.evaluate_stage import evaluate_stage
from ai_training.model.llm_model import FireLLM
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer
from ai_training.trainer.run_training_stage import run_training_stage
from ai_training.types.train_config import TrainConfig


def check_cuda_eval(device: str = "cuda:0") -> dict[str, object]:
    if "torch" in sys.modules:
        raise AssertionError("torch must not be present in sys.modules")

    def write_json(path: Path, payload: dict[str, object]) -> Path:
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def assert_sft_ok(rep: dict[str, Any]) -> None:
        sm, spans = rep["stage_metrics"], ("think", "tool_call", "reply", "boundary")
        assert all(math.isfinite(float(rep[k])) for k in ("loss", "weighted_loss", "ppl", "bpb"))
        assert all(math.isfinite(float(sm[k])) for k in ("token_acc", "think_loss", "tool_call_loss", "reply_loss", "boundary_loss"))
        assert 0.0 <= float(sm["token_acc"]) <= 1.0 and all(int(sm[f"{k}_valid_tokens"]) > 0 for k in spans)
        assert sum(int(sm[f"{k}_valid_tokens"]) for k in spans) == int(rep["valid_tokens"])

    def build_fixtures(tmp: Path) -> dict[str, Any]:
        corpus = tmp / "corpus.txt"
        corpus.write_text(
            "You are a helpful assistant computing results with calculator and code.\n"
            "def add(a, b):\n    return a + b\ndef mul(x, y):\n    val = x * y\n    return val\n"
            "The quick brown fox jumps over the lazy dog across many training documents.\n"
            "Use calculator tool for expr 6*7 and return the final numeric result 42.\n",
            encoding="utf-8",
        )
        tok_path = tmp / "tok.json"
        tok = train_bpe_tokenizer([str(corpus)], str(tok_path), vocab_size=512)
        tr_p, tr_c = tmp / "tr_prose.parquet", tmp / "tr_code.parquet"
        va_p, va_c, va_s = tmp / "val_prose.parquet", tmp / "val_code.parquet", tmp / "val_sft.parquet"
        pq.write_table(pa.Table.from_pylist([{"text": f"Training prose document {i}. " * 14} for i in range(6)]), tr_p)
        pq.write_table(pa.Table.from_pylist([{"text": f"def add_{i}(a, b):\n    return a + b + {i}\n" * 6} for i in range(6)]), tr_c)
        pq.write_table(pa.Table.from_pylist([{"text": f"Validation prose story {i} with tokens. " * 14} for i in range(6)]), va_p)
        pq.write_table(pa.Table.from_pylist([{"text": f"def mul_{i}(x, y):\n    return x * y + {i}\n" * 6} for i in range(6)]), va_c)
        tools = [{"name": "calculator", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}]
        sft_rows = [{"mode": "think", "system": "Sys.", "tools": tools, "turns": [{"user": "6*7", "tool_exchanges": [{"think": "Use calculator.", "tool_calls": [{"id": "c1", "name": "calculator", "arguments": {"expr": "6*7"}}], "outputs": [{"id": "c1", "name": "calculator", "result": 42}]}], "final_think": "Done.", "reply": "Result 42."}]}]
        pq.write_table(pa.Table.from_pylist(sft_rows), va_s)
        return {
            "tok": tok, "tok_path": tok_path,
            "tr_pre": write_json(tmp / "tr_pre.json", {"stage": "pretrain", "name": "tr", "seed": 11, "sources": [{"source_id": "prose", "path": str(tr_p), "weight": 0.6, "is_code": False}, {"source_id": "code", "path": str(tr_c), "weight": 0.4, "is_code": True}]}),
            "val_pre": write_json(tmp / "val_pre.json", {"stage": "pretrain", "name": "vp", "seed": 11, "sources": [{"source_id": "prose", "path": str(va_p), "weight": 0.6, "is_code": False}, {"source_id": "code", "path": str(va_c), "weight": 0.4, "is_code": True}]}),
            "val_sft": write_json(tmp / "val_sft.json", {"stage": "sft", "name": "vs", "seed": 11, "sources": [{"source_id": "sft", "path": str(va_s), "weight": 1.0, "max_think_tokens": 128}]}),
        }

    act_dtype = "bf16" if fire.cuda.is_bf16_supported() else "f16"
    try:
        with tempfile.TemporaryDirectory(prefix="colab_eval_", ignore_cleanup_errors=True) as td:
            tmp = Path(td)
            fx = build_fixtures(tmp)
            tok, tok_path, out_dir = fx["tok"], fx["tok_path"], tmp / "tiny_run"
            fire.reset_execution_stats()
            tcfg = TrainConfig("pretrain", "tiny", str(fx["tr_pre"]), str(tok_path), str(out_dir), 64, 64, max_tokens=128, max_steps=2, export_dtype="bf16", val_mix_config_path=str(fx["val_pre"]), eval_every_steps=1, eval_batches=1, seed=7)
            train_res: Any = run_training_stage(tcfg, get_scale_preset("tiny"), device=device)
            assert int(train_res["step"]) == 2 and int(train_res["eval_runs"]) == 2 and int(train_res["eval_history_len"]) == 2
            assert math.isfinite(float(train_res["last_loss"])) and math.isfinite(float(train_res["last_eval"]["loss"]))

            loaded_m, loaded_cfg, loaded_tok, loaded_dev, loaded_dt = load_inference_bundle(out_dir, tok_path, device=device)
            assert loaded_dev == device and loaded_dt == act_dtype and all(str(p.dtype) == act_dtype for p in loaded_m.parameters())
            pre_batches = build_eval_batches("pretrain", load_mix_config(fx["val_pre"]), loaded_tok, 64, 1)
            pre_rep: Any = evaluate_stage(loaded_m, loaded_cfg, pre_batches, loaded_tok, "pretrain", loaded_dt, loaded_dev)
            pre_sm = pre_rep["stage_metrics"]
            assert all(math.isfinite(float(pre_rep[k])) for k in ("loss", "weighted_loss", "ppl", "bpb"))
            assert math.isfinite(float(pre_sm["fim_loss"])) and math.isfinite(float(pre_sm["fim_bpb"])) and int(pre_sm["fim_valid_tokens"]) > 0
            del loaded_m

            moe_cfg = get_smoke_preset("smoke-moe")
            sft_batches = build_eval_batches("sft", load_mix_config(fx["val_sft"]), tok, 512, 1)
            moe_f32 = FireLLM(moe_cfg, device=device)
            assert_sft_ok(evaluate_stage(moe_f32, moe_cfg, sft_batches, tok, "sft", act_dtype, device))
            moe_dir = tmp / "moe_ckpt"
            save_safetensors_model(moe_f32, moe_cfg, moe_dir, export_dtype="bf16")
            del moe_f32
            moe_cast, moe_cast_cfg, moe_tok, moe_dev, moe_dt = load_inference_bundle(moe_dir, tok_path, device=device)
            assert moe_dt == act_dtype and all(str(p.dtype) == act_dtype for p in moe_cast.parameters()) and str(moe_cast.layers[1].ffn.expert_bias.dtype) == "f32"
            sft_cast: Any = evaluate_stage(moe_cast, moe_cast_cfg, sft_batches, moe_tok, "sft", moe_dt, moe_dev)
            assert_sft_ok(sft_cast)
            del moe_cast

            fire.cuda.synchronize()
            exec_stats = fire.execution_stats()
            assert int(exec_stats["cpu_fallback_ops"]) == 0, f"Unexpected CPU fallback: {exec_stats}"
            assert int(exec_stats["cuda_ops"]) > 0, f"Expected CUDA ops > 0: {exec_stats}"
            assert "torch" not in sys.modules
            return {
                "status": "PASS", "device": device, "act_dtype": act_dtype,
                "pretrain_val_loss": float(pre_rep["loss"]), "pretrain_fim_loss": float(pre_sm["fim_loss"]),
                "sft_val_loss": float(sft_cast["loss"]), "sft_token_acc": float(sft_cast["stage_metrics"]["token_acc"]),
                "eval_runs": int(train_res["eval_runs"]),
                "cpu_fallback_ops": int(exec_stats["cpu_fallback_ops"]), "cuda_ops": int(exec_stats["cuda_ops"]),
            }
    finally:
        fire.cuda.empty_cache()

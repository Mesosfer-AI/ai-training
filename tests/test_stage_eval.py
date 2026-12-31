"""Verify byte table, stage eval metrics, training parity, anti-leakage, resume pruning, and CLI eval."""

from __future__ import annotations
import contextlib, dataclasses, io, json, math, tempfile
from pathlib import Path
from typing import Any, Callable
import fire, pyarrow as pa, pyarrow.parquet as pq
from ai_training.cli.cli_main import cli_main
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.configs.load_mix_config import load_mix_config
from ai_training.eval.build_eval_batches import build_eval_batches
from ai_training.eval.build_token_byte_table import build_token_byte_table
from ai_training.eval.evaluate_stage import evaluate_stage
from ai_training.model.llm_model import FireLLM
from ai_training.tokenizer.encode_plain_text import encode_plain_text
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer
from ai_training.trainer.run_training_stage import run_training_stage
from ai_training.types.train_config import TrainConfig


def test_stage_eval() -> None:
    def expect_val_err(fn: Callable[[], object]) -> None:
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Expected ValueError")
    def write_json(path: Path, payload: dict[str, object]) -> Path:
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path
    def read_jsonl(path: Path) -> list[dict[str, Any]]:
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    def check_finite(rep: dict[str, Any], sources: set[str]) -> None:
        assert set(rep["by_source"]) == sources and int(rep["valid_tokens"]) > 0 and int(rep["target_bytes"]) > 0
        assert all(math.isfinite(float(rep[k])) for k in ("loss", "weighted_loss", "ppl", "bpb"))
    def build_fixtures(tmp: Path) -> dict[str, Any]:
        corpus = tmp / "corpus.txt"
        corpus.write_text("You are a helpful assistant computing results with calculator and code.\ndef add(a, b):\n    return a + b\ndef mul(x, y):\n    return x * y\nThe quick brown fox jumps over the lazy dog across documents.\nUse calculator tool for expr 6*7 and return result 42.\n", encoding="utf-8")
        tok_path = tmp / "tok.json"
        tok = train_bpe_tokenizer([str(corpus)], str(tok_path), vocab_size=512)
        tr_p, tr_c, va_p, va_c, va_s = tmp / "tr_p.parquet", tmp / "tr_c.parquet", tmp / "va_p.parquet", tmp / "va_c.parquet", tmp / "va_s.parquet"
        pq.write_table(pa.Table.from_pylist([{"text": f"Training prose document {i}. " * 14} for i in range(6)]), tr_p)
        pq.write_table(pa.Table.from_pylist([{"text": f"def add_{i}(a, b):\n    return a + b + {i}\n" * 6} for i in range(6)]), tr_c)
        pq.write_table(pa.Table.from_pylist([{"text": f"Validation prose story {i} with tokens. " * 14} for i in range(6)]), va_p)
        pq.write_table(pa.Table.from_pylist([{"text": f"def mul_{i}(x, y):\n    return x * y + {i}\n" * 6} for i in range(6)]), va_c)
        tools = [{"name": "calculator", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}]
        sft_rows = [{"mode": "think", "system": "Sys.", "tools": tools, "turns": [{"user": f"6*{i + 6}", "tool_exchanges": [{"think": "Use calculator.", "tool_calls": [{"id": "c1", "name": "calculator", "arguments": {"expr": f"6*{i + 6}"}}], "outputs": [{"id": "c1", "name": "calculator", "result": 6 * (i + 6)}]}], "final_think": "Done.", "reply": f"Result {6 * (i + 6)}."}]} for i in range(2)]
        pq.write_table(pa.Table.from_pylist(sft_rows), va_s)
        return {
            "tok": tok, "tok_path": tok_path,
            "tr_pre": write_json(tmp / "tr_pre.json", {"stage": "pretrain", "name": "tr", "seed": 11, "sources": [{"source_id": "prose", "path": str(tr_p), "weight": 0.6, "is_code": False}, {"source_id": "code", "path": str(tr_c), "weight": 0.4, "is_code": True}]}),
            "val_pre": write_json(tmp / "val_pre.json", {"stage": "pretrain", "name": "vp", "seed": 11, "sources": [{"source_id": "prose", "path": str(va_p), "weight": 0.6, "is_code": False}, {"source_id": "code", "path": str(va_c), "weight": 0.4, "is_code": True}]}),
            "val_mid": write_json(tmp / "val_mid.json", {"stage": "midtrain", "name": "vm", "seed": 11, "sources": [{"source_id": "prose", "path": str(va_p), "weight": 1.0, "is_code": False}]}),
            "val_sft": write_json(tmp / "val_sft.json", {"stage": "sft", "name": "vs", "seed": 11, "sources": [{"source_id": "sft", "path": str(va_s), "weight": 1.0, "max_think_tokens": 128}]}),
            "overlap": write_json(tmp / "overlap.json", {"stage": "pretrain", "name": "ov", "seed": 11, "sources": [{"source_id": "leak", "path": str(tr_p), "weight": 1.0, "is_code": False}]}),
        }

    def check_eval_metrics(fx: dict[str, Any]) -> None:
        tok, btable = fx["tok"], build_token_byte_table(fx["tok"], 512)
        sample = "caf\u00e9 \U0001f525 def add(a, b):\n    return a + b\n"
        assert len(btable) == 512 and all(btable[i] == 0 for i in range(64)) and sum(btable[tid] for tid in encode_plain_text(tok, sample)) == len(sample.encode("utf-8"))
        cfg_d, cfg_m = get_smoke_preset("smoke-dense"), get_smoke_preset("smoke-moe")
        fire.manual_seed(7)
        m_dense, pre_mix = FireLLM(cfg_d, device="cpu"), load_mix_config(fx["val_pre"])
        b_p1, b_p2 = build_eval_batches("pretrain", pre_mix, tok, 64, 2), build_eval_batches("pretrain", pre_mix, tok, 64, 2)
        assert b_p1["fim_batches"] == b_p2["fim_batches"] and len(b_p1["fim_batches"]) == 2
        r_p1: Any = evaluate_stage(m_dense, cfg_d, b_p1, tok, "pretrain", "f32", "cpu")
        r_p2: Any = evaluate_stage(m_dense, cfg_d, b_p2, tok, "pretrain", "f32", "cpu")
        check_finite(r_p1, {"prose", "code"})
        sm_p = r_p1["stage_metrics"]
        assert all(math.isfinite(float(sm_p[k])) for k in ("early_loss", "late_loss", "long_context_gain", "fim_loss", "fim_bpb"))
        assert abs(float(sm_p["long_context_gain"]) - (float(sm_p["early_loss"]) - float(sm_p["late_loss"]))) < 1e-9
        assert int(sm_p["fim_valid_tokens"]) > 0 and sm_p["fim_loss"] == r_p2["stage_metrics"]["fim_loss"]
        r_mid: Any = evaluate_stage(m_dense, cfg_d, build_eval_batches("midtrain", load_mix_config(fx["val_mid"]), tok, 64, 2), tok, "midtrain", "f32", "cpu")
        check_finite(r_mid, {"prose"})
        sm_m = r_mid["stage_metrics"]
        assert all(math.isfinite(float(sm_m[k])) for k in ("early_loss", "late_loss", "long_context_gain"))
        assert sm_m["fim_loss"] is None and sm_m["fim_bpb"] is None and int(sm_m["fim_valid_tokens"]) == 0
        fire.manual_seed(7)
        r_sft: Any = evaluate_stage(FireLLM(cfg_m, device="cpu"), cfg_m, build_eval_batches("sft", load_mix_config(fx["val_sft"]), tok, 512, 2), tok, "sft", "f32", "cpu")
        check_finite(r_sft, {"sft"})
        sm_s, spans = r_sft["stage_metrics"], ("think", "tool_call", "reply", "boundary")
        assert all(math.isfinite(float(sm_s[k])) for k in ("token_acc", "think_loss", "tool_call_loss", "reply_loss", "boundary_loss"))
        assert 0.0 <= float(sm_s["token_acc"]) <= 1.0 and all(int(sm_s[f"{k}_valid_tokens"]) > 0 for k in spans)
        assert sum(int(sm_s[f"{k}_valid_tokens"]) for k in spans) == int(r_sft["valid_tokens"])

    def check_train_resume_cli(tmp: Path, fx: dict[str, Any]) -> None:
        cfg_d, out_a, out_b, out_c = get_smoke_preset("smoke-dense"), tmp / "out_a", tmp / "out_b", tmp / "out_c"
        base = TrainConfig("pretrain", "tiny", str(fx["tr_pre"]), str(fx["tok_path"]), str(out_a), 64, 64, max_steps=2, export_dtype="f32", seed=7)
        vcfg = dataclasses.replace(base, output_dir=str(out_b), val_mix_config_path=str(fx["val_pre"]), eval_every_steps=1, eval_batches=1)
        res_a, res_b = run_training_stage(base, cfg_d, device="cpu"), run_training_stage(vcfg, cfg_d, device="cpu")
        hpath = out_b / "eval_history.jsonl"
        assert [int(r["step"]) for r in read_jsonl(hpath)] == [1, 2] and int(res_b["eval_runs"]) == 2 and res_a["last_loss"] == res_b["last_loss"]
        assert (out_a / "dataloader_cursor_step_000002.json").read_text(encoding="utf-8") == (out_b / "dataloader_cursor_step_000002.json").read_text(encoding="utf-8")
        wa, wb = fire.safetensors.load_file(out_a / "model.safetensors"), fire.safetensors.load_file(out_b / "model.safetensors")
        assert set(wa) == set(wb) and max(float((wa[k].to(dtype="f32") - wb[k].to(dtype="f32")).abs().reshape(-1).max().item()) for k in wa) == 0.0
        expect_val_err(lambda: run_training_stage(dataclasses.replace(base, output_dir=str(tmp / "bad1"), eval_every_steps=1), cfg_d, device="cpu"))
        expect_val_err(lambda: run_training_stage(dataclasses.replace(vcfg, output_dir=str(tmp / "bad2"), val_mix_config_path=str(fx["overlap"])), cfg_d, device="cpu"))
        hpath.write_text(hpath.read_text(encoding="utf-8") + json.dumps({"step": 99, "tokens_seen": 9999, "loss": 1.0}) + "\n", encoding="utf-8")
        res_c = run_training_stage(dataclasses.replace(vcfg, resume=str(out_b), output_dir=str(out_c)), cfg_d, device="cpu")
        assert int(res_c["eval_runs"]) == 0 and [int(r["step"]) for r in read_jsonl(out_c / "eval_history.jsonl")] == [1, 2]
        res_s = run_training_stage(dataclasses.replace(vcfg, resume=str(out_b), output_dir=str(out_b)), cfg_d, device="cpu")
        assert int(res_s["eval_runs"]) == 0 and [int(r["step"]) for r in read_jsonl(hpath)] == [1, 2]
        cjson, buf = tmp / "cli_eval.json", io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["eval", "--stage", "pretrain", "--checkpoint", str(out_b), "--mix-config", str(fx["val_pre"]), "--tokenizer", str(fx["tok_path"]), "--seq-len", "64", "--eval-batches", "1", "--output-json", str(cjson)])
        parsed = json.loads(cjson.read_text(encoding="utf-8"))
        assert rc == 0 and parsed == json.loads(buf.getvalue()) and parsed["stage"] == "pretrain" and int(parsed["stage_metrics"]["fim_valid_tokens"]) > 0
        check_finite(parsed, {"prose", "code"})

    with tempfile.TemporaryDirectory(prefix="fire_stage_eval_", ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        fx = build_fixtures(tmp)
        check_eval_metrics(fx)
        check_train_resume_cli(tmp, fx)
    print("STAGE_EVAL_OK")
if __name__ == "__main__":
    test_stage_eval()

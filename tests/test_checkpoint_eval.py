"""Verify checkpoint-aligned eval, telemetry formatting, CLI streams, durability, and edge-case guards."""

from __future__ import annotations
import contextlib, dataclasses, io, json, math, tempfile
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch
import fire, pyarrow as pa, pyarrow.parquet as pq
from ai_training.checkpoint.save_train_checkpoint import save_train_checkpoint
from ai_training.cli.cli_main import cli_main
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.eval.maybe_run_step_eval import maybe_run_step_eval
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer
from ai_training.trainer.emit_progress_log import emit_progress_log
from ai_training.trainer.run_training_stage import run_training_stage
from ai_training.types.train_config import TrainConfig


def test_checkpoint_eval() -> None:
    def expect_err(exc_cls: type[Exception], fn: Callable[[], object], match: str | None = None) -> None:
        try:
            fn()
        except exc_cls as exc:
            if match is not None and match not in str(exc):
                raise AssertionError(f"Expected {match!r} in {exc!r}") from exc
            return
        raise AssertionError(f"Expected {exc_cls.__name__}")
    def write_json(path: Path, payload: dict[str, object]) -> Path:
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path
    def read_steps(path: Path) -> list[int]:
        return [int(json.loads(ln)["step"]) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    def has_finite_bpb(line: str) -> bool:
        vals = [p.split("=", 1)[1] for p in line.split(" | ") if p.startswith("val_bpb=")]
        return len(vals) == 1 and math.isfinite(float(vals[0]))
    def build_fixtures(tmp: Path) -> dict[str, Any]:
        corpus, tok_path = tmp / "corpus.txt", tmp / "tok.json"
        corpus.write_text("You are a helpful assistant computing results with calculator and code.\ndef add(a, b):\n    return a + b\ndef mul(x, y):\n    return x * y\nThe quick brown fox jumps over the lazy dog across documents.\n", encoding="utf-8")
        tok = train_bpe_tokenizer([str(corpus)], str(tok_path), vocab_size=512)
        tr_p, tr_c, va_p, va_c = tmp / "tr_p.parquet", tmp / "tr_c.parquet", tmp / "va_p.parquet", tmp / "va_c.parquet"
        pq.write_table(pa.Table.from_pylist([{"text": f"Training prose document {i}. " * 14} for i in range(6)]), tr_p)
        pq.write_table(pa.Table.from_pylist([{"text": f"def add_{i}(a, b):\n    return a + b + {i}\n" * 6} for i in range(6)]), tr_c)
        pq.write_table(pa.Table.from_pylist([{"text": f"Validation prose story {i} with tokens. " * 14} for i in range(6)]), va_p)
        pq.write_table(pa.Table.from_pylist([{"text": f"def mul_{i}(x, y):\n    return x * y + {i}\n" * 6} for i in range(6)]), va_c)
        return {
            "tok": tok, "tok_path": tok_path, "cfg": get_smoke_preset("smoke-dense"),
            "tr_pre": write_json(tmp / "tr_pre.json", {"stage": "pretrain", "name": "tr", "seed": 11, "sources": [{"source_id": "prose", "path": str(tr_p), "weight": 0.6, "is_code": False}, {"source_id": "code", "path": str(tr_c), "weight": 0.4, "is_code": True}]}),
            "val_pre": write_json(tmp / "val_pre.json", {"stage": "pretrain", "name": "vp", "seed": 11, "sources": [{"source_id": "prose", "path": str(va_p), "weight": 0.6, "is_code": False}, {"source_id": "code", "path": str(va_c), "weight": 0.4, "is_code": True}]}),
        }
    def check_parity(tmp: Path, fx: dict[str, Any]) -> tuple[Path, TrainConfig, dict[str, Any]]:
        out_a, out_b, err_buf = tmp / "out_a", tmp / "out_b", io.StringIO()
        base = TrainConfig("pretrain", "tiny", str(fx["tr_pre"]), str(fx["tok_path"]), str(out_a), 64, 64, max_steps=2, export_dtype="f32", save_every_steps=100, eval_every_steps=0, eval_batches=1, seed=7)
        res_a = run_training_stage(base, fx["cfg"], device="cpu", log_stream=None)
        vcfg_b = dataclasses.replace(base, output_dir=str(out_b), val_mix_config_path=str(fx["val_pre"]), save_every_steps=1, eval_every_steps=0)
        with patch("ai_training.trainer.run_training_stage.save_train_checkpoint", wraps=save_train_checkpoint) as spy_save:
            res_b = run_training_stage(vcfg_b, fx["cfg"], device="cpu", log_stream=err_buf)
        assert spy_save.call_count == 2 and res_a["last_loss"] == res_b["last_loss"]
        assert (out_a / "dataloader_cursor_step_000002.json").read_bytes() == (out_b / "dataloader_cursor_step_000002.json").read_bytes()
        wa, wb = fire.safetensors.load_file(out_a / "model.safetensors"), fire.safetensors.load_file(out_b / "model.safetensors")
        assert set(wa) == set(wb) and max(float((wa[k].to(dtype="f32") - wb[k].to(dtype="f32")).abs().reshape(-1).max().item()) for k in wa) == 0.0
        lines = err_buf.getvalue().splitlines()
        assert int(res_b["eval_runs"]) == 2 and read_steps(out_b / "eval_history.jsonl") == [1, 2]
        assert len(lines) == 2 and lines[0].startswith("[pretrain] saved checkpoint_step_000001") and lines[1].startswith("[pretrain] saved checkpoint_step_000002") and all(has_finite_bpb(ln) for ln in lines)
        return out_b, vcfg_b, res_b
    def check_coincidence(tmp: Path, fx: dict[str, Any], vcfg_b: TrainConfig) -> None:
        out_coinc, err_buf, eval_out = tmp / "out_coinc", io.StringIO(), io.StringIO()
        with patch("ai_training.trainer.run_training_stage.save_train_checkpoint", wraps=save_train_checkpoint) as spy_save:
            res = run_training_stage(dataclasses.replace(vcfg_b, output_dir=str(out_coinc), max_steps=3, save_every_steps=2, eval_every_steps=1, export_dtype="f32"), fx["cfg"], device="cpu", log_stream=err_buf)
        lines = err_buf.getvalue().splitlines()
        assert int(res["eval_runs"]) == 3 and read_steps(out_coinc / "eval_history.jsonl") == [1, 2, 3] and spy_save.call_count == 2
        assert len(lines) == 3 and lines[0].startswith("[pretrain] eval step_000001") and lines[1].startswith("[pretrain] saved checkpoint_step_000002") and lines[2].startswith("[pretrain] saved checkpoint_step_000003")
        with patch("fire.cuda.is_available", return_value=False), contextlib.redirect_stdout(eval_out):
            rc = cli_main(["eval", "--stage", "pretrain", "--checkpoint", str(out_coinc), "--mix-config", str(fx["val_pre"]), "--tokenizer", str(fx["tok_path"]), "--seq-len", "64", "--eval-batches", "1"])
        rep, last_eval = json.loads(eval_out.getvalue()), res["last_eval"]
        assert rc == 0 and isinstance(last_eval, dict) and rep["bpb"] == last_eval["bpb"] and rep["loss"] == last_eval["loss"] and f"val_bpb={float(last_eval['bpb']):.4f}" in lines[2]
    def check_cli_streams(tmp: Path, fx: dict[str, Any]) -> None:
        def train_argv(out_dir: Path, save_every: str) -> list[str]:
            return ["train", "--stage", "pretrain", "--scale", "tiny", "--mix-config", str(fx["tr_pre"]), "--tokenizer", str(fx["tok_path"]), "--output-dir", str(out_dir), "--max-steps", "2", "--max-tokens", "128", "--seq-len", "64", "--export-dtype", "f32", "--save-every-steps", save_every, "--val-mix-config", str(fx["val_pre"]), "--eval-batches", "1"]
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with patch("fire.cuda.is_available", return_value=False), patch("ai_training.cli.cmd_train.get_scale_preset", return_value=fx["cfg"]), contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = cli_main(train_argv(tmp / "out_cli", "1"))
        out_lines, err_lines = out_buf.getvalue().splitlines(), err_buf.getvalue().splitlines()
        assert rc == 0 and len(out_lines) == 1 and int(json.loads(out_lines[0])["eval_runs"]) == 2 and len(err_lines) == 2 and all(has_finite_bpb(ln) for ln in err_lines)
        with patch("fire.cuda.is_available", return_value=False), patch("ai_training.cli.cmd_train.get_scale_preset", return_value=fx["cfg"]):
            expect_err(ValueError, lambda: cli_main(train_argv(tmp / "out_neg", "-1")))
    def check_durability_and_guards(tmp: Path, fx: dict[str, Any], out_b: Path, vcfg_b: TrainConfig, res_b: dict[str, Any]) -> None:
        out_crash, crash_buf, out_empty, empty_buf = tmp / "out_crash", io.StringIO(), tmp / "out_empty", io.StringIO()
        with patch("ai_training.eval.maybe_run_step_eval.evaluate_stage", side_effect=RuntimeError("boom")):
            expect_err(RuntimeError, lambda: run_training_stage(dataclasses.replace(vcfg_b, output_dir=str(out_crash), max_steps=1, save_every_steps=1), fx["cfg"], device="cpu", log_stream=crash_buf), "boom")
        assert (out_crash / "checkpoint_step_000001.safetensors").is_file() and (out_crash / "dataloader_cursor_step_000001.json").is_file() and not (out_crash / "eval_history.jsonl").exists() and crash_buf.getvalue() == ""
        with patch("ai_training.trainer.run_training_stage.build_stage_batches", return_value=iter(())):
            res_empty = run_training_stage(dataclasses.replace(vcfg_b, output_dir=str(out_empty), max_steps=1), fx["cfg"], device="cpu", log_stream=empty_buf)
        empty_lines = empty_buf.getvalue().splitlines()
        assert int(res_empty["step"]) == 0 and (out_empty / "checkpoint_step_000000.safetensors").is_file() and len(empty_lines) == 1
        assert empty_lines[0].startswith("[pretrain] saved checkpoint_step_000000 | tokens=0 | val_loss=") and "train_loss=" not in empty_lines[0] and has_finite_bpb(empty_lines[0])
        new_buf, same_buf, last_b, inf_buf = io.StringIO(), io.StringIO(), res_b["last_eval"], io.StringIO()
        res_new = run_training_stage(dataclasses.replace(vcfg_b, resume=str(out_b), output_dir=str(tmp / "out_res_new")), fx["cfg"], device="cpu", log_stream=new_buf)
        new_lines = new_buf.getvalue().splitlines()
        assert isinstance(last_b, dict) and int(res_new["eval_runs"]) == 0 and len(new_lines) == 1 and new_lines[0].startswith("[pretrain] saved checkpoint_step_000002") and "train_loss=" not in new_lines[0] and f"val_bpb={float(last_b['bpb']):.4f}" in new_lines[0]
        res_same = run_training_stage(dataclasses.replace(vcfg_b, resume=str(out_b), output_dir=str(out_b)), fx["cfg"], device="cpu", log_stream=same_buf)
        assert int(res_same["eval_runs"]) == 0 and same_buf.getvalue() == ""
        emit_progress_log(inf_buf, "pretrain", True, 1, 64, float("inf"), {})
        assert "train_loss=n/a | val_loss=n/a | val_bpb=n/a | val_ppl=n/a" in inf_buf.getvalue()
        expect_err(ValueError, lambda: maybe_run_step_eval(None, {}, fx["tok"], -1, 0))
        for bad_rows, tag in (([{"step": 2, "loss": 1.0}, {"step": 2, "loss": 1.0}], "bad_dup"), ([{"step": -1, "loss": 1.0}], "bad_neg")):
            (out_b / "eval_history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad_rows), encoding="utf-8")
            expect_err(ValueError, lambda: run_training_stage(dataclasses.replace(vcfg_b, resume=str(out_b), output_dir=str(tmp / tag)), fx["cfg"], device="cpu"))
    with tempfile.TemporaryDirectory(prefix="fire_ckpt_eval_", ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        fx = build_fixtures(tmp)
        out_b, vcfg_b, res_b = check_parity(tmp, fx)
        check_coincidence(tmp, fx, vcfg_b)
        check_cli_streams(tmp, fx)
        check_durability_and_guards(tmp, fx, out_b, vcfg_b, res_b)
    print("CHECKPOINT_EVAL_OK")
if __name__ == "__main__":
    test_checkpoint_eval()

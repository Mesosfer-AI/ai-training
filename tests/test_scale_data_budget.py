"""Verify scale data budgets, DEFAULT_TOOLS parity, non-pad token pulling, CLI defaults, and mix configs."""

from __future__ import annotations
import contextlib, dataclasses, io, json, math, tempfile
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch
from ai_training.checkpoint.save_train_checkpoint import save_train_checkpoint
from ai_training.cli.cli_main import cli_main
from ai_training.configs.get_scale_data_budget import SCALE_VAL_BUDGETS, get_scale_data_budget
from ai_training.configs.get_scale_preset import SCALE_PRESETS
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.configs.load_mix_config import load_mix_config
from ai_training.inference.run_tool_loop import DEFAULT_TOOLS as LOOP_DEFAULT_TOOLS
from ai_training.model.compute_param_counts import compute_param_counts
from ai_training.sandbox.dispatch_tool_call import DEFAULT_TOOLS as SANDBOX_DEFAULT_TOOLS
from ai_training.trainer.pull_token_batches import pull_token_batches
from ai_training.trainer.setup_train_runtime import setup_train_runtime
from ai_training.types.train_config import TrainConfig


def test_scale_data_budget() -> None:
    def expect_err(exc_cls: type[Exception], fn: Callable[[], object]) -> None:
        try:
            fn()
        except exc_cls:
            return
        raise AssertionError(f"Expected {exc_cls.__name__}")
    def check_budgets_and_tools() -> None:
        exp_sft_gbs = {"tiny": 16384, "1b": 32768, "1b-moe": 32768, "3b": 65536, "3b-moe": 65536, "7b": 131072, "8b-moe": 131072, "14b": 196608}
        assert len(SCALE_PRESETS) == 8 and set(SCALE_VAL_BUDGETS) == set(SCALE_PRESETS) == set(exp_sft_gbs)
        for scale, model_cfg in SCALE_PRESETS.items():
            b1 = get_scale_data_budget(scale)
            total_params, _ = compute_param_counts(model_cfg)
            assert b1["global_batch_tokens"] > 0 and b1["sft_global_batch_tokens"] == exp_sft_gbs[scale] and b1["pretrain_val_tokens"] > 0
            assert b1["pretrain_tokens"] == 19 * b1["pretrain_val_tokens"]
            assert b1["midtrain_tokens"] == 19 * b1["midtrain_val_tokens"]
            assert b1["sft_tokens"] == 19 * b1["sft_val_tokens"]
            assert b1["pretrain_tokens"] >= 20 * total_params
            b1["pretrain_tokens"] = -1
            assert get_scale_data_budget(scale)["pretrain_tokens"] == 19 * b1["pretrain_val_tokens"]
        for bad in ("unknown", "", 123, None):
            expect_err(ValueError, lambda s=bad: get_scale_data_budget(s))
        assert SANDBOX_DEFAULT_TOOLS == LOOP_DEFAULT_TOOLS
        assert {t["name"] for t in SANDBOX_DEFAULT_TOOLS} == {"calculator", "lookup_fixture"}
    def check_pull_token_batches() -> None:
        b1 = ([[1, 2, 3, 0, 0]], [[2, 3, -100, -100, -100]])
        b2 = ([[4, 5, 0, 0, 0]], [[5, -100, -100, -100, -100]])
        b3 = ([[6, 7, 8, 9, 0]], [[7, 8, 9, -100, -100]])
        pulled, acc = pull_token_batches(iter([b1, b2, b3]), 0, 0, 5, None, None)
        assert len(pulled) == 2 and acc == 5
        expect_err(ValueError, lambda: pull_token_batches(iter([([[0, 0, 0, 0]], [[-100] * 4])]), 0, 0, 4, None, None))
        mb2 = [([[10, 11, 0, 0]], [[11, -100, -100, -100]]) for _ in range(10)]
        p_co, a_co = pull_token_batches(iter(mb2), 0, 0, 100, max_steps=4, max_tokens=12)
        p_end, a_end = pull_token_batches(iter(mb2), 3, 10, 100, max_steps=4, max_tokens=12)
        p_tok, a_tok = pull_token_batches(iter(mb2), 0, 10, 100, max_steps=None, max_tokens=12)
        assert (len(p_co), a_co) == (2, 4) and (len(p_end), a_end) == (1, 2) and (len(p_tok), a_tok) == (1, 2)
    def check_cli_and_resume_schedule() -> None:
        captured: list[TrainConfig] = []
        def fake_run(tcfg: TrainConfig, _mcfg: Any, **_kw: Any) -> dict[str, object]:
            captured.append(tcfg)
            return {"step": 0, "tokens_seen": 0, "last_loss": 0.0, "output_dir": tcfg.output_dir}
        base, tiny_b = ["train", "--scale", "tiny", "--mix-config", "m.json", "--tokenizer", "t.json", "--output-dir", "out"], get_scale_data_budget("tiny")
        for stage in ("pretrain", "midtrain", "sft"):
            with patch("ai_training.cli.cmd_train.run_training_stage", side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()):
                rc = cli_main([*base, "--stage", stage, "--micro-batch-size", "2"])
            assert rc == 0 and captured[-1].max_steps is None and captured[-1].micro_batch_size == 2
            assert captured[-1].max_tokens == tiny_b[f"{stage}_tokens"]
            assert captured[-1].global_batch_tokens == tiny_b["sft_global_batch_tokens" if stage == "sft" else "global_batch_tokens"]
        assert math.isclose(captured[-1].muon_lr, 8e-5) and math.isclose(captured[-1].adamw_lr, 6e-5) and math.isclose(captured[-1].warmup_ratio, 0.05)
        err_buf = io.StringIO()
        with patch("ai_training.cli.cmd_train.run_training_stage", side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_buf):
            assert cli_main([*base, "--stage", "pretrain", "--max-steps", "5"]) == 0 and captured[-1].max_tokens is None
            assert cli_main([*base, "--stage", "pretrain", "--resume", "ckpt"]) == 0 and captured[-1].max_tokens == tiny_b["pretrain_tokens"]
        assert "Notice: --resume" in err_buf.getvalue()
        expect_err(ValueError, lambda: cli_main([*base, "--stage", "pretrain", "--micro-batch-size", "0"]))
        expect_err(ValueError, lambda: cli_main([*base, "--stage", "pretrain", "--seq-len", "4096", "--micro-batch-size", "17"]))
        expect_err(ValueError, lambda: cli_main([*base, "--stage", "sft", "--micro-batch-size", "3"]))
        with tempfile.TemporaryDirectory(prefix="fire_budget_", ignore_cleanup_errors=True) as td:
            ckpt, smoke = Path(td) / "ckpt", get_smoke_preset("smoke-dense")
            tcfg = TrainConfig("pretrain", "tiny", "m.json", "t.json", str(ckpt), 64, 128, max_tokens=1280, warmup_ratio=0.1, save_every_steps=1)
            rt0 = setup_train_runtime(tcfg, smoke, device="cpu")
            save_train_checkpoint(ckpt, 3, rt0["model"], rt0["adamw_opt"], rt0["muon_state"], rt0["scaler"], tcfg, 7, 99, 384, {})
            rt_same = setup_train_runtime(dataclasses.replace(tcfg, resume=str(ckpt)), smoke, device="cpu")
            rt_chg = setup_train_runtime(dataclasses.replace(tcfg, resume=str(ckpt), max_tokens=2560), smoke, device="cpu")
            rt_flr = setup_train_runtime(dataclasses.replace(tcfg, resume=str(ckpt), max_steps=2, max_tokens=None), smoke, device="cpu")
            assert (rt_same["step"], rt_same["total_steps"], rt_same["warmup_steps"]) == (3, 99, 7)
            assert (rt_chg["step"], rt_chg["total_steps"], rt_chg["warmup_steps"]) == (3, 20, 2)
            assert (rt_flr["total_steps"], rt_flr["warmup_steps"]) == (4, 0)
    def check_mix_configs() -> None:
        mix_dir = Path(__file__).resolve().parents[1] / "configs" / "mixes"
        files = sorted(mix_dir.glob("*.json"))
        assert len(files) == 10
        loaded = {}
        for path in files:
            raw = json.loads(path.read_text(encoding="utf-8"))
            assert "columns" not in raw and all("columns" not in s for s in raw["sources"])
            assert math.isclose(sum(float(s["weight"]) for s in raw["sources"]), 1.0, abs_tol=1e-9)
            mc = load_mix_config(path)
            assert math.isclose(sum(mc.weights), 1.0, abs_tol=1e-9)
            loaded[path.stem] = mc
        pre_id = {s["source_id"]: float(s["weight"]) for s in loaded["pretrain_en_id"].sources}
        mid_id = {s["source_id"]: float(s["weight"]) for s in loaded["midtrain_en_id"].sources}
        assert math.isclose(pre_id["pretrain_id_prose"], 0.20, abs_tol=1e-9) and math.isclose(mid_id["midtrain_id_prose"], 0.18, abs_tol=1e-9)
        for name in ("pretrain_en_id", "pretrain_en_code", "midtrain_en_id", "midtrain_en_code", "sft_default"):
            tr, va = loaded[name], loaded[f"val_{name}"]
            tr_paths, va_paths = [str(s["path"]) for s in tr.sources], [str(s["path"]) for s in va.sources]
            assert tr.stage == va.stage and [s["source_id"] for s in tr.sources] == [s["source_id"] for s in va.sources]
            assert all(p.startswith("data/") and not p.startswith("data/val/") for p in tr_paths)
            assert all(p.startswith("data/val/") for p in va_paths) and set(tr_paths).isdisjoint(va_paths)
    check_budgets_and_tools()
    check_pull_token_batches()
    check_cli_and_resume_schedule()
    check_mix_configs()
    print("SCALE_DATA_BUDGET_OK")
if __name__ == "__main__":
    test_scale_data_budget()

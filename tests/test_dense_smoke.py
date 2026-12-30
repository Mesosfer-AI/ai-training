"""CPU micro-smoke tests for Dense FireLLM training, SFT masking, overflow skip, and checkpointing."""

from __future__ import annotations

import dataclasses, json, math, tempfile
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import fire, pyarrow as pa, pyarrow.parquet as pq

from ai_training.checkpoint.save_train_checkpoint import save_train_checkpoint
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.configs.load_mix_config import load_mix_config
from ai_training.model.compute_token_loss import compute_token_loss
from ai_training.model.llm_model import FireLLM
from ai_training.optim.step_muon_group import step_muon_group
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer
from ai_training.trainer.build_stage_batches import build_stage_batches
from ai_training.trainer.run_train_step import run_train_step
from ai_training.trainer.run_training_stage import run_training_stage
from ai_training.trainer.setup_train_runtime import setup_train_runtime
from ai_training.types.train_config import TrainConfig


def test_dense_smoke() -> None:
    def max_diff(a: fire.Tensor, b: fire.Tensor) -> float:
        return float((a.to(dtype="f32") - b.to(dtype="f32")).abs().reshape(-1).max().item())

    def expect_val_err(fn: Callable[[], object]) -> None:
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Expected ValueError")

    def collect_grads(model: FireLLM, x_rows: list[list[int]], t_rows: list[list[int]], ckpt: bool) -> dict[str, fire.Tensor]:
        for p in model.parameters():
            p.grad = None
        x_t, t_t = fire.tensor(x_rows, dtype="i32", device="cpu"), fire.tensor(t_rows, dtype="i32", device="cpu")
        h, _ = model(x_t, act_dtype="f32", nonpad_mask=(x_t != 0).to(dtype="f32"), grad_checkpointing=ckpt)
        valid = max(sum(1 for row in t_rows for tok in row if tok != -100), 1)
        (compute_token_loss(h, model.tok_emb.weight, t_t) / float(valid)).backward()
        out = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        for p in model.parameters():
            p.grad = None
        return out

    cfg = get_smoke_preset("smoke-dense")
    base_tcfg = TrainConfig("sft", "tiny", "m.json", "t.json", "out", 32, 32, max_steps=4, warmup_ratio=0.25)
    bad_cfgs = ({"seq_len": 30}, {"init_from": "a", "resume": "b"}, {"export_dtype": "f16"}, {"muon_lr": -1e-3}, {"muon_lr": float("nan")}, {"adamw_lr": -1e-4}, {"adamw_lr": float("inf")})
    for kw in bad_cfgs:
        expect_val_err(lambda kw=kw: setup_train_runtime(dataclasses.replace(base_tcfg, **kw), cfg, device="cpu"))
    rt = setup_train_runtime(base_tcfg, cfg, device="cpu")
    expected_keys = {"model", "model_cfg", "train_cfg", "device", "act_dtype", "muon_params", "muon_state", "adamw_opt", "scaler", "step", "warmup_steps", "total_steps", "tokens_seen", "cursor_state"}
    assert set(rt) == expected_keys and rt["device"] == "cpu" and rt["act_dtype"] == "f32"
    model: FireLLM = rt["model"]
    inp_a = [1, 8, 64, 65, 9, 10, 66, 67, 11, 12, 16, 68, 17, 69, 70, 13] + [0] * 16
    tgt_a = [-100] * 9 + [16, 68, 17, 69, 70, 13] + [-100] * 17
    h_fwd, loads_fwd = model(fire.tensor([inp_a, inp_a], dtype="i32"), act_dtype="f32")
    assert tuple(h_fwd.shape) == (2, 32, 64) and loads_fwd == {} and bool(h_fwd.isfinite().all().item())
    mean_loss = float(compute_token_loss(h_fwd, model.tok_emb.weight, fire.tensor([tgt_a, tgt_a], dtype="i32")).detach().item()) / 12.0
    assert math.isfinite(mean_loss) and 4.0 < mean_loss < 9.0
    g_base = collect_grads(model, [inp_a], [tgt_a], False)
    inp_m0, tgt_m1 = list(inp_a), list(tgt_a)
    inp_m0[20], tgt_m1[12] = 88, 75
    assert max(max_diff(g_base[k], collect_grads(model, [inp_m0], [tgt_a], False)[k]) for k in g_base) == 0.0
    assert max(max_diff(g_base[k], collect_grads(model, [inp_a], [tgt_m1], False)[k]) for k in g_base) > 1e-6
    assert max(max_diff(g_base[k], collect_grads(model, [inp_a], [tgt_a], True)[k]) for k in g_base) < 1e-6
    g_zero = collect_grads(model, [inp_a], [[-100] * 32], False)
    assert len(g_zero) == len(g_base) and all(bool(g.isfinite().all().item()) and float(g.abs().reshape(-1).max().item()) == 0.0 for g in g_zero.values())
    res_mask = run_train_step(rt, [([inp_a], [[-100] * 32])], step=0, total_steps=4, warmup_steps=1)
    assert res_mask["is_finite"] is True and res_mask["valid_tokens"] == 0.0 and res_mask["loss"] == 0.0
    assert all(p.grad is None and bool(p.isfinite().all().item()) for p in model.parameters())
    rt["scaler"] = fire.amp.DynamicScaler(model, init_scale=256.0, enabled=True)
    snap = {n: p.detach().clone() for n, p in model.named_parameters()}
    hook = model.layers[0].attn.w_q.register_hook(lambda g: fire.full(tuple(g.shape), float("inf"), dtype="f32"))
    res_skip = run_train_step(rt, [([inp_a], [tgt_a])], step=0, total_steps=4, warmup_steps=1)
    hook.remove()
    assert res_skip["is_finite"] is False and rt["scaler"].scale == 128.0
    assert all(p.grad is None for p in model.parameters()) and all(max_diff(snap[n], p) == 0.0 for n, p in model.named_parameters())
    res_rec = run_train_step(rt, [([inp_a], [tgt_a])], step=1, total_steps=4, warmup_steps=1)
    assert res_rec["is_finite"] is True and all(p.grad is None and bool(p.isfinite().all().item()) for p in model.parameters())
    muon_names = {n for n, _ in rt["muon_params"]}
    assert max(max_diff(snap[n], p) for n, p in model.named_parameters() if n in muon_names) > 0.0
    assert max(max_diff(snap[n], p) for n, p in model.named_parameters() if n not in muon_names) > 0.0
    rt["act_dtype"] = "f16"
    with patch("ai_training.trainer.run_train_step.step_muon_group", wraps=step_muon_group) as spy_muon:
        res_f16 = run_train_step(rt, [([inp_a], [tgt_a])], step=2, total_steps=4, warmup_steps=1)
    assert res_f16["is_finite"] is True and spy_muon.call_args.kwargs["compute_dtype"] == "f16"
    assert all(p.grad is None and bool(p.isfinite().all().item()) for p in model.parameters())
    rt_adamw = setup_train_runtime(dataclasses.replace(base_tcfg, optimizer="adamw"), cfg, device="cpu")
    res_aw = run_train_step(rt_adamw, [([inp_a], [tgt_a])], step=0, total_steps=4, warmup_steps=1)
    assert not rt_adamw["muon_params"] and res_aw["is_finite"] is True and all(bool(p.isfinite().all().item()) for p in rt_adamw["model"].parameters())
    with tempfile.TemporaryDirectory(prefix="fire_dense_sft_", ignore_cleanup_errors=True) as td:
        tmp, out_a, out_b = Path(td), Path(td) / "out_a", Path(td) / "out_b"
        (tmp / "c.txt").write_text("hello world answer short long text\n", encoding="utf-8")
        tok = train_bpe_tokenizer([str(tmp / "c.txt")], str(tmp / "tok.json"), vocab_size=512)
        rows = [{"mode": "no_think", "system": "s", "tools": [], "turns": [{"user": "hi", "reply": "ok"}]}, {"mode": "no_think", "system": "s", "tools": [], "turns": [{"user": "hello world " * 8, "reply": "answer text " * 6}]}]
        pq.write_table(pa.Table.from_pylist(rows), tmp / "sft.parquet")
        (tmp / "mix.json").write_text(json.dumps({"stage": "sft", "name": "s", "sources": [{"source_id": "s0", "path": str(tmp / "sft.parquet"), "weight": 1.0, "max_think_tokens": 64}]}), encoding="utf-8")
        bi, bt = next(build_stage_batches("sft", load_mix_config(tmp / "mix.json"), tok, 128, 2, 0.0, {}, seed=7))
        assert len(bi) == 2 and len(bi[0]) == len(bi[1]) and len(bi[0]) % 32 == 0 and all(t == -100 for i, t in zip(bi[0], bt[0]) if i == 0)
        sft_cfg = TrainConfig("sft", "tiny", str(tmp / "mix.json"), str(tmp / "tok.json"), str(out_a), 128, 128, max_steps=1, export_dtype="f32", seed=7)
        assert run_training_stage(sft_cfg, cfg, device="cpu")["step"] == 1
        expect_val_err(lambda: setup_train_runtime(dataclasses.replace(sft_cfg, stage="pretrain", resume=str(out_a)), cfg, device="cpu"))
        with patch("ai_training.trainer.run_training_stage.save_train_checkpoint", wraps=save_train_checkpoint) as spy_save:
            assert run_training_stage(dataclasses.replace(sft_cfg, resume=str(out_a)), cfg, device="cpu")["step"] == 1 and spy_save.call_count == 0
            assert run_training_stage(dataclasses.replace(sft_cfg, resume=str(out_a), output_dir=str(out_b)), cfg, device="cpu")["step"] == 1 and spy_save.call_count == 1
    print("DENSE_SMOKE_OK")


if __name__ == "__main__":
    test_dense_smoke()

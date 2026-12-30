"""CPU micro-smoke tests for MoE zero-token experts, checkpointing parity, overflow skip, and stage runner."""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
from pathlib import Path

import fire
import pyarrow as pa
import pyarrow.parquet as pq

from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.model.compute_token_loss import compute_token_loss
from ai_training.model.llm_model import FireLLM
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer
from ai_training.trainer.run_train_step import run_train_step
from ai_training.trainer.run_training_stage import run_training_stage
from ai_training.trainer.setup_train_runtime import setup_train_runtime
from ai_training.types.train_config import TrainConfig


def test_moe_smoke() -> None:
    def max_diff(a: fire.Tensor, b: fire.Tensor) -> float:
        return float((a.to(dtype="f32") - b.to(dtype="f32")).abs().reshape(-1).max().item())

    def run_bwd(model: FireLLM, x_t: fire.Tensor, t_t: fire.Tensor, ckpt: bool) -> tuple[dict[str, fire.Tensor], dict[int, fire.Tensor]]:
        for p in model.parameters():
            p.grad = None
        h, loads = model(x_t, act_dtype="f32", nonpad_mask=(x_t != 0).to(dtype="f32"), grad_checkpointing=ckpt)
        assert tuple(h.shape) == (1, 32, 64) and 1 in loads and 0 not in loads
        (compute_token_loss(h, model.tok_emb.weight, t_t) / 28.0).backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        for p in model.parameters():
            p.grad = None
        return grads, loads

    cfg = get_smoke_preset("smoke-moe")
    fire.manual_seed(42)
    m = FireLLM(cfg, device="cpu")
    inp = [1, 64, 65, 66, 67, 68, 69, 70] * 3 + [71, 72, 73, 74, 0, 0, 0, 0]
    tgt = [64, 65, 66, 67, 68, 69, 70, 71] * 3 + [72, 73, 74, 75, -100, -100, -100, -100]
    x_t = fire.tensor([inp], dtype="i32", device="cpu")
    t_t = fire.tensor([tgt], dtype="i32", device="cpu")

    with fire.no_grad():
        m.layers[1].ffn.expert_bias.copy_(fire.tensor([10.0, 10.0, 10.0, -100.0], dtype="f32"))

    g0, l0 = run_bwd(m, x_t, t_t, False)
    moe_keys = (
        "layers.1.ffn.w_gate_up", "layers.1.ffn.w_down",
        "layers.1.ffn.shared_w_gate_up", "layers.1.ffn.shared_w_down", "layers.1.ffn.w_router",
    )
    assert all(k in g0 for k in moe_keys) and all(bool(g.isfinite().all().item()) for g in g0.values())
    assert float(l0[1][3].item()) == 0.0 and float(l0[1].sum().item()) == 28.0 * float(cfg.top_k)
    assert float(g0["layers.1.ffn.w_gate_up"][3].abs().reshape(-1).max().item()) == 0.0
    assert float(g0["layers.1.ffn.w_down"][3].abs().reshape(-1).max().item()) == 0.0
    assert max(float(g0["layers.1.ffn.w_gate_up"][e].abs().reshape(-1).max().item()) for e in range(3)) > 0.0

    g1, l1 = run_bwd(m, x_t, t_t, True)
    assert max(max_diff(g0[k], g1[k]) for k in g0) < 1e-6 and max_diff(l0[1], l1[1]) == 0.0
    assert float(l1[1].sum().item()) == 28.0 * float(cfg.top_k)

    tcfg = TrainConfig("pretrain", "tiny", "m.json", "t.json", "out", 32, 32, max_steps=10, warmup_ratio=0.1)
    rt = setup_train_runtime(tcfg, cfg, device="cpu")
    m_rt: FireLLM = rt["model"]
    with fire.no_grad():
        m_rt.layers[1].ffn.expert_bias.copy_(fire.tensor([0.5, 0.5, 0.5, -1.5], dtype="f32"))
    rt["scaler"] = fire.amp.DynamicScaler(m_rt, init_scale=256.0, enabled=True)
    snap = {n: p.detach().clone() for n, p in m_rt.named_parameters()}
    bias_before = m_rt.layers[1].ffn.expert_bias.detach().clone()

    hook = m_rt.layers[1].ffn.w_router.register_hook(lambda g: fire.full(tuple(g.shape), float("inf"), dtype="f32"))
    res_skip = run_train_step(rt, [([inp], [tgt])], step=0, total_steps=10, warmup_steps=1)
    hook.remove()
    assert res_skip["is_finite"] is False and rt["scaler"].scale == 128.0
    assert max_diff(bias_before, m_rt.layers[1].ffn.expert_bias) == 0.0
    assert all(p.grad is None for p in m_rt.parameters()) and all(max_diff(snap[n], p) == 0.0 for n, p in m_rt.named_parameters())

    res_ok = run_train_step(rt, [([inp], [tgt])], step=1, total_steps=10, warmup_steps=1)
    bias_after = m_rt.layers[1].ffn.expert_bias
    assert res_ok["is_finite"] is True and max_diff(bias_before, bias_after) > 0.0
    assert abs(float(bias_after.mean().item())) < 1e-6
    assert all(p.grad is None and bool(p.isfinite().all().item()) for p in m_rt.parameters())

    with tempfile.TemporaryDirectory(prefix="fire_moe_stage_", ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        (tmp / "c.txt").write_text("def add(a, b): return a + b\nhello world smoke test\n", encoding="utf-8")
        tok_path = tmp / "tok.json"
        train_bpe_tokenizer([str(tmp / "c.txt")], str(tok_path), vocab_size=512)
        pq.write_table(pa.table({"text": [f"def f_{i}(x): return x + {i} " * 8 for i in range(16)]}), tmp / "d.parquet")
        mix_path = tmp / "mix.json"
        mix_path.write_text(json.dumps({"stage": "pretrain", "name": "p", "sources": [{"source_id": "s0", "path": str(tmp / "d.parquet"), "weight": 1.0, "is_code": True}]}), encoding="utf-8")
        out_dir = tmp / "out_stage"
        stage_cfg = TrainConfig(
            stage="pretrain", scale="tiny", mix_config_path=str(mix_path), tokenizer_path=str(tok_path),
            output_dir=str(out_dir), seq_len=64, global_batch_tokens=65536, micro_batch_size=1,
            max_tokens=128, max_steps=2, export_dtype="f32", save_every_steps=100, seed=7,
        )
        summary = run_training_stage(stage_cfg, cfg, device="cpu")
        assert summary["step"] == 2 and summary["tokens_seen"] == 128 and math.isfinite(float(summary["last_loss"]))
        assert (out_dir / "checkpoint_step_000002.safetensors").is_file()
        assert (out_dir / "dataloader_cursor_step_000002.json").is_file()
        assert json.loads((out_dir / "dataloader_cursor_step_000002.json").read_text(encoding="utf-8"))["step"] == 2
        assert (out_dir / "model.safetensors").is_file() and (out_dir / "config.json").is_file()
        assert (out_dir / "tokenizer.json").is_file()
        rt_init = setup_train_runtime(dataclasses.replace(stage_cfg, init_from=str(out_dir)), cfg, device="cpu")
        rt_res = setup_train_runtime(dataclasses.replace(stage_cfg, resume=str(out_dir)), cfg, device="cpu")
        assert rt_init["step"] == 0 and rt_init["tokens_seen"] == 0 and rt_res["step"] == 2 and rt_res["tokens_seen"] == 128
    print("MOE_SMOKE_OK")


if __name__ == "__main__":
    test_moe_smoke()

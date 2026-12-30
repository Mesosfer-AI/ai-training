"""Verify single-block 1b-moe CUDA routing, zero-token experts, SFT mask, overflow skip, and checkpointing."""

from __future__ import annotations

import dataclasses
import math

import fire

from ai_training.configs.get_scale_preset import get_scale_preset
from ai_training.model.compute_token_loss import compute_token_loss
from ai_training.model.llm_model import FireLLM
from ai_training.trainer.run_train_step import run_train_step
from ai_training.trainer.setup_train_runtime import setup_train_runtime
from ai_training.types.train_config import TrainConfig


def check_cuda_moe(device: str = "cuda:0") -> dict[str, object]:
    def max_diff(a: fire.Tensor, b: fire.Tensor) -> float:
        return float((a.to(dtype="f32") - b.to(dtype="f32")).abs().reshape(-1).max().item())

    def snap_cpu(model: FireLLM) -> dict[str, fire.Tensor]:
        return {n: p.detach().to(device="cpu", dtype="f32").clone() for n, p in model.named_parameters()}

    def run_bwd(
        model: FireLLM, x_rows: list[list[int]], t_rows: list[list[int]], ckpt: bool, act_dtype: str
    ) -> tuple[dict[str, fire.Tensor], fire.Tensor]:
        for param in model.parameters():
            param.grad = None
        x_t = fire.tensor(x_rows, dtype="i32", device=device)
        t_t = fire.tensor(t_rows, dtype="i32", device=device)
        h, loads = model(x_t, act_dtype=act_dtype, nonpad_mask=(x_t != 0).to(dtype="f32"), grad_checkpointing=ckpt)
        assert tuple(h.shape) == (len(x_rows), len(x_rows[0]), model.cfg.dim) and 0 in loads
        valid = max(sum(1 for row in t_rows for tok in row if tok != -100), 1)
        (compute_token_loss(h, model.tok_emb.weight, t_t) / float(valid)).backward()
        grads = {n: p.grad.detach().to(device="cpu", dtype="f32") for n, p in model.named_parameters() if p.grad is not None}
        load_cpu = loads[0].detach().to(device="cpu", dtype="f32")
        for param in model.parameters():
            param.grad = None
        return grads, load_cpu

    act_dtype = "bf16" if fire.cuda.is_bf16_supported() else "f16"
    moe_cfg = dataclasses.replace(get_scale_preset("1b-moe"), n_layers=1, first_k_dense_layers=0)
    inp = [1, 8, 64, 65, 9, 10, 66, 67, 11, 12, *(68 + (i % 64) for i in range(38))] + [0] * 16
    tgt = [-100] * 10 + [69 + (i % 64) for i in range(20)] + [-100] * 34
    inp_m0, tgt_m1 = list(inp), list(tgt)
    inp_m0[50], tgt_m1[15] = 88, 199

    inf_router = fire.full((moe_cfg.num_routed_experts, moe_cfg.dim), float("inf"), dtype="f32").to(device=device)
    zero_bias = fire.tensor([10.0] * 31 + [-100.0], dtype="f32", device=device)
    nonuniform_bias = fire.tensor([0.5] * 24 + [-1.5] * 8, dtype="f32", device=device)

    fire.reset_execution_stats()

    model = FireLLM(moe_cfg, device=device)
    assert model.layers[0].is_moe
    with fire.no_grad():
        model.layers[0].ffn.expert_bias.copy_(zero_bias)

    g0, l0 = run_bwd(model, [inp], [tgt], False, act_dtype)
    moe_keys = ("layers.0.ffn.w_gate_up", "layers.0.ffn.w_down", "layers.0.ffn.shared_w_gate_up", "layers.0.ffn.shared_w_down", "layers.0.ffn.w_router")
    assert all(k in g0 for k in moe_keys) and all(bool(g.isfinite().all().item()) for g in g0.values())
    assert float(l0[31].item()) == 0.0 and float(l0.sum().item()) == 48.0 * float(moe_cfg.top_k)
    assert float(g0["layers.0.ffn.w_gate_up"][31].abs().reshape(-1).max().item()) == 0.0
    assert float(g0["layers.0.ffn.w_down"][31].abs().reshape(-1).max().item()) == 0.0
    assert max(float(g0["layers.0.ffn.w_gate_up"][e].abs().reshape(-1).max().item()) for e in range(31)) > 0.0

    g1, l1 = run_bwd(model, [inp], [tgt], True, act_dtype)
    assert max_diff(l0, l1) == 0.0 and float(l1.sum().item()) == 48.0 * float(moe_cfg.top_k)
    assert all(fire.allclose(g0[k], g1[k], rtol=2e-2, atol=2e-2) for k in g0)

    g_zero, _ = run_bwd(model, [inp], [[-100] * 64], False, act_dtype)
    assert all(bool(g.isfinite().all().item()) and float(g.abs().reshape(-1).max().item()) == 0.0 for g in g_zero.values())
    g_m0, _ = run_bwd(model, [inp_m0], [tgt], False, act_dtype)
    assert all(fire.allclose(g0[k], g_m0[k], rtol=2e-2, atol=2e-2) for k in g0)
    g_m1, _ = run_bwd(model, [inp], [tgt_m1], False, act_dtype)
    assert max(max_diff(g0[k], g_m1[k]) for k in g0) > 1e-5
    del model

    tcfg = TrainConfig("sft", "1b-moe", "m.json", "t.json", "out", 64, 64, max_steps=10, warmup_ratio=0.1)
    rt = setup_train_runtime(tcfg, moe_cfg, device=device)
    m_rt: FireLLM = rt["model"]
    rt["scaler"] = fire.amp.DynamicScaler(m_rt, init_scale=256.0, enabled=True)
    with fire.no_grad():
        m_rt.layers[0].ffn.expert_bias.copy_(nonuniform_bias)

    snap_before = snap_cpu(m_rt)
    bias_before = m_rt.layers[0].ffn.expert_bias.detach().to(device="cpu", dtype="f32").clone()
    hook = m_rt.layers[0].ffn.w_router.register_hook(lambda _g: inf_router)
    res_skip = run_train_step(rt, [([inp], [tgt])], step=0, total_steps=10, warmup_steps=1)
    hook.remove()
    assert res_skip["is_finite"] is False and rt["scaler"].scale == 128.0
    assert all(p.grad is None for p in m_rt.parameters())
    assert max_diff(bias_before, m_rt.layers[0].ffn.expert_bias.detach().to(device="cpu", dtype="f32")) == 0.0
    assert all(max_diff(snap_before[n], p.detach().to(device="cpu", dtype="f32")) == 0.0 for n, p in m_rt.named_parameters())

    res_ok = run_train_step(rt, [([inp], [tgt])], step=1, total_steps=10, warmup_steps=1)
    bias_after = m_rt.layers[0].ffn.expert_bias.detach().to(device="cpu", dtype="f32").clone()
    assert res_ok["is_finite"] is True and math.isfinite(float(res_ok["loss"]))
    assert max_diff(bias_before, bias_after) > 0.0 and abs(float(bias_after.mean().item())) < 1e-5
    assert all(p.grad is None and bool(p.detach().to(device="cpu", dtype="f32").isfinite().all().item()) for p in m_rt.parameters())

    fire.cuda.synchronize()
    exec_stats = fire.execution_stats()
    assert int(exec_stats["cpu_fallback_ops"]) == 0, f"Unexpected CPU fallback: {exec_stats}"
    assert int(exec_stats["cuda_ops"]) > 0, f"Expected CUDA ops > 0: {exec_stats}"

    del rt, m_rt
    fire.cuda.empty_cache()
    return {
        "status": "PASS", "device": device, "act_dtype": act_dtype,
        "recovery_loss": float(res_ok["loss"]), "zero_token_expert_load": float(l0[31].item()),
        "cpu_fallback_ops": int(exec_stats["cpu_fallback_ops"]), "cuda_ops": int(exec_stats["cuda_ops"]),
    }

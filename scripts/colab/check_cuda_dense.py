"""Verify meta-device scaling, Dense CUDA forward/backward/step, SWA boundary, and memory stats."""

from __future__ import annotations

import dataclasses
import math
import sys

import fire

from ai_training.configs.get_scale_preset import get_scale_preset
from ai_training.model.compute_param_counts import compute_param_counts
from ai_training.model.compute_token_loss import compute_token_loss
from ai_training.model.llm_model import FireLLM
from ai_training.trainer.run_train_step import run_train_step
from ai_training.trainer.setup_train_runtime import setup_train_runtime
from ai_training.types.train_config import TrainConfig

EXPECTED_META_COUNTS: dict[str, tuple[int, int]] = {
    "tiny": (19_927_296, 19_927_296),
    "1b": (1_005_275_136, 1_005_275_136),
    "3b": (3_022_138_368, 3_022_138_368),
    "7b": (6_916_673_536, 6_916_673_536),
    "14b": (13_891_752_960, 13_891_752_960),
    "1b-moe": (1_156_359_168, 319_595_520),
    "3b-moe": (3_039_634_944, 760_555_008),
    "8b-moe": (8_178_878_464, 1_610_598_400),
}


def check_cuda_dense(device: str = "cuda:0") -> dict[str, object]:
    if "torch" in sys.modules:
        raise AssertionError("torch must not be present in sys.modules")

    for scale, expected in EXPECTED_META_COUNTS.items():
        cfg = get_scale_preset(scale)
        counts = compute_param_counts(cfg)
        assert counts == expected, f"Meta count mismatch for {scale}: {counts} != {expected}"
        actual = sum(int(p.numel()) for p in FireLLM(cfg, device="meta").parameters())
        assert actual == counts[0], f"Meta param mismatch for {scale}: {actual} != {counts[0]}"

    def assert_all_finite(tensors: list[fire.Tensor], label: str) -> None:
        for idx, tensor in enumerate(tensors):
            cpu_t = tensor.detach().to(device="cpu", dtype="f32")
            assert bool(cpu_t.isfinite().all().item()), f"Non-finite values in {label}[{idx}]"

    def check_fwd_bwd(model: FireLLM, inp: list[int], tgt: list[int], act_dtype: str, label: str) -> float:
        x_t = fire.tensor([inp], dtype="i32", device=device)
        t_t = fire.tensor([tgt], dtype="i32", device=device)
        h_out, loads = model(x_t, act_dtype=act_dtype)
        assert tuple(h_out.shape) == (1, len(inp), model.cfg.dim) and loads == {}
        loss = compute_token_loss(h_out, model.tok_emb.weight, t_t) / float(len(inp))
        loss_val = float(loss.detach().item())
        assert math.isfinite(loss_val)
        loss.backward()
        grads = [p.grad.detach().to(device="cpu", dtype="f32") for p in model.parameters() if p.grad is not None]
        assert len(grads) == len(list(model.parameters()))
        assert_all_finite([h_out, *grads], label)
        for param in model.parameters():
            param.grad = None
        return loss_val

    act_dtype = "bf16" if fire.cuda.is_bf16_supported() else "f16"
    inp64 = [1, *(64 + (i % 256) for i in range(63))]
    tgt64 = [*(64 + (i % 256) for i in range(63)), 2]
    mb64 = [([inp64], [tgt64])]

    fire.reset_execution_stats()

    tiny_cfg = get_scale_preset("tiny")
    tcfg_tiny = TrainConfig("pretrain", "tiny", "m.json", "t.json", "out", 64, 64, max_steps=4, warmup_ratio=0.25)
    rt_tiny = setup_train_runtime(tcfg_tiny, tiny_cfg, device=device)
    res_tiny = run_train_step(rt_tiny, mb64, step=0, total_steps=4, warmup_steps=1)
    assert res_tiny["is_finite"] is True and math.isfinite(float(res_tiny["loss"]))
    assert all(p.grad is None for p in rt_tiny["model"].parameters())
    assert_all_finite(list(rt_tiny["model"].parameters()), "tiny_params")

    one_b_cfg = dataclasses.replace(get_scale_preset("1b"), n_layers=1)
    tcfg_1b = TrainConfig("pretrain", "1b", "m.json", "t.json", "out", 64, 64, max_steps=4, warmup_ratio=0.25)
    rt_1b = setup_train_runtime(tcfg_1b, one_b_cfg, device=device)
    m_1b: FireLLM = rt_1b["model"]
    check_fwd_bwd(m_1b, inp64, tgt64, act_dtype, "single_block_1b")
    res_1b = run_train_step(rt_1b, mb64, step=0, total_steps=4, warmup_steps=1)
    assert res_1b["is_finite"] is True and math.isfinite(float(res_1b["loss"]))
    assert all(p.grad is None for p in m_1b.parameters())
    assert_all_finite(list(m_1b.parameters()), "single_block_1b_params")

    swa_cfg = dataclasses.replace(tiny_cfg, sliding_window=64)
    swa_model = FireLLM(swa_cfg, device=device)
    assert (not swa_model.layers[0].attn.is_global) and swa_model.layers[-1].attn.is_global
    inp128 = [1, *(64 + (i % 256) for i in range(127))]
    tgt128 = [*(64 + (i % 256) for i in range(127)), 2]
    swa_loss_val = check_fwd_bwd(swa_model, inp128, tgt128, act_dtype, "swa_t128_w64")

    fire.cuda.synchronize()
    exec_stats = fire.execution_stats()
    mem_stats = fire.memory_stats(device)
    assert int(exec_stats["cpu_fallback_ops"]) == 0, f"Unexpected CPU fallback: {exec_stats}"
    assert int(exec_stats["cuda_ops"]) > 0, f"Expected CUDA ops > 0: {exec_stats}"

    del rt_tiny, rt_1b, swa_model, m_1b
    fire.cuda.empty_cache()
    return {
        "status": "PASS",
        "device": device,
        "act_dtype": act_dtype,
        "meta_presets_verified": len(EXPECTED_META_COUNTS),
        "tiny_loss": float(res_tiny["loss"]),
        "single_block_1b_loss": float(res_1b["loss"]),
        "swa_loss": swa_loss_val,
        "cpu_fallback_ops": int(exec_stats["cpu_fallback_ops"]),
        "cuda_ops": int(exec_stats["cuda_ops"]),
        "memory_stats": mem_stats,
    }

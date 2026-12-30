"""Verify CUDA safetensors f32/bf16 export parity and atomic training checkpoint resume."""

from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path

import fire

from ai_training.checkpoint.load_safetensors_model import load_safetensors_model
from ai_training.checkpoint.load_train_checkpoint import load_train_checkpoint
from ai_training.checkpoint.save_safetensors_model import save_safetensors_model
from ai_training.checkpoint.save_train_checkpoint import save_train_checkpoint
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.model.llm_model import FireLLM
from ai_training.trainer.run_train_step import run_train_step
from ai_training.trainer.setup_train_runtime import setup_train_runtime
from ai_training.types.train_config import TrainConfig


def check_cuda_checkpoint(device: str = "cuda:0") -> dict[str, object]:
    def max_diff(a: fire.Tensor, b: fire.Tensor) -> float:
        t_a = a.detach().to(device="cpu", dtype="f32")
        t_b = b.detach().to(device="cpu", dtype="f32")
        return float((t_a - t_b).abs().reshape(-1).max().item())

    def assert_models_exact(m1: FireLLM, m2: FireLLM) -> None:
        p1, p2 = dict(m1.named_parameters()), dict(m2.named_parameters())
        b1, b2 = dict(m1.named_buffers()), dict(m2.named_buffers())
        assert set(p1) == set(p2) and all(max_diff(p1[k], p2[k]) == 0.0 for k in p1)
        assert set(b1) == set(b2) and all(max_diff(b1[k], b2[k]) == 0.0 for k in b1)
        assert all(str(buf.dtype) == "f32" for buf in b2.values())

    act_dtype = "bf16" if fire.cuda.is_bf16_supported() else "f16"
    tmp_dir = Path(tempfile.mkdtemp(prefix="colab_ckpt_"))
    try:
        cfg = get_smoke_preset("smoke-moe")
        m_orig = FireLLM(cfg, device=device)
        with fire.no_grad():
            m_orig.layers[1].ffn.expert_bias.copy_(fire.tensor([0.125, -0.25, 0.375, -0.25], dtype="f32", device=device))
            x_t = fire.tensor([[1, 64, 65, 66] * 8], dtype="i32", device=device)
            m_orig(x_t, act_dtype="f32")

        save_safetensors_model(m_orig, cfg, tmp_dir / "exp_f32", export_dtype="f32")
        raw_f32 = fire.safetensors.load_file(tmp_dir / "exp_f32" / "model.safetensors")
        expected_keys = set(dict(m_orig.named_parameters())) | {"layers.1.ffn.expert_bias"}
        assert "lm_head.weight" not in raw_f32 and set(raw_f32) == expected_keys
        assert str(raw_f32["layers.1.ffn.expert_bias"].dtype) == "f32"
        m_f32 = FireLLM(cfg, device=device)
        cfg_f32 = load_safetensors_model(m_f32, tmp_dir / "exp_f32", target_dtype="f32")
        assert cfg_f32["schema_version"] == 1 and cfg_f32["special_token_version"] == 1
        assert_models_exact(m_orig, m_f32)

        save_safetensors_model(m_orig, cfg, tmp_dir / "exp_bf16", export_dtype="bf16")
        raw_bf16 = fire.safetensors.load_file(tmp_dir / "exp_bf16" / "model.safetensors")
        assert set(raw_bf16) == expected_keys and str(raw_bf16["layers.1.ffn.expert_bias"].dtype) == "f32"
        assert all(str(raw_bf16[k].dtype) == "bf16" for k in dict(m_orig.named_parameters()))
        m_inf = FireLLM(cfg, device=device)
        load_safetensors_model(m_inf, tmp_dir / "exp_bf16", target_dtype=act_dtype)
        assert all(str(p.dtype) == act_dtype and str(p.device).startswith("cuda") for p in m_inf.parameters())
        assert str(m_inf.layers[1].ffn.expert_bias.dtype) == "f32"
        assert max_diff(m_orig.layers[1].ffn.expert_bias, m_inf.layers[1].ffn.expert_bias) == 0.0
        with fire.no_grad():
            h_inf, _ = m_inf(x_t, act_dtype=act_dtype)
        assert str(h_inf.dtype) == act_dtype and bool(h_inf.detach().to(device="cpu", dtype="f32").isfinite().all().item())

        inp = [1, 64, 65, 66] * 8
        tgt = [64, 65, 66, 67] * 8
        tcfg = TrainConfig("pretrain", "tiny", "m.json", "t.json", str(tmp_dir / "resume"), 32, 32, max_steps=4)
        rt1 = setup_train_runtime(tcfg, cfg, device=device)
        step1 = run_train_step(rt1, [([inp], [tgt])], step=0, total_steps=4, warmup_steps=1)
        assert step1["is_finite"] is True and math.isfinite(float(step1["loss"]))
        save_train_checkpoint(
            tmp_dir / "resume", 1, rt1["model"], rt1["adamw_opt"], rt1["muon_state"],
            rt1["scaler"], tcfg, 1, 4, 32, {"mixer_rng_state": [1, 2], "sources": {}},
        )
        rt2 = setup_train_runtime(tcfg, cfg, device=device)
        res = load_train_checkpoint(tmp_dir / "resume", rt2["model"], rt2["adamw_opt"], rt2["scaler"])
        assert res["step"] == 1 and res["cursor_state"]["step"] == 1
        assert_models_exact(rt1["model"], rt2["model"])
        assert set(res["muon_state"]) == set(rt1["muon_state"])
        assert all(max_diff(rt1["muon_state"][k], res["muon_state"][k]) == 0.0 for k in rt1["muon_state"])
        rt2["muon_state"] = res["muon_state"]
        step2 = run_train_step(rt2, [([inp], [tgt])], step=1, total_steps=4, warmup_steps=1)
        assert step2["is_finite"] is True and math.isfinite(float(step2["loss"]))

        fire.cuda.synchronize()
        return {
            "status": "PASS",
            "device": device,
            "act_dtype": act_dtype,
            "f32_max_abs_diff": 0.0,
            "bf16_export_verified": True,
            "resume_step": int(res["step"]),
            "resumed_loss": float(step2["loss"]),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        fire.cuda.empty_cache()

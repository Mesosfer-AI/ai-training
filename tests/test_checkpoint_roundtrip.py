"""Verify functional Muon+AdamW helpers, safetensors export, and atomic resume checkpoints."""

from __future__ import annotations
import dataclasses, json, math, tempfile
from pathlib import Path
from typing import Callable
import fire
from ai_training.checkpoint.load_safetensors_model import load_safetensors_model
from ai_training.checkpoint.load_train_checkpoint import load_train_checkpoint
from ai_training.checkpoint.save_safetensors_model import save_safetensors_model
from ai_training.checkpoint.save_train_checkpoint import save_train_checkpoint
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.model.llm_model import FireLLM
from ai_training.optim.newton_schulz5 import newton_schulz5
from ai_training.optim.partition_params import partition_params
from ai_training.optim.step_muon_group import step_muon_group
from ai_training.optim.update_expert_bias import update_expert_bias
from ai_training.optim.wsd_lr_schedule import wsd_lr_schedule
from ai_training.types.train_config import TrainConfig


def test_checkpoint_roundtrip() -> None:
    def max_diff(a: fire.Tensor, b: fire.Tensor) -> float:
        return float((a.to(dtype="f32") - b.to(dtype="f32")).abs().reshape(-1).max().item())
    def models_exact(m1: FireLLM, m2: FireLLM) -> bool:
        p1, p2, b1, b2 = dict(m1.named_parameters()), dict(m2.named_parameters()), dict(m1.named_buffers()), dict(m2.named_buffers())
        return set(p1) == set(p2) and all(max_diff(p1[k], p2[k]) == 0.0 for k in p1) and set(b1) == set(b2) and all(max_diff(b1[k], b2[k]) == 0.0 for k in b1) and all(str(b.dtype) == "f32" for b in b2.values())
    def make_adamw(parts: dict[str, list[tuple[str, fire.Tensor]]]) -> fire.optim.AdamW:
        g = [{"params": [p for _, p in parts["adamw_decay"]], "weight_decay": 0.1}, {"params": [p for _, p in parts["adamw_no_decay"]], "weight_decay": 0.0}]
        return fire.optim.AdamW(g, lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
    def run_step(m: FireLLM, parts: dict[str, list[tuple[str, fire.Tensor]]], opt: fire.optim.AdamW, mstate: dict[str, fire.Tensor], sc: fire.amp.DynamicScaler) -> None:
        h, _ = m(fire.tensor([[1, 2, 3, 4]], dtype="i32"), act_dtype="f32")
        ((h * h).sum() * sc.scale).backward()
        assert sc.unscale()
        opt.step()
        step_muon_group(parts["muon"], mstate, lr=1e-3, momentum=0.95, weight_decay=0.1, ns_steps=5)
        for p in m.parameters():
            p.grad = None
    def expect_val_err(fn: Callable[[], object]) -> None:
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Expected ValueError")
    cfg_dense, cfg_moe = get_smoke_preset("smoke-dense"), get_smoke_preset("smoke-moe")
    cfg_untied = dataclasses.replace(cfg_dense, tie_word_embeddings=False)
    m_dense, m_moe, m_untied = FireLLM(cfg_dense), FireLLM(cfg_moe), FireLLM(cfg_untied)
    p_dense, p_moe = partition_params(m_dense, "muon-adamw"), partition_params(m_moe, "muon-adamw")
    p_moe_adamw, p_untied = partition_params(m_moe, "adamw"), partition_params(m_untied, "muon-adamw")
    moe_muon = {n for n, _ in p_moe["muon"]}
    assert {"layers.0.attn.w_q", "layers.0.ffn.w_gate_up", "layers.1.ffn.shared_w_gate_up", "layers.1.ffn.shared_w_down"} <= moe_muon
    assert {"tok_emb.weight", "layers.0.attn.w_gate", "layers.1.ffn.w_router", "layers.1.ffn.w_gate_up", "layers.1.ffn.w_down"} <= {n for n, _ in p_moe["adamw_decay"]}
    assert {"layers.0.norm1_gamma", "final_norm_gamma"} <= {n for n, _ in p_moe["adamw_no_decay"]} and not p_moe_adamw["muon"]
    assert sum(len(v) for v in p_dense.values()) == len(list(m_dense.named_parameters())) and "lm_head.weight" in {n for n, _ in p_untied["adamw_decay"]} and "lm_head.weight" not in {n for n, _ in p_untied["muon"]}
    for shape, dt in (((8, 4), "f32"), ((4, 8), "bf16")):
        orth = newton_schulz5(fire.randn(shape, dtype="f32"), steps=5, compute_dtype=dt)
        assert tuple(orth.shape) == shape and str(orth.dtype) == "f32" and bool(orth.isfinite().all().item())
    ns_f16 = newton_schulz5(1e5 * fire.eye(4, dtype="f32"), steps=5, compute_dtype="f16")
    assert str(ns_f16.dtype) == "f32" and bool(ns_f16.isfinite().all().item()) and max_diff(ns_f16 @ ns_f16.transpose(0, 1), fire.eye(4, dtype="f32")) < 0.5
    assert abs(wsd_lr_schedule(0, 10, 4, 1e-3, "pretrain") - 2.5e-4) < 1e-9 and abs(wsd_lr_schedule(9, 10, 4, 1e-3, "pretrain") - 1e-3) < 1e-9
    assert abs(wsd_lr_schedule(4, 10, 4, 1e-3, "sft") - 1e-3) < 1e-9 and abs(wsd_lr_schedule(7, 10, 4, 1e-3, "sft") - 1e-3 * (1.0 - math.sqrt(0.4))) < 1e-9
    assert abs(wsd_lr_schedule(7, 10, 4, 1e-3, "midtrain") - 1e-3 * (1.0 - math.sqrt(0.5))) < 1e-9 and abs(wsd_lr_schedule(10, 10, 4, 1e-3, "midtrain")) < 1e-9
    adamw_opt, scaler, muon_state = make_adamw(p_moe), fire.amp.DynamicScaler(m_moe, init_scale=256.0, enabled=True), {}
    for _ in range(2):
        run_step(m_moe, p_moe, adamw_opt, muon_state, scaler)
    assert set(muon_state) == moe_muon and all(str(t.dtype) == "f32" and bool(t.isfinite().all().item()) for t in muon_state.values())
    update_expert_bias(m_moe, {1: fire.tensor([0.0, 4.0, 0.0, 4.0], dtype="f32")}, gamma=1e-3, in_cooldown=False)
    bias_vals = m_moe.layers[1].ffn.expert_bias.tolist()
    assert bias_vals[0] > 0.0 and bias_vals[1] < 0.0 and abs(float(m_moe.layers[1].ffn.expert_bias.mean().item())) < 1e-6
    update_expert_bias(m_moe, {1: fire.tensor([8.0, 0.0, 0.0, 0.0], dtype="f32")}, gamma=1e-3, in_cooldown=True)
    assert m_moe.layers[1].ffn.expert_bias.tolist() == bias_vals
    with tempfile.TemporaryDirectory(prefix="fire_ckpt_test_", ignore_cleanup_errors=True) as td:
        tmp_dir = Path(td)
        (tmp_dir / "src_tok.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
        save_safetensors_model(m_moe, cfg_moe, tmp_dir / "exp_f32", export_dtype="f32", tokenizer_path=str(tmp_dir / "src_tok.json"))
        raw_f32 = fire.safetensors.load_file(tmp_dir / "exp_f32" / "model.safetensors")
        assert set(raw_f32) == set(dict(m_moe.named_parameters())) | set(dict(m_moe.named_buffers())) and "lm_head.weight" not in raw_f32 and str(raw_f32["layers.1.ffn.expert_bias"].dtype) == "f32" and (tmp_dir / "exp_f32" / "tokenizer.json").is_file()
        m_moe_f32 = FireLLM(cfg_moe)
        cfg_out = load_safetensors_model(m_moe_f32, tmp_dir / "exp_f32", target_dtype="f32")
        assert cfg_out["schema_version"] == 1 and cfg_out["special_token_version"] == 1 and models_exact(m_moe, m_moe_f32)
        save_safetensors_model(m_moe, cfg_moe, tmp_dir / "exp_bf16", export_dtype="bf16")
        raw_bf16 = fire.safetensors.load_file(tmp_dir / "exp_bf16" / "model.safetensors")
        assert str(raw_bf16["tok_emb.weight"].dtype) == "bf16" and str(raw_bf16["layers.1.ffn.expert_bias"].dtype) == "f32"
        m_moe_bf16 = FireLLM(cfg_moe)
        load_safetensors_model(m_moe_bf16, tmp_dir / "exp_bf16", target_dtype="bf16")
        assert all(str(p.dtype) == "bf16" for p in m_moe_bf16.parameters()) and max_diff(m_moe.layers[1].ffn.expert_bias, m_moe_bf16.layers[1].ffn.expert_bias) == 0.0
        assert str(m_moe_bf16.to(dtype="bf16").layers[1].ffn.expert_bias.dtype) == "bf16"
        load_safetensors_model(m_moe_bf16, tmp_dir / "exp_bf16", target_dtype="f32")
        assert all(str(p.dtype) == "f32" for p in m_moe_bf16.parameters()) and str(m_moe_bf16.layers[1].ffn.expert_bias.dtype) == "f32" and max_diff(m_moe.layers[1].ffn.expert_bias, m_moe_bf16.layers[1].ffn.expert_bias) == 0.0
        save_safetensors_model(m_untied, cfg_untied, tmp_dir / "exp_untied", export_dtype="f32")
        m_untied_re = FireLLM(cfg_untied)
        load_safetensors_model(m_untied_re, tmp_dir / "exp_untied", target_dtype="f32")
        assert "lm_head.weight" in fire.safetensors.load_file(tmp_dir / "exp_untied" / "model.safetensors") and models_exact(m_untied, m_untied_re)
        for bad_k in ("schema_version", "special_token_version"):
            (tmp_dir / "exp_untied" / "config.json").write_text(json.dumps({**cfg_out, bad_k: 2}), encoding="utf-8")
            expect_val_err(lambda: load_safetensors_model(m_untied_re, tmp_dir / "exp_untied", target_dtype="f32"))
        tcfg = TrainConfig("pretrain", "tiny", "m.json", "t.json", str(tmp_dir / "run"), 64, 64, max_steps=20)
        _, cur_path = save_train_checkpoint(tmp_dir / "run", 5, m_moe, adamw_opt, muon_state, scaler, tcfg, 2, 20, 320, {"mixer_rng_state": [3, [1, 2], None], "sources": {"s0": {"shard_idx": 0, "row_group": 1, "row_offset": 4}}})
        (tmp_dir / "run" / "checkpoint_step_000010.safetensors").write_bytes(b"orphaned")
        m_res = FireLLM(cfg_moe)
        p_res = partition_params(m_res, "muon-adamw")
        opt_res, scaler_res = make_adamw(p_res), fire.amp.DynamicScaler(m_res, init_scale=64.0, enabled=True)
        expect_val_err(lambda: load_train_checkpoint(tmp_dir / "run", FireLLM(cfg_moe).to(dtype="bf16"), opt_res, scaler_res))
        handles_before = {n: p.handle for n, p in m_res.named_parameters()}
        m_res.layers[1].ffn.register_buffer("expert_bias", m_res.layers[1].ffn.expert_bias.to(dtype="bf16"))
        res = load_train_checkpoint(tmp_dir / "run", m_res, opt_res, scaler_res)
        assert {n: p.handle for n, p in m_res.named_parameters()} == handles_before and res["step"] == 5 and res["cursor_state"]["step"] == 5 and res["warmup_steps"] == 2 and res["total_steps"] == 20 and res["tokens_seen"] == 320 and res["train_cfg"]["stage"] == "pretrain" and scaler_res.state_dict() == scaler.state_dict() and models_exact(m_moe, m_res)
        sd0, sd1 = adamw_opt.state_dict(), opt_res.state_dict()
        assert sd0["param_groups"] == sd1["param_groups"] and all(max_diff(v["exp_avg"], sd1["state"][k]["exp_avg"]) == 0.0 and max_diff(v["exp_avg_sq"], sd1["state"][k]["exp_avg_sq"]) == 0.0 for k, v in sd0["state"].items()) and all(max_diff(muon_state[k], res["muon_state"][k]) == 0.0 for k in muon_state)
        pre_res = {n: p.detach().clone() for n, p in m_res.named_parameters()}
        run_step(m_res, p_res, opt_res, res["muon_state"], scaler_res)
        assert all(bool(p.isfinite().all().item()) for p in m_res.parameters()) and max(max_diff(pre_res[n], p) for n, p in p_res["adamw_decay"]) > 0.0 and max(max_diff(pre_res[n], p) for n, p in p_res["muon"]) > 0.0
        cur_path.write_text(json.dumps({"step": 99}), encoding="utf-8")
        expect_val_err(lambda: load_train_checkpoint(tmp_dir / "run", m_res, opt_res, scaler_res))
        print("CHECKPOINT_ROUNDTRIP_OK")
if __name__ == "__main__":
    test_checkpoint_roundtrip()

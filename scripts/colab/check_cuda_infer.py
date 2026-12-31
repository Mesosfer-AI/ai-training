"""Verify CUDA linear KV-cache decode, overflow guard, rollback, 5-state FSM, and 2-tool loop."""

from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path

import fire

from ai_training.checkpoint.load_safetensors_model import load_safetensors_model
from ai_training.checkpoint.save_safetensors_model import save_safetensors_model
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.inference.allocate_kv_cache import allocate_kv_cache
from ai_training.inference.apply_allowlist_and_penalties import apply_allowlist_and_penalties
from ai_training.inference.decode_next_token import decode_next_token
from ai_training.inference.generate_turn import generate_turn
from ai_training.inference.run_tool_loop import run_tool_loop
from ai_training.inference.sample_next_token import sample_next_token
from ai_training.model.llm_model import FireLLM
from ai_training.tokenizer.encode_plain_text import encode_plain_text
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer


def check_cuda_infer(device: str = "cuda:0") -> dict[str, object]:
    def make_scripted(base: FireLLM, script: list[int]) -> object:
        class _Scripted:
            def __init__(self) -> None:
                self.cfg, self.pos = base.cfg, 0

            def __call__(self, input_ids: fire.Tensor, act_dtype: str = "f32", cache: object = None, return_last_logits: bool = True) -> tuple[fire.Tensor, dict[int, fire.Tensor]]:
                seq = [int(v) for v in input_ids.reshape(-1).tolist()]
                real_logits, loads = base(input_ids, act_dtype=act_dtype, cache=cache, return_last_logits=return_last_logits)
                target = script[min(self.pos, len(script) - 1)]
                if seq != [13]:
                    self.pos += 1
                vals = [-10.0] * int(real_logits.shape[-1])
                vals[target] = 10.0
                return fire.tensor([[vals]], dtype="f32", device=str(real_logits.device)), loads

        return _Scripted()

    act_dtype = "bf16" if fire.cuda.is_bf16_supported() else "f16"
    tmp_dir = Path(tempfile.mkdtemp(prefix="colab_infer_"))
    try:
        corpus = tmp_dir / "corpus.txt"
        corpus.write_text('{"id":"c1","name":"calculator","arguments":{"expr":"6*7"}} {"id":"c2","name":"lookup_fixture","arguments":{"domain":"weather","query":"Jakarta"}} done 42\n', encoding="utf-8")
        tok = train_bpe_tokenizer([str(corpus)], str(tmp_dir / "tok.json"), vocab_size=512)
        cfg = get_smoke_preset("smoke-moe")
        m_src = FireLLM(cfg, device=device)
        save_safetensors_model(m_src, cfg, tmp_dir / "ckpt", export_dtype="bf16")
        model = FireLLM(cfg, device=device)
        load_safetensors_model(model, tmp_dir / "ckpt", target_dtype=act_dtype)
        del m_src

        fire.reset_execution_stats()
        seq = [1, 8, 64, 65, 66, 67, 68]
        cache = allocate_kv_cache(cfg, max_seq_len=32, device=device, dtype=act_dtype, batch_size=1)
        with fire.no_grad():
            full_logits, _ = model(fire.tensor([seq], dtype="i32", device=device), act_dtype=act_dtype, return_last_logits=True)
        last_logits = decode_next_token(model, seq[:4], cache, act_dtype, device)
        assert last_logits is not None and int(cache.cache_seqlens.item()) == 4
        for tok_id in seq[4:]:
            last_logits = decode_next_token(model, [tok_id], cache, act_dtype, device)
            assert last_logits is not None
        kv_diff = float((full_logits.reshape(-1).detach().to(device="cpu", dtype="f32") - last_logits.detach().to(device="cpu", dtype="f32")).abs().max().item())
        assert kv_diff < 5e-2 and int(cache.cache_seqlens.item()) == len(seq)

        small_cache = allocate_kv_cache(cfg, max_seq_len=5, device=device, dtype=act_dtype)
        assert decode_next_token(model, [1, 2, 3, 4], small_cache, act_dtype, device) is not None
        assert decode_next_token(model, [5, 6], small_cache, act_dtype, device) is None and int(small_cache.cache_seqlens.item()) == 4

        raw = fire.full((512,), 2.0, dtype="f32", device=device)
        m_th = apply_allowlist_and_penalties(raw, "IN_THINK", True, False, False, 0, []).to(device="cpu")
        m_pt = apply_allowlist_and_penalties(raw, "POST_THINK", True, True, False, 0, []).to(device="cpu")
        m_tl = apply_allowlist_and_penalties(raw, "IN_TOOL", True, True, False, 1, []).to(device="cpu")
        m_ae = apply_allowlist_and_penalties(raw, "AFTER_TOOL_END", True, True, False, 8, []).to(device="cpu")
        m_rp = apply_allowlist_and_penalties(raw, "IN_REPLY", True, True, False, 0, [13, 64, 65], 2.0, 0.5).to(device="cpu")
        assert math.isfinite(float(m_th[17].item())) and math.isinf(float(m_th[13].item()))
        assert math.isfinite(float(m_pt[24].item())) and math.isfinite(float(m_tl[25].item()))
        assert math.isfinite(float(m_ae[13].item())) and math.isinf(float(m_ae[24].item()))
        assert abs(float(m_rp[13].item()) - 2.0) < 1e-5 and abs(float(m_rp[64].item()) - 0.5) < 1e-5
        s_tk = sample_next_token(raw, temperature=0.8, top_k=8, top_p=0.9)
        s_tp = sample_next_token(raw, temperature=0.8, top_k=0, top_p=0.9)
        assert 0 <= s_tk < 512 and 0 <= s_tp < 512

        prefill_nt, prefill_th = [1, 8, 64, 9, 10, 65, 11, 12, 16, 17], [1, 8, 64, 9, 10, 65, 11, 12, 16]
        c_tool = allocate_kv_cache(cfg, max_seq_len=32, device=device, dtype=act_dtype)
        t_tool = generate_turn(make_scripted(model, [24, 64, 65, 25, 13]), tok, c_tool, prefill_nt, act_dtype, device, True, True)
        assert t_tool["stop_reason"] == "tool_turn" and int(c_tool.cache_seqlens.item()) == len(prefill_nt) + 5

        rb_cases = ((prefill_th, False, False, [64, 65, 66], len(prefill_th) - 1), (prefill_nt, True, True, [24, 64, 65], len(prefill_nt)), (prefill_nt, True, True, [24, 64, 25], len(prefill_nt)))
        for pre_ids, t_en, nt_flag, script, exp_pos in rb_cases:
            c_rb = allocate_kv_cache(cfg, max_seq_len=32, device=device, dtype=act_dtype)
            t_rb = generate_turn(make_scripted(model, script), tok, c_rb, pre_ids, act_dtype, device, t_en, nt_flag, max_new_tokens=3)
            assert t_rb["rolled_back"] is True and int(c_rb.cache_seqlens.item()) == exp_pos

        c1 = encode_plain_text(tok, '{"id":"c1","name":"calculator","arguments":{"expr":"6*7"}}')
        c2 = encode_plain_text(tok, '{"id":"c2","name":"lookup_fixture","arguments":{"domain":"weather","query":"Jakarta"}}')
        rep = encode_plain_text(tok, "done 42")
        res = run_tool_loop(make_scripted(model, [24, *c1, 25, 24, *c2, 25, 13, *rep, 13]), tok, "Compute 6*7 and Jakarta", act_dtype, device, max_seq_len=1536, max_new_tokens=256, no_think=True, tools_enabled=True)
        assert res["tool_rounds"] == 1 and len(res["tool_calls"]) == 2
        assert res["tool_calls"][0]["result"] == 42 and res["tool_calls"][1]["result"]["temp_c"] == 31
        assert "done 42" in res["reply"] and res["stop_reason"] == "assistant_end"

        raw_res = run_tool_loop(model, tok, "hello", act_dtype, device, max_seq_len=512, max_new_tokens=8, no_think=True, tools_enabled=True)
        assert set(raw_res) == {"reply", "think", "tool_rounds", "tool_calls", "stop_reason"}

        fire.cuda.synchronize()
        exec_stats = fire.execution_stats()
        assert int(exec_stats["cpu_fallback_ops"]) == 0, f"Unexpected CPU fallback: {exec_stats}"
        assert int(exec_stats["cuda_ops"]) > 0, f"Expected CUDA ops > 0: {exec_stats}"
        return {
            "status": "PASS", "device": device, "act_dtype": act_dtype, "kv_max_abs_diff": kv_diff,
            "tool_rounds": int(res["tool_rounds"]), "cpu_fallback_ops": int(exec_stats["cpu_fallback_ops"]), "cuda_ops": int(exec_stats["cuda_ops"]),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        fire.cuda.empty_cache()

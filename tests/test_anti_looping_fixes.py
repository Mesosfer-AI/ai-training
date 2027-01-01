"""Verify Packet A, B, and C anti-looping regressions across model, data, and inference."""

from __future__ import annotations
import contextlib, dataclasses, io, math, re, tempfile
from pathlib import Path
from typing import Callable
from unittest.mock import patch
import fire, pyarrow as pa, pyarrow.parquet as pq
from ai_training.checkpoint import save_safetensors_model, save_train_checkpoint
from ai_training.cli.cli_main import cli_main
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.data import adapt_sft_row, adapt_tool_trace_row, clean_tool_system_prompt, commit_curation_state, iter_prose_candidates, iter_tool_sft_records, load_curation_state, make_dedup_filter
from ai_training.inference import allocate_kv_cache, apply_allowlist_and_penalties, generate_turn
from ai_training.model.init_sft_special_tokens import SFT_ALL_IDS, SFT_MID_CLOSE_IDS, SFT_OPEN_IDS, SFT_TURN_CLOSE_ID, init_sft_special_tokens
from ai_training.model.llm_model import FireLLM
from ai_training.optim.wsd_lr_schedule import wsd_lr_schedule
from ai_training.sandbox.eval_calculator import eval_calculator
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer
from ai_training.trainer.setup_train_runtime import setup_train_runtime
from ai_training.types.train_config import TrainConfig

def test_anti_looping_fixes() -> None:
    def expect_err(exc_cls: type[Exception], fn: Callable[[], object]) -> None:
        try:
            fn()
        except exc_cls:
            return
        raise AssertionError(f"Expected {exc_cls.__name__}")
    max_diff = lambda a, b: float((a.to(dtype="f32") - b.to(dtype="f32")).abs().reshape(-1).max().item())
    def shift_eos(dst: fire.Tensor, src: fire.Tensor, delta: float) -> None:
        with fire.no_grad():
            dst.copy_(fire.cat([src.narrow(0, 0, 2), src.narrow(0, 2, 1) + delta, src.narrow(0, 3, int(src.shape[0]) - 3)], dim=0))
    def check_packet_a(tmp: Path) -> None:
        smoke, non_sft = get_smoke_preset("smoke-dense"), ({0, 1, 2, 32, 33, 34} | (set(range(64)) - SFT_ALL_IDS))
        untied = dataclasses.replace(smoke, tie_word_embeddings=False)
        assert len(SFT_ALL_IDS) == 14 and smoke.tie_word_embeddings and not untied.tie_word_embeddings
        for cfg in (smoke, untied):
            m, m1 = FireLLM(cfg, device="cpu"), FireLLM(cfg, device="cpu")
            tok_h, tok0 = m.tok_emb.weight.handle, m.tok_emb.weight.detach().clone()
            lm_h, lm0 = (None, None) if cfg.tie_word_embeddings else (m.lm_head.weight.handle, m.lm_head.weight.detach().clone())
            for dst, src in [(m1.tok_emb.weight, m.tok_emb.weight)] + ([] if lm0 is None else [(m1.lm_head.weight, m.lm_head.weight)]):
                shift_eos(dst, src, 100.0)
            init_sft_special_tokens(m, seed=42), init_sft_special_tokens(m1, seed=42)
            assert m.tok_emb.weight.handle == tok_h and (cfg.tie_word_embeddings or m.lm_head.weight.handle == lm_h)
            for w, w0 in [(m.tok_emb.weight, tok0)] + ([] if lm0 is None else [(m.lm_head.weight, lm0)]):
                assert all(max_diff(w.narrow(0, i, 1), w0.narrow(0, i, 1)) > 0.0 for i in SFT_ALL_IDS)
                assert all(max_diff(w.narrow(0, i, 1), w0.narrow(0, i, 1)) == 0.0 for i in non_sft) and max_diff(w.narrow(0, 64, int(w.shape[0]) - 64), w0.narrow(0, 64, int(w.shape[0]) - 64)) == 0.0
            out0, out1 = (m.tok_emb.weight, m1.tok_emb.weight) if cfg.tie_word_embeddings else (m.lm_head.weight, m1.lm_head.weight)
            assert cfg.tie_word_embeddings or all(max_diff(m1.tok_emb.weight.narrow(0, i, 1), m.tok_emb.weight.narrow(0, i, 1)) == 0.0 for i in SFT_ALL_IDS)
            assert all(max_diff(out1.narrow(0, i, 1), out0.narrow(0, i, 1)) == 0.0 for i in SFT_OPEN_IDS)
            assert max_diff(out1.narrow(0, SFT_TURN_CLOSE_ID, 1) - out0.narrow(0, SFT_TURN_CLOSE_ID, 1), fire.full((1, cfg.dim), 50.0, dtype="f32")) < 1e-4
            assert all(max_diff(out1.narrow(0, i, 1) - out0.narrow(0, i, 1), fire.full((1, cfg.dim), 20.0, dtype="f32")) < 1e-4 for i in SFT_MID_CLOSE_IDS)
        m_meta, m0, exp_dir, res_dir = FireLLM(smoke, device="meta"), FireLLM(smoke, device="cpu"), tmp / "exp", tmp / "res"
        init_sft_special_tokens(m_meta, seed=42), save_safetensors_model.save_safetensors_model(m0, smoke, exp_dir, export_dtype="f32")
        rt_sft = setup_train_runtime(TrainConfig("sft", "tiny", "m.json", "t.json", str(tmp / "sft"), 64, 64, max_steps=4, init_from=str(exp_dir)), smoke, device="cpu")
        rt_mid = setup_train_runtime(TrainConfig("midtrain", "tiny", "m.json", "t.json", str(tmp / "mid"), 64, 64, max_steps=4, init_from=str(exp_dir)), smoke, device="cpu")
        sft_res_cfg = TrainConfig("sft", "tiny", "m.json", "t.json", str(res_dir), 64, 64, max_steps=4)
        save_train_checkpoint.save_train_checkpoint(res_dir, 1, rt_mid["model"], rt_mid["adamw_opt"], {}, rt_mid["scaler"], sft_res_cfg, 0, 4, 64, {})
        rt_res = setup_train_runtime(dataclasses.replace(sft_res_cfg, resume=str(res_dir)), smoke, device="cpu")
        assert str(m_meta.tok_emb.weight.device) == "meta" and all(max_diff(rt_sft["model"].tok_emb.weight.narrow(0, i, 1), m0.tok_emb.weight.narrow(0, i, 1)) > 0.0 for i in SFT_ALL_IDS)
        assert max_diff(rt_mid["model"].tok_emb.weight, m0.tok_emb.weight) == 0.0 and max_diff(rt_res["model"].tok_emb.weight, m0.tok_emb.weight) == 0.0
        dec = [wsd_lr_schedule(s, 105, 5, 1.0, "sft") for s in range(25, 106)]
        assert all(wsd_lr_schedule(s, 105, 5, 1.0, "sft") == 1.0 for s in range(5, 26)) and dec[-1] == 0.0
        assert all(dec[i] > dec[i + 1] for i in range(len(dec) - 1)) and all(math.isclose(dec[i], 1.0 - math.sqrt(i / 80.0), abs_tol=1e-9) for i in range(len(dec)))
    def check_packet_b(tmp: Path) -> None:
        prose_pq = tmp / "prose.parquet"
        pq.write_table(pa.Table.from_pylist([{"messages": [{"role": "user", "content": "Explain hashing."}, {"role": "assistant", "content": "<think>secret</think>Deterministic hashing maps bytes cleanly across machines and runs."}]}, {"messages": [{"role": "user", "content": "Explain trees."}, {"role": "assistant", "content": "<think>unclosed reasoning chain without closing tag across prose."}]}, {"messages": [{"role": "user", "content": "Explain graphs."}, {"role": "assistant", "content": "Orphan closing tag </think> followed by visible prose across runs."}]}]), prose_pq)
        p_out = list(iter_prose_candidates.iter_prose_candidates([str(prose_pq)], messages_col="messages", min_chars=20))
        assert len(p_out) == 1 and "secret" not in p_out[0]["row"]["text"] and "<think" not in p_out[0]["row"]["text"].lower() and "Deterministic hashing" in p_out[0]["row"]["text"]
        csp = clean_tool_system_prompt.clean_tool_system_prompt
        raw_sys = 'Persona A.\nUse <tool_call>{"name": "f"}</tool_call> now.\nWrap <tool_call>\n{"name": "g"}\n</tool_call> XML tags.\n# Tools\nPydantic model JSON schema\n   \n   \nKeep B.'
        assert csp(raw_sys) == "Persona A.\n\nKeep B." and all(csp(x) == "You are a helpful assistant." for x in ("", "  \n ", None, 123))
        xml_sys = 'Stay brief.\n<tools>\n[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}}]\n</tools>\nUse <tool_call>{"name":"lookup"}</tool_call>.'
        tr_out = adapt_tool_trace_row.adapt_tool_trace_row({"messages": [{"role": "system", "content": xml_sys}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": '<tool_call>{"name":"lookup","arguments":{"q":"x"}}</tool_call>'}, {"role": "tool", "content": '{"ok":1}'}, {"role": "assistant", "content": "Done"}]})
        sft_out = adapt_sft_row.adapt_sft_row({"messages": [{"role": "system", "content": ""}, {"role": "user", "content": "Explain hashing."}, {"role": "assistant", "content": "Hash tables map keys to buckets reliably with average constant lookup time."}]}, {"format": "messages", "min_reply_chars": 16})
        assert tr_out is not None and [t["name"] for t in tr_out["tools"]] == ["lookup"] and tr_out["system"] == "Stay brief." and sft_out is not None and sft_out["row"]["system"] == "You are a helpful assistant."
        sd, tr_d, va_d, (seen_p, buf_p, _, k) = tmp / "st", tmp / "pre_tr", tmp / "pre_va", make_dedup_filter.make_dedup_filter(1024)
        tr_d.mkdir(), va_d.mkdir(), pq.write_table(pa.Table.from_pylist([{"text": "x"}]), tr_d / "0.parquet"), pq.write_table(pa.Table.from_pylist([{"text": "y"}]), va_d / "0.parquet")
        assert not seen_p(b"0123456789abcdef") and any(buf_p)
        fp1 = {"scale": "tiny", "lang": "en_code", "budget_ratio": 0.01, "catalog_sha256": "a" * 64}
        fp2 = {**fp1, "catalog_sha256": "b" * 64}
        commit_curation_state.commit_curation_state(sd, "pretrain", "pretrain_web", tr_d, {"ok": 1}, buf_p, set(), n_bytes=len(buf_p), k=k, fingerprint=fp1)
        expect_err(ValueError, lambda: load_curation_state.load_curation_state(sd, "pretrain", expected_n_bytes=len(buf_p), expected_k=k, fingerprint=fp2, domain_dirs={"pretrain_web": (tr_d, va_d)}))
        mid_buf, mid_done = load_curation_state.load_curation_state(sd, "midtrain", expected_n_bytes=len(buf_p), expected_k=k, fingerprint=fp2, domain_dirs={"midtrain_web": (tmp / "m_tr", tmp / "m_va")}, planned_pretrain_domains={"pretrain_web"})
        assert mid_buf == buf_p and any(mid_buf) and make_dedup_filter.make_dedup_filter(1024, init_buf=mid_buf)[0](b"0123456789abcdef") and mid_done == set()
        pos, neg = list(iter_tool_sft_records.iter_tool_sft_records("positive", seed=42)), list(iter_tool_sft_records.iter_tool_sft_records("negative", seed=42))
        calc_pairs = [(str(c["arguments"]["expr"]), o["result"]) for r in pos for t in r["turns"] for ex in t["tool_exchanges"] for c, o in zip(ex["tool_calls"], ex["outputs"]) if c["name"] == "calculator"]
        assert pos and neg and all(sum(r["mode"] == "think" for r in rs) == sum(r["mode"] == "no_think" for r in rs) == len(rs) // 2 for rs in (pos, neg)) and 0.72 <= sum(r["system"] == "You are a helpful assistant." for r in pos) / len(pos) <= 0.78
        assert all((t["final_think"] == "") == (r["mode"] == "no_think") and all((ex["think"] == "") == (r["mode"] == "no_think") for ex in t["tool_exchanges"]) for rs in (pos, neg) for r in rs for t in r["turns"]) and calc_pairs and all(all(2 <= int(n) <= 99 for n in re.findall(r"\d+", e)) and math.isclose(float(eval_calculator(e)), float(v), rel_tol=1e-9, abs_tol=1e-9) for e, v in calc_pairs)
    def check_packet_c(tmp: Path) -> None:
        raw, smoke, ap = fire.full((512,), 2.0, dtype="f32"), get_smoke_preset("smoke-dense"), apply_allowlist_and_penalties.apply_allowlist_and_penalties
        m_fp = ap(raw, "IN_REPLY", False, True, False, 0, [13, 64, 65, 65, 66, 66, 66], frequency_penalty=0.25)
        m_tool = ap(raw, "IN_TOOL", True, True, False, 1, [64, 65, 65], repetition_penalty=2.0, presence_penalty=0.5, frequency_penalty=0.25)
        m_after = ap(raw, "AFTER_TOOL_END", True, True, False, 1, [13, 24, 64], repetition_penalty=2.0, presence_penalty=0.5, frequency_penalty=0.25)
        assert all(abs(float(m_fp[t].item()) - v) < 1e-6 for t, v in ((13, 2.0), (64, 1.75), (65, 1.5), (66, 1.25), (67, 2.0)))
        assert all(abs(float(m_tool[t].item()) - 2.0) < 1e-6 for t in (25, 64, 65)) and all(abs(float(m_after[t].item()) - 2.0) < 1e-6 for t in (13, 24))
        base, cache, step_i, plan = FireLLM(smoke, device="cpu"), allocate_kv_cache.allocate_kv_cache(smoke, max_seq_len=64, device="cpu", dtype="f32", batch_size=1), [0], ({70: 5.0}, {70: 5.0}, {17: 5.0}, {70: 1.0, 71: 0.8}, {70: 1.0, 71: 0.8}, {13: 5.0})
        def scripted(ids: fire.Tensor, act_dtype: str = "f32", cache: object = None, return_last_logits: bool = True) -> tuple[fire.Tensor, dict[int, fire.Tensor]]:
            _, loads = base(ids, act_dtype=act_dtype, cache=cache, return_last_logits=return_last_logits)
            vals = [plan[min(step_i[0], len(plan) - 1)].get(i, -10.0) for i in range(smoke.vocab_size)]
            step_i[0] += 1
            return fire.tensor([[vals]], dtype="f32"), loads
        turn = generate_turn.generate_turn(scripted, None, cache, [1, 12, 16], "f32", "cpu", False, False, max_new_tokens=8, max_think_tokens=8, repetition_penalty=2.0, frequency_penalty=0.5)
        assert turn["tokens"] == [70, 70, 17, 70, 71, 13] and turn["stop_reason"] == "assistant_end"
        (corp := tmp / "c.txt").write_text("hello world compute 6*7\n" * 4, encoding="utf-8")
        tok, calls, inf_base = train_bpe_tokenizer([str(corp)], str(tmp / "tok.json"), vocab_size=512), [], ["infer", "--checkpoint", "ckpt", "--tokenizer", "tok.json", "--prompt", "hi"]
        fake_loop = lambda *_a, **kw: (calls.append(kw), {"reply": "ok", "think": "", "tool_rounds": 0, "tool_calls": [], "stop_reason": "assistant_end"})[1]
        with patch("ai_training.cli.cmd_infer.load_inference_bundle", return_value=(base, smoke, tok, "cpu", "f32")), patch("ai_training.cli.cmd_infer.run_tool_loop", side_effect=fake_loop), contextlib.redirect_stdout(io.StringIO()):
            assert cli_main([*inf_base, "--max-new-tokens", "100"]) == 0 and calls[-1]["max_think_tokens"] == 50 and calls[-1]["repetition_penalty"] == 1.1 and calls[-1]["frequency_penalty"] == 0.25
            assert cli_main([*inf_base, "--tools", "--max-new-tokens", "90"]) == 0 and calls[-1]["max_think_tokens"] == 30 and cli_main([*inf_base, "--max-new-tokens", "0"]) == 0 and calls[-1]["max_think_tokens"] == 0
            assert cli_main([*inf_base, "--temperature", "0.7", "--top-k", "40", "--top-p", "0.9", "--repetition-penalty", "1.2", "--frequency-penalty", "0.3", "--max-think-tokens", "77"]) == 0
            assert (calls[-1]["temperature"], calls[-1]["top_k"], calls[-1]["top_p"], calls[-1]["repetition_penalty"], calls[-1]["frequency_penalty"], calls[-1]["max_think_tokens"]) == (0.7, 40, 0.9, 1.2, 0.3, 77)
        for bad in (("--frequency-penalty", "-0.1"), ("--top-p", "0"), ("--repetition-penalty", "0"), ("--max-think-tokens", "-1")):
            expect_err(ValueError, lambda b=bad: cli_main([*inf_base, *b]))
    with tempfile.TemporaryDirectory(prefix="fire_antiloop_", ignore_cleanup_errors=True) as td:
        check_packet_a(p := Path(td)), check_packet_b(p), check_packet_c(p)
    print("ANTI_LOOPING_FIXES_OK")
if __name__ == "__main__":
    test_anti_looping_fixes()

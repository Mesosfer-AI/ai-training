"""Verify Packet E tool-loop recovery, CLI defaults, and Packet F tool SFT curation."""

from __future__ import annotations
import contextlib, io, json, math, tempfile
from pathlib import Path
from typing import Callable
from unittest.mock import patch
import fire
from ai_training.cli.cli_main import cli_main
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.data import adapt_sft_row, clean_tool_system_prompt, iter_tool_sft_records
from ai_training.inference import allocate_kv_cache, apply_allowlist_and_penalties, generate_turn, parse_tool_calls, run_tool_loop
from ai_training.model.llm_model import FireLLM
from ai_training.sandbox.lookup_fixture import FIXTURES
from ai_training.tokenizer.encode_plain_text import encode_plain_text
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer

def test_tool_loop_recovery() -> None:
    def expect_err(fn: Callable[[], object]) -> None:
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Expected ValueError")
    def make_scripted(base: FireLLM, choose: Callable[[list[int], int], int]) -> object:
        step = [0]
        def scripted(ids: fire.Tensor, act_dtype: str = "f32", cache: object = None, return_last_logits: bool = True) -> tuple[fire.Tensor, dict[int, fire.Tensor]]:
            seq = [int(v) for v in ids.reshape(-1).tolist()]
            _, loads = base(ids, act_dtype=act_dtype, cache=cache, return_last_logits=return_last_logits)
            tgt = choose(seq, step[0])
            if seq != [13]:
                step[0] += 1
            return fire.tensor([[[10.0 if j == tgt else -10.0 for j in range(base.cfg.vocab_size)]]], dtype="f32"), loads
        setattr(scripted, "cfg", base.cfg)
        return scripted
    def check_packet_e(tmp: Path) -> None:
        smoke, ap, gt = get_smoke_preset("smoke-dense"), apply_allowlist_and_penalties.apply_allowlist_and_penalties, generate_turn.generate_turn
        base, raw = FireLLM(smoke, device="cpu"), fire.full((smoke.vocab_size,), 2.0, dtype="f32")
        m_in, m_af = ap(raw, "IN_TOOL", True, True, False, 1, [], tool_budget_exhausted=True), ap(raw, "AFTER_TOOL_END", True, True, False, 1, [], tool_budget_exhausted=True)
        assert [i for i in range(smoke.vocab_size) if math.isfinite(float(m_in[i].item()))] == [25] and [i for i in range(smoke.vocab_size) if math.isfinite(float(m_af[i].item()))] == [13]
        assert math.isfinite(float(ap(raw, "IN_TOOL", True, True, False, 1, [])[64].item())) and math.isfinite(float(ap(raw, "AFTER_TOOL_END", True, True, False, 1, [])[24].item()))
        mk_cache = lambda: allocate_kv_cache.allocate_kv_cache(smoke, max_seq_len=64, device="cpu", dtype="f32", batch_size=1)
        t_cap = gt(make_scripted(base, lambda s, i: 24 if (i == 0 or s == [25]) else 70), None, mk_cache(), [1, 12, 16, 17], "f32", "cpu", True, True, max_new_tokens=16, max_tool_tokens=4)
        assert t_cap["stop_reason"] == "tool_turn" and t_cap["rolled_back"] is False and t_cap["tokens"] == [24, 70, 70, 70, 70, 25, 13]
        par_plan, rb_plan, c_rb = [24, 70, 71, 72, 25, 24, 73, 74, 75, 25, 13], [24, 70, 71, 72], mk_cache()
        t_par = gt(make_scripted(base, lambda _s, i: par_plan[min(i, len(par_plan) - 1)]), None, mk_cache(), [1, 12, 16, 17], "f32", "cpu", True, True, max_new_tokens=16, max_tool_tokens=4)
        assert t_par["stop_reason"] == "tool_turn" and t_par["rolled_back"] is False and t_par["tokens"] == par_plan
        t_rb = gt(make_scripted(base, lambda _s, i: rb_plan[min(i, len(rb_plan) - 1)]), None, c_rb, [1, 12, 16, 17], "f32", "cpu", True, True, max_new_tokens=3, max_tool_tokens=256)
        assert t_rb["rolled_back"] is True and t_rb["stop_reason"] == "max_new_tokens" and t_rb["tokens"] == [24, 70, 71] and int(c_rb.cache_seqlens.item()) == 4
        (corp := tmp / "c.txt").write_text('{bad {"a": 1, bad Recovered ok\n' * 8, encoding="utf-8")
        tok = train_bpe_tokenizer([str(corp)], str(tmp / "tok.json"), vocab_size=512)
        bad_tok, rep_ids, r_st = encode_plain_text(tok, "{")[0], encode_plain_text(tok, "Recovered ok"), {"r2": False, "pos": 0, "r1_bad": 0}
        def rec_choose(seq: list[int], i: int) -> int:
            if 26 in seq:
                r_st["r2"] = True
            if r_st["r2"]:
                out = [*rep_ids, 13][min(r_st["pos"], len(rep_ids))]
                r_st["pos"] += 1 if seq != [13] else 0
                return out
            if seq == [bad_tok]:
                r_st["r1_bad"] += 1
            return 24 if (i == 0 or seq == [25]) else bad_tok
        res_rec = run_tool_loop.run_tool_loop(make_scripted(base, rec_choose), tok, "hi", "f32", "cpu", max_seq_len=512, max_new_tokens=20, no_think=True, tools_enabled=True)
        assert r_st["r1_bad"] == 17 and res_rec["tool_rounds"] == 1 and res_rec["stop_reason"] == "assistant_end"
        assert res_rec["tool_calls"][0]["status"] == "error" and "malformed" in res_rec["tool_calls"][0]["error"] and "Recovered ok" in res_rec["reply"]
        bad1, bad2 = encode_plain_text(tok, "{bad"), encode_plain_text(tok, '{"a": 1, bad')
        dup_plan = [24, *bad1, 25, 13, 24, *bad2, 25, 13]
        assert parse_tool_calls.parse_tool_calls([24, *bad1, 25, 13], tok)[0]["error"] != parse_tool_calls.parse_tool_calls([24, *bad2, 25, 13], tok)[0]["error"]
        res_dup = run_tool_loop.run_tool_loop(make_scripted(base, lambda _s, i: dup_plan[min(i, len(dup_plan) - 1)]), tok, "hi", "f32", "cpu", max_seq_len=512, max_new_tokens=32, no_think=True, tools_enabled=True)
        assert res_dup["tool_rounds"] == 1 and res_dup["stop_reason"] == "duplicate_tool_call"
        for bad in (-1, True):
            expect_err(lambda b=bad: gt(base, None, mk_cache(), [1, 12, 16, 17], "f32", "cpu", True, True, max_tool_tokens=b))
            expect_err(lambda b=bad: run_tool_loop.run_tool_loop(base, tok, "hi", "f32", "cpu", max_tool_tokens=b))
        calls, inf_base = [], ["infer", "--checkpoint", "ckpt", "--tokenizer", "tok.json", "--prompt", "hi"]
        fake_loop = lambda *_a, **kw: (calls.append(kw), {"reply": "ok", "think": "", "tool_rounds": 0, "tool_calls": [], "stop_reason": "assistant_end"})[1]
        with patch("ai_training.cli.cmd_infer.load_inference_bundle", return_value=(base, smoke, tok, "cpu", "f32")), patch("ai_training.cli.cmd_infer.run_tool_loop", side_effect=fake_loop), contextlib.redirect_stdout(io.StringIO()):
            assert cli_main(inf_base) == 0 and (calls[-1]["temperature"], calls[-1]["top_p"], calls[-1]["top_k"], calls[-1]["repetition_penalty"], calls[-1]["frequency_penalty"]) == (0.6, 0.95, 20, 1.1, 0.25)
            assert cli_main([*inf_base, "--no-think"]) == 0 and (calls[-1]["temperature"], calls[-1]["top_p"], calls[-1]["top_k"]) == (0.7, 0.9, 20)
            assert cli_main([*inf_base, "--temperature", "0.0", "--top-k", "0", "--top-p", "1.0"]) == 0 and (calls[-1]["temperature"], calls[-1]["top_k"], calls[-1]["top_p"]) == (0.0, 0, 1.0)
            assert cli_main([*inf_base, "--no-think", "--temperature", "0.0", "--top-k", "0", "--top-p", "1.0"]) == 0 and (calls[-1]["temperature"], calls[-1]["top_k"], calls[-1]["top_p"]) == (0.0, 0, 1.0)
    def check_packet_f() -> None:
        csp, disp = clean_tool_system_prompt.clean_tool_system_prompt, iter_tool_sft_records.DISP
        s1, s2 = "You may call one or more functions to assist with the user query.", "Don't make assumptions about what values to plug into functions."
        assert all(csp(s) == "You are a helpful assistant." for s in (s1, s2, f"{s1}\n{s2}")) and csp(f"Custom analyst.\n{s1}\n{s2}\nStay brief.") == "Custom analyst.\nStay brief."
        pos, neg = list(iter_tool_sft_records.iter_tool_sft_records("positive", seed=42)), list(iter_tool_sft_records.iter_tool_sft_records("negative", seed=42))
        pos_users, neg_users = [str(r["turns"][0]["user"]) for r in pos], [str(r["turns"][0]["user"]) for r in neg]
        assert len(pos) == 5000 and len(neg) >= 2560 and any("lookup_fixture" in u for u in pos_users) and all("#" not in json.dumps(r) for r in pos)
        assert "check the current weather in jakarta using the lookup_fixture tool." not in {u.strip().lower() for u in pos_users}
        fix_calls = [(str(r["turns"][0]["user"]), str(c["arguments"]["domain"]), str(c["arguments"]["query"])) for r in pos for ex in r["turns"][0]["tool_exchanges"] for c in ex["tool_calls"] if c["name"] == "lookup_fixture"]
        title_n, lower_n = sum(q == disp[q.lower()] for _, _, q in fix_calls), sum(q == q.lower() for _, _, q in fix_calls)
        assert fix_calls and all(q in u for u, _, q in fix_calls) and title_n + lower_n == len(fix_calls) and 0.45 <= title_n / len(fix_calls) <= 0.55
        assert all({disp[q], q} <= {qa for _, d, qa in fix_calls if d == dom and qa.lower() == q} for dom, tbl in FIXTURES.items() for q in tbl)
        tr_cov, va_cov, tr_u, va_u = set(), set(), set(), set()
        for r in pos:
            ad = adapt_sft_row.adapt_sft_row(r, {"format": "canonical", "min_reply_chars": 16})
            assert ad is not None
            is_val = int.from_bytes(ad["route_digest"][:4], "little") % 20 == 0
            (va_u if is_val else tr_u).add(str(r["turns"][0]["user"]))
            (va_cov if is_val else tr_cov).update(("calc" if c["name"] == "calculator" else (str(c["arguments"]["domain"]), str(c["arguments"]["query"]).lower())) for ex in r["turns"][0]["tool_exchanges"] for c in ex["tool_calls"])
        exp_keys = {"calc"} | {(dom, q) for dom, tbl in FIXTURES.items() for q in tbl}
        assert len(exp_keys) == 8 and exp_keys <= tr_cov and exp_keys <= va_cov and tr_u.isdisjoint(va_u)
        assert all(any(k in u for u in neg_users) for k in ("Hello!", "Halo!", "staying hydrated", "menjaga hidrasi", "hash tables", "tabel hash")) and all(adapt_sft_row.TRIGGER_RE.search(u) is None for u in neg_users)
        neg_tr, neg_va = set(), set()
        for r in neg:
            ad = adapt_sft_row.adapt_sft_row(r, {"format": "canonical"})
            assert ad is not None
            (neg_va if int.from_bytes(ad["route_digest"][:4], "little") % 20 == 0 else neg_tr).add(str(r["turns"][0]["user"]))
        assert neg_tr and neg_va and neg_tr.isdisjoint(neg_va)
        for rel in ("configs/mixes/sft_default.json", "configs/mixes/val_sft_default.json"):
            w = {str(s["source_id"]): float(s["weight"]) for s in json.loads((Path(__file__).resolve().parents[1] / rel).read_text(encoding="utf-8"))["sources"]}
            assert w == {"sft_general_qa": 0.36, "sft_tool_positive": 0.16, "sft_tool_negative": 0.18, "sft_coding_swe": 0.18, "sft_math_stem": 0.12} and w["sft_tool_negative"] > w["sft_tool_positive"] and math.isclose(sum(w.values()), 1.0, abs_tol=1e-9)
    with tempfile.TemporaryDirectory(prefix="fire_toolrec_", ignore_cleanup_errors=True) as td:
        check_packet_e(Path(td)), check_packet_f()
    print("TOOL_LOOP_RECOVERY_OK")
if __name__ == "__main__":
    test_tool_loop_recovery()

"""Verify Packet H inference loop/n-gram/min-think fixes and Packet I curation/catalog regressions."""

from __future__ import annotations
import contextlib, hashlib, io, json, math, re, tempfile, types, urllib.error
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch
import fire, pyarrow as pa, pyarrow.parquet as pq
from ai_training.cli.cli_main import cli_main
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.data import adapt_sft_row, adapt_tool_trace_row, build_curation_plan, iter_id_cot_sft_records, iter_once_parquet_rows, iter_tool_sft_records, make_dedup_filter, run_dataset_curation, stream_split_parquet
from ai_training.inference import allocate_kv_cache, apply_allowlist_and_penalties, generate_turn, run_tool_loop
from ai_training.model.llm_model import FireLLM
from ai_training.tokenizer.encode_plain_text import encode_plain_text
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer
HELD_OUT_PROMPTS = ("Explain in two short sentences why glass shatters faster when dropped on concrete than on grass.", "Why does a steel cargo ship float on ocean water even though steel is denser than water?", "Jelaskan secara singkat perbedaan antara gempa bumi tektonik dan gempa bumi vulkanik.", "Mengapa air laut terasa asin sedangkan air sungai di pegunungan terasa tawar?", "Write a concise Python function count_vowels(text) that returns the number of English vowels in text.", "Write a Python function is_palindrome_word(s) that ignores case and checks whether s reads the same backward.", "A bakery packs 14 croissants per box. How many croissants are in 6 boxes plus 5 extra croissants?", "Use the calculator tool to compute (47 * 13) + 19.", "Please use the calculator to find (84 * 6) - 29.", "Check the current weather in Jakarta using the lookup_fixture tool.", "Say hello and give one polite tip for staying hydrated during a warm afternoon.")
HELD_OUT_EXPRS, ARITH_RES = ("(47 * 13) + 19", "(84 * 6) - 29"), tuple(re.compile(p) for p in (r"^\d+ \+ \d+$", r"^\d+ \* \d+$", r"^\(\d+ \+ \d+\) \* \d+$", r"^\(\d+ \* \d+\) - \d+$", r"^\(\d+ \* \d+\) \+ \d+$"))
def test_sft_curation_and_loop_fixes() -> None:
    def expect_err(exc_cls: type[Exception], fn: Callable[[], object]) -> None:
        try:
            fn()
        except exc_cls:
            return
        raise AssertionError(f"Expected {exc_cls.__name__}")
    def make_scripted(base: FireLLM, choose: Callable[[list[int], int], dict[int, float]]) -> object:
        step = [0]
        def scripted(ids: fire.Tensor, act_dtype: str = "f32", cache: object = None, return_last_logits: bool = True) -> tuple[fire.Tensor, dict[int, fire.Tensor]]:
            seq = [int(v) for v in ids.reshape(-1).tolist()]
            _, loads = base(ids, act_dtype=act_dtype, cache=cache, return_last_logits=return_last_logits)
            scores = choose(seq, step[0])
            step[0] += 1 if seq != [13] else 0
            return fire.tensor([[[scores.get(j, -10.0) for j in range(base.cfg.vocab_size)]]], dtype="f32"), loads
        setattr(scripted, "cfg", base.cfg)
        return scripted
    def check_packet_h(tmp: Path) -> None:
        smoke, ap, gt, rtl = get_smoke_preset("smoke-dense"), apply_allowlist_and_penalties.apply_allowlist_and_penalties, generate_turn.generate_turn, run_tool_loop.run_tool_loop
        base, raw, ng_h = FireLLM(smoke, device="cpu"), fire.full((smoke.vocab_size,), 2.0, dtype="f32"), [70, 71, 72, 73, 70, 71, 72]
        m_un, m_me, m_ex, m_nt = ap(raw, "IN_THINK", False, False, False, 0, [], min_think_unmet=True), ap(raw, "IN_THINK", False, False, False, 0, [], min_think_unmet=False), ap(raw, "IN_THINK", False, False, True, 0, [], min_think_unmet=True), ap(raw, "IN_THINK", False, True, False, 0, [], min_think_unmet=True)
        ng_rp, ng_th, ng_tl, ng_af = ap(raw, "IN_REPLY", False, True, False, 0, ng_h, no_repeat_ngram_size=4), ap(raw, "IN_THINK", False, False, False, 0, ng_h, no_repeat_ngram_size=4), ap(raw, "IN_TOOL", True, True, False, 1, ng_h, no_repeat_ngram_size=4), ap(raw, "AFTER_TOOL_END", True, True, False, 1, ng_h, no_repeat_ngram_size=4)
        assert float(m_un[17].item()) == float("-inf") and math.isfinite(float(m_un[64].item())) and all(math.isfinite(float(m[17].item())) for m in (m_me, m_ex, m_nt)) and float(ng_rp[73].item()) == float("-inf") and math.isfinite(float(ng_rp[74].item())) and float(ng_rp[13].item()) == 2.0
        assert float(ng_th[73].item()) == float("-inf") and math.isfinite(float(ng_th[74].item())) and float(ng_th[17].item()) == 2.0 and float(ap(raw, "IN_REPLY", False, True, False, 0, [70, 71, 72, 13, 70, 71, 72], no_repeat_ngram_size=4)[13].item()) == 2.0 and float(ap(raw, "IN_THINK", False, False, False, 0, [70, 71, 72, 17, 70, 71, 72], no_repeat_ngram_size=4)[17].item()) == 2.0 and float(ng_tl[73].item()) == 2.0 and float(ng_af[13].item()) == 2.0 and float(ng_af[24].item()) == 2.0
        mk_c, mt_p, af_p = (lambda: allocate_kv_cache.allocate_kv_cache(smoke, max_seq_len=64, device="cpu", dtype="f32", batch_size=1)), ({17: 10.0, 70: 5.0}, {17: 10.0, 70: 5.0}, {71: 10.0}, {13: 10.0}), ({24: 10.0}, {70: 10.0}, {25: 10.0}, {13: 1.2, 24: 1.0})
        t_mt, t_rem, af_runs = gt(make_scripted(base, lambda _s, i: mt_p[min(i, 3)]), None, mk_c(), [1, 12, 16], "f32", "cpu", False, False, max_new_tokens=6, max_think_tokens=4), gt(make_scripted(base, lambda _s, i: ({24: 10.0}, {70: 10.0}, {25: 10.0}, {24: 10.0})[min(i, 3)]), None, mk_c(), [1, 12, 16, 17], "f32", "cpu", True, True, max_new_tokens=6, max_tool_tokens=5), [gt(make_scripted(base, lambda _s, i: af_p[min(i, 3)]), None, mk_c(), [1, 12, 16, 17], "f32", "cpu", True, True, max_new_tokens=8, temperature=0.7, top_p=0.95, top_k=20) for _ in range(20)]
        assert t_mt["tokens"][0] >= 64 and t_mt["tokens"] == [70, 17, 71, 13] and t_mt["stop_reason"] == "assistant_end" and t_rem["tokens"] == [24, 70, 25, 13] and t_rem["stop_reason"] == "tool_turn" and t_rem["state"] == "AFTER_TOOL_END" and not t_rem["rolled_back"] and len(af_runs) == 20 and all(t["stop_reason"] == "tool_turn" and t["tokens"] == [24, 70, 25, 13] and t["tokens"].count(24) == 1 for t in af_runs)
        (corp := tmp / "c.txt").write_text("hello world done ok think reply alpha beta\n" * 8, encoding="utf-8")
        tok = train_bpe_tokenizer([str(corp)], str(tmp / "tok.json"), vocab_size=512)
        for bad_fn in (lambda: ap(raw, "IN_REPLY", False, True, False, 0, [], no_repeat_ngram_size=1), lambda: gt(base, None, mk_c(), [1, 12, 16, 17], "f32", "cpu", False, True, no_repeat_ngram_size=1), lambda: rtl(base, tok, "hi", "f32", "cpu", no_repeat_ngram_size=1)):
            expect_err(ValueError, bad_fn)
        rep_ids, ok_tok, th_tok, ng_t, par_seq, p_st = encode_plain_text(tok, "done"), encode_plain_text(tok, "ok")[0], encode_plain_text(tok, "think")[0], [encode_plain_text(tok, c)[0] for c in "abcde"], [24, 70, 71, 72, 25, 24, 73, 74], {"r2": False, "pos": 0, "r0": []}
        ng_p, ng_out = ({ng_t[0]: 10.0}, {ng_t[1]: 10.0}, {ng_t[2]: 10.0}, {ng_t[3]: 10.0}, {ng_t[0]: 10.0}, {ng_t[1]: 10.0}, {ng_t[2]: 10.0}, {ng_t[3]: 10.0, ng_t[4]: 5.0}, {13: 10.0}), []
        def par_choose(seq: list[int], i: int) -> dict[int, float]:
            p_st["r2"] = p_st["r2"] or (26 in seq)
            if not p_st["r2"]:
                return (p_st["r0"].extend(seq if len(seq) == 1 else []), {par_seq[i] if i < len(par_seq) else 74: 10.0})[1]
            out = [*rep_ids, 13][min(p_st["pos"], len(rep_ids))]
            p_st["pos"] += 1 if seq != [13] else 0
            return {out: 10.0}
        res_par, res_sm, res_ng = rtl(make_scripted(base, par_choose), tok, "hi", "f32", "cpu", max_seq_len=1024, max_new_tokens=16, no_think=True, tools_enabled=True), rtl(make_scripted(base, lambda _s, i: {24: 10.0, ok_tok: 5.0} if i == 0 else {24: 10.0, 13: 5.0}), tok, "hi", "f32", "cpu", max_seq_len=1024, max_new_tokens=3, no_think=True, tools_enabled=True), rtl(make_scripted(base, lambda s, i: (ng_out.extend(s if len(s) == 1 else []), ng_p[min(i, 8)])[1]), tok, "hi", "f32", "cpu", max_seq_len=512, max_new_tokens=12, no_think=True, tools_enabled=False, no_repeat_ngram_size=4)
        assert p_st["r0"][-2:] == [25, 13] and len(p_st["r0"]) == 16 and res_par["tool_rounds"] == 1 and len(res_par["tool_calls"]) == 2 and res_par["stop_reason"] == "assistant_end" and "done" in res_par["reply"] and res_sm["tool_rounds"] == 0 and res_sm["tool_calls"] == [] and res_sm["stop_reason"] == "assistant_end" and res_sm["reply"].strip() != "" and ng_out == [*ng_t[:4], *ng_t[:3], ng_t[4], 13] and res_ng["stop_reason"] == "assistant_end" and res_ng["reply"] == "abcdabce"
        def run_th_cap(cap: int | None) -> tuple[int, dict[str, Any]]:
            st = {"cnt": 0, "done": False}
            def choose(seq: list[int], _i: int) -> dict[int, float]:
                st["done"], st["cnt"] = st["done"] or (seq == [17]), st["cnt"] + (1 if (not st["done"] and seq == [th_tok]) else 0)
                return {ok_tok: 10.0} if seq == [17] else ({13: 10.0} if st["done"] else {th_tok: 10.0})
            res = rtl(make_scripted(base, choose), tok, "hi", "f32", "cpu", max_seq_len=512, max_new_tokens=12, no_think=False, tools_enabled=False, max_think_tokens=cap)
            return st["cnt"], res
        (c_def, r_def), (c_exp, r_exp), calls = run_th_cap(None), run_th_cap(9), []
        assert c_def == 6 and c_exp == 9 and all(r["stop_reason"] == "assistant_end" and r["reply"].strip() != "" for r in (r_def, r_exp))
        with patch("ai_training.cli.cmd_infer.load_inference_bundle", return_value=(base, smoke, tok, "cpu", "f32")), patch("ai_training.cli.cmd_infer.run_tool_loop", side_effect=lambda *_a, **kw: (calls.append(kw), {"reply": "ok", "think": "", "tool_rounds": 0, "tool_calls": [], "stop_reason": "assistant_end"})[1]), contextlib.redirect_stdout(io.StringIO()):
            assert cli_main(["infer", "--checkpoint", "ckpt", "--tokenizer", "tok.json", "--prompt", "hi"]) == 0 and calls[-1]["no_repeat_ngram_size"] == 4
    def check_packet_i_stream(tmp: Path) -> None:
        rg_p, sch, itr = tmp / "shuf.parquet", pa.schema([("id", pa.int64()), ("rg", pa.int64())]), iter_once_parquet_rows.iter_once_parquet_rows
        with pq.ParquetWriter(rg_p, sch) as w:
            [w.write_table(pa.Table.from_pylist([{"id": g * 3 + j, "rg": g} for j in range(3)], schema=sch)) for g in range(10)]
        seq_r, shuf_r = list(itr([str(rg_p)], required_cols=("id", "rg"), shuffle_seed=None)), list(itr([str(rg_p)], required_cols=("id", "rg"), shuffle_seed=42))
        real_pf, st, faults = pq.ParquetFile, {"opens": 0, "closes": 0}, {(rg_ord := [shuf_r[i]["rg"] for i in range(0, 30, 3)])[0]: 2, rg_ord[3]: 1}
        def proxy_pf(p: Any, filesystem: object | None = None) -> Any:
            st["opens"], pf = st["opens"] + 1, real_pf(p, filesystem=filesystem)
            def iter_b(batch_size: int = 2048, row_groups: list[int] | None = None, columns: list[str] | None = None) -> Any:
                rg, batch = (row_groups[0] if row_groups else 0), next(pf.iter_batches(batch_size=batch_size, row_groups=row_groups, columns=columns))
                if rg in faults:
                    yield batch.slice(0, faults.pop(rg))
                    raise urllib.error.HTTPError("http://t", 503, "busy", None, None)
                yield batch
            return types.SimpleNamespace(schema_arrow=pf.schema_arrow, num_row_groups=pf.num_row_groups, iter_batches=iter_b, close=lambda: (st.__setitem__("closes", st["closes"] + 1), pf.close()))
        with patch("ai_training.data.iter_once_parquet_rows.pq.ParquetFile", side_effect=proxy_pf):
            ret_r = list(itr([str(rg_p)], required_cols=("id", "rg"), max_retries=3, retry_base_sec=0.0, shuffle_seed=42))
        mk_sub = lambda tag, n: (lambda ep: ({"row": {"text": (s := f"{tag}_{ep}_{i:04d}_" + "a" * (n - len(f"{tag}_{ep}_{i:04d}_")))}, "chars": len(s), "dedup_digest": hashlib.blake2b(s.encode(), digest_size=16).digest(), "route_digest": hashlib.blake2b(b"rt" + s.encode(), digest_size=16).digest()} for i in range(2000)))
        st_doc, st_chr = stream_split_parquet.stream_split_parquet([mk_sub("s1", 80), mk_sub("l1", 800)], [0.5, 0.5], seen_or_add=make_dedup_filter.make_dedup_filter(4096)[0], train_dir=tmp / "bd_tr", val_dir=tmp / "bd_va", train_target_chars=38_000, val_target_chars=2_000, max_epochs=1.0, out_schema=run_dataset_curation.PROSE_SCHEMA, seed=42, balance_by_docs=True), stream_split_parquet.stream_split_parquet([mk_sub("s2", 80), mk_sub("l2", 800)], [0.5, 0.5], seen_or_add=make_dedup_filter.make_dedup_filter(4096)[0], train_dir=tmp / "bc_tr", val_dir=tmp / "bc_va", train_target_chars=38_000, val_target_chars=2_000, max_epochs=1.0, out_schema=run_dataset_curation.PROSE_SCHEMA, seed=42, balance_by_docs=False)
        assert len(shuf_r) == len(seq_r) == 30 and rg_ord != list(range(10)) and len(set(rg_ord)) == 10 and sorted(r["id"] for r in shuf_r) == [r["id"] for r in seq_r] and [r["id"] for r in ret_r] == [r["id"] for r in shuf_r] and st["opens"] == 3 and st["closes"] == 3 and not faults and 0.8 <= st_doc["sub_docs"][0] / st_doc["sub_docs"][1] <= 1.25 and st_chr["sub_docs"][0] > 4 * st_chr["sub_docs"][1]
    def check_packet_i_sft(tmp: Path) -> None:
        xml_s, rep_ok = '<tools>[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}}]</tools>', "Hash tables map keys to buckets reliably with average constant lookup time."
        tr = adapt_tool_trace_row.adapt_tool_trace_row({"messages": [{"role": "system", "content": xml_s}, {"role": "user", "content": "Check."}, {"role": "assistant", "content": '<tool_call>{"name":"lookup","arguments":{"q":"ok"}}</tool_call><tool_call>{"name":"lookup","arguments":{"q":"bad"}}</tool_call>'}, {"role": "tool", "content": '{"val": 31}'}, {"role": "tool", "content": '{"error": "missing"}'}, {"role": "assistant", "content": "Done."}]})
        ad_s1, ad_s2 = adapt_sft_row.adapt_sft_row({"messages": [{"role": "system", "content": "Be brief. /think\n/no_think"}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": rep_ok}]}, {"format": "messages", "min_reply_chars": 16}), adapt_sft_row.adapt_sft_row({"messages": [{"role": "system", "content": "/no_think"}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": rep_ok}]}, {"format": "messages", "min_reply_chars": 16})
        p_id1, p_id2, p_pl = {"inputs": "Hitung 12 + 8.", "targets": "Pertama kita jumlahkan satuan dua dan delapan menjadi sepuluh lalu tambah sepuluh. Jadi, jawabannya adalah dua puluh."}, {"inputs": "Berapa 2 + 3?", "targets": "Kita tambahkan dua buah objek dengan tiga buah objek sehingga jumlah totalnya lima. Jawabannya: 5"}, {"inputs": "Apa itu fotosintesis?", "targets": "Fotosintesis adalah proses tumbuhan hijau mengubah cahaya matahari menjadi energi kimia di daun."}
        ad_c1, ad_c2, ad_no, ad_pl = adapt_sft_row.adapt_sft_row(p_id1, {"format": "pair", "extract_cot": True, "min_reply_chars": 32}), adapt_sft_row.adapt_sft_row(p_id2, {"format": "pair", "extract_cot": True, "min_reply_chars": 32}), adapt_sft_row.adapt_sft_row(p_id2, {"format": "pair", "extract_cot": False, "min_reply_chars": 32}), adapt_sft_row.adapt_sft_row(p_pl, {"format": "pair", "extract_cot": True, "min_reply_chars": 32})
        assert tr is not None and [(o["status"], o.get("result"), o.get("error")) for o in tr["turns"][0]["tool_exchanges"][0]["outputs"]] == [("ok", {"val": 31}, None), ("error", None, "missing")] and ad_s1 is not None and ad_s1["row"]["system"] == "Be brief." and ad_s2 is not None and ad_s2["row"]["system"] == "You are a helpful assistant." and ad_no is not None and ad_no["row"]["mode"] == "no_think" and json.loads(ad_no["row"]["turns"])[0]["final_think"] == "" and ad_pl is not None and ad_pl["row"]["mode"] == "no_think" and json.loads(ad_pl["row"]["turns"])[0]["final_think"] == "" and json.loads(ad_pl["row"]["turns"])[0]["reply"] == p_pl["targets"]
        assert ad_c1 is not None and ad_c1["row"]["mode"] == "think" and json.loads(ad_c1["row"]["turns"])[0]["final_think"] == "Pertama kita jumlahkan satuan dua dan delapan menjadi sepuluh lalu tambah sepuluh." and json.loads(ad_c1["row"]["turns"])[0]["reply"] == p_id1["targets"] and ad_c2 is not None and ad_c2["row"]["mode"] == "think" and json.loads(ad_c2["row"]["turns"])[0]["final_think"] == "Kita tambahkan dua buah objek dengan tiga buah objek sehingga jumlah totalnya lima." and json.loads(ad_c2["row"]["turns"])[0]["reply"] == p_id2["targets"]
        ho_norm, id_recs, id_tr, id_va, rg_tr, rg_va = {p.strip().lower() for p in HELD_OUT_PROMPTS}, list(iter_id_cot_sft_records.iter_id_cot_sft_records(seed=42)), set(), set(), set(), set()
        for r in id_recs:
            ad = adapt_sft_row.adapt_sft_row(r, {"format": "canonical", "min_reply_chars": 48})
            assert ad is not None and isinstance(rg := r.get("_route_group"), str) and rg and r["tools"] == [] and (r["turns"][0]["final_think"] == "") == (r["mode"] == "no_think")
            for dst, val in zip((id_va, rg_va) if int.from_bytes(ad["route_digest"][:4], "little") % 20 == 0 else (id_tr, rg_tr), (str(r["turns"][0]["user"]), rg)):
                dst.add(val)
        assert len(id_recs) >= 2400 and 0.73 <= sum(r["mode"] == "think" for r in id_recs) / len(id_recs) <= 0.77 and id_tr and id_va and id_tr.isdisjoint(id_va) and rg_tr and rg_va and rg_tr.isdisjoint(rg_va) and len(rg_tr | rg_va) == 480 and len(iter_id_cot_sft_records.TOPICS) == 24 and all(any(t[0] in u for u in id_tr) for t in iter_id_cot_sft_records.TOPICS) and {u.strip().lower() for u in id_tr | id_va}.isdisjoint(ho_norm) and all(p not in u.lower() for u in id_tr | id_va for p in ho_norm)
        pos, neg = list(iter_tool_sft_records.iter_tool_sft_records("positive", seed=42)), list(iter_tool_sft_records.iter_tool_sft_records("negative", seed=42))
        fix2_ord, c1_calc, c1_first = {tuple(c["name"] for c in ex["tool_calls"]) for r in pos if str(r.get("_route_group", "")).startswith("fix2:") for ex in r["turns"][0]["tool_exchanges"]}, [ex["tool_calls"] for r in pos for ex in r["turns"][0]["tool_exchanges"] if ex["tool_calls"][0]["name"] == "calculator"], [r["turns"][0]["tool_exchanges"][0]["tool_calls"] for r in pos if r["turns"][0]["tool_exchanges"][0]["tool_calls"][0]["name"] == "calculator"]
        single_exprs, all_exprs, all_users = [str(c["arguments"]["expr"]) for r in pos if len(r["turns"][0]["tool_exchanges"]) == 1 for c in r["turns"][0]["tool_exchanges"][0]["tool_calls"] if c["name"] == "calculator"], {str(c["arguments"]["expr"]) for r in pos for ex in r["turns"][0]["tool_exchanges"] for c in ex["tool_calls"] if c["name"] == "calculator"}, {str(r["turns"][0]["user"]).strip().lower() for r in pos + neg}
        form_cnts = [sum(bool(rx.match(e)) for e in single_exprs) for rx in ARITH_RES]
        assert {("calculator", "lookup_fixture"), ("lookup_fixture", "calculator")} <= fix2_ord and sum(len(cs) >= 2 for cs in c1_calc) / len(c1_calc) < 0.10 and sum(len(cs) >= 2 for cs in c1_first) / len(c1_first) < 0.10 and sum(form_cnts) == len(single_exprs) and all(0.15 <= c / len(single_exprs) <= 0.25 for c in form_cnts) and len(neg) >= 3500 and all(adapt_sft_row.TRIGGER_RE.search(str(r["turns"][0]["user"])) is None for r in neg) and all_users.isdisjoint(ho_norm) and all(p not in u for u in all_users for p in ho_norm) and all_exprs.isdisjoint(set(HELD_OUT_EXPRS)) and all(e not in u for u in all_users for e in HELD_OUT_EXPRS)
        cat, _ = json.loads((Path(__file__).resolve().parents[1] / "configs" / "curation_sources.json").read_text(encoding="utf-8")), (m_dir := tmp / "mock").mkdir()
        [pq.write_table(pa.Table.from_pylist([{"text": f"doc {i}"}]), m_dir / f"part_{i}.parquet") for i in range(3)]
        (loc_p := tmp / "cat.json").write_text(json.dumps({**cat, "pools": {k: {**v, "spec": str(m_dir / "part_*.parquet")} for k, v in cat["pools"].items()}}), encoding="utf-8")
        assert "Flan-Coqa (T)" in next(s for s in cat["domains"]["sft_general_qa"]["en_id"] if s.get("pool") == "aya_collection_id_train")["exclude_dataset_names"] and all(s.get("pool") != "smoltalk2_openthoughts3_no_think_qa" for subs in cat["domains"]["sft_general_qa"].values() for s in subs) and all(any(s.get("pool") == "smoltalk2_openthoughts3_think" for s in cat["domains"][d]["default"]) for d in ("sft_coding_swe", "sft_math_stem")) and all(build_curation_plan.build_curation_plan("tiny", lang=lg, stages="all", catalog_path=loc_p)["lang"] == lg for lg in ("en_id", "en_code"))
    with tempfile.TemporaryDirectory(prefix="fire_sft_loop_", ignore_cleanup_errors=True) as td:
        check_packet_h(p := Path(td)), check_packet_i_stream(p), check_packet_i_sft(p)
    print("SFT_CURATION_AND_LOOP_FIXES_OK")
if __name__ == "__main__":
    test_sft_curation_and_loop_fixes()

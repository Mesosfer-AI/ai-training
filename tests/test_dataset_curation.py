"""Verify offline dataset curation, retries, tool-trace SFT round-trip, decontamination, and crash-safety."""

from __future__ import annotations
import hashlib, json, math, re, tempfile, types, unicodedata, urllib.error, pyarrow as pa, pyarrow.parquet as pq
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch
from ai_training.data import adapt_sft_row, adapt_tool_trace_row, build_curation_plan, commit_curation_state, encode_sft_conversation, filter_clean_text, iter_once_parquet_rows, iter_prose_candidates, iter_tool_sft_records, load_curation_state, make_dedup_filter, normalize_sft_record, normalize_tool_schema, run_dataset_curation, sample_stage1_bpe_corpus, stream_split_parquet, write_localized_mixes
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer

def test_dataset_curation() -> None:
    def expect_err(exc_cls: type[Exception], fn: Callable[[], object]) -> None:
        try:
            fn()
        except exc_cls:
            return
        raise AssertionError(f"Expected {exc_cls.__name__}")
    wr = lambda p, rows: pq.write_table(pa.Table.from_pylist(rows), p)
    def check_dedup_and_filter() -> None:
        seen, buf, fpr, k = make_dedup_filter.make_dedup_filter(500)
        d1, d2 = hashlib.blake2b(b"doc1", digest_size=16).digest(), hashlib.blake2b(b"doc2", digest_size=16).digest()
        assert len(buf) >= 8192 and (len(buf) & (len(buf) - 1)) == 0 and 0.0 <= fpr < 1.0 and 2 <= k <= 7 and len(make_dedup_filter.make_dedup_filter(100_000, max_bytes=20_000)[1]) == 16384 and (not seen(d1)) and seen(d1) and (not seen(d2)) and seen(d2)
        expect_err(ValueError, lambda: make_dedup_filter.make_dedup_filter(100, max_bytes=4096))
        good, fct, dup = "Deterministic curation cleans diverse prose records for language model training across multiple domains.", filter_clean_text.filter_clean_text, "\n".join(["alpha01", "bravo02", "charlie03", "delta04", "echo05", "foxtrot06", "alpha01", "delta04", "bravo02", "foxtrot06", "charlie03", "echo05"])
        assert fct(good, min_chars=50, url="https://en.wikipedia.org/wiki/AI", exclude_url="wikipedia.org") is None and fct(good, min_chars=50, url="https://example.org/ai", exclude_url="wikipedia.org") == good
        assert fct("a" * 1050, min_chars=50) is None and fct(("alpha beta gamma delta " * 20).strip(), min_chars=50) is None and fct(dup, min_chars=50, is_code=False) is None and fct(dup, min_chars=50, is_code=True) == dup
    def check_parquet_retry(tmp: Path) -> None:
        rg_path, sch = tmp / "rg.parquet", pa.schema([("id", pa.int64()), ("text", pa.string())])
        with pq.ParquetWriter(rg_path, sch) as w:
            [w.write_table(pa.Table.from_pylist([{"id": i, "text": f"r{i}"} for i in range(b, b + 3)], schema=sch)) for b in (0, 3)]
        real_pf, st, faults, itr, c404 = pq.ParquetFile, {"opens": 0, "closes": 0}, {0: (2, urllib.error.HTTPError("http://t", 503, "busy", None, None)), 1: (1, OSError("reset"))}, iter_once_parquet_rows.iter_once_parquet_rows, []
        def proxy_pf(p: Any, filesystem: object | None = None) -> Any:
            st["opens"], pf = st["opens"] + 1, real_pf(p, filesystem=filesystem)
            def iter_b(batch_size: int = 2048, row_groups: list[int] | None = None, columns: list[str] | None = None) -> Any:
                rg, batch = (row_groups[0] if row_groups else 0), next(pf.iter_batches(batch_size=batch_size, row_groups=row_groups, columns=columns))
                if rg in faults:
                    n, exc = faults.pop(rg)
                    yield batch.slice(0, n)
                    raise exc
                yield batch
            return types.SimpleNamespace(schema_arrow=pf.schema_arrow, num_row_groups=pf.num_row_groups, iter_batches=iter_b, close=lambda: (st.__setitem__("closes", st["closes"] + 1), pf.close()))
        with patch("ai_training.data.iter_once_parquet_rows.pq.ParquetFile", side_effect=proxy_pf):
            rows = list(itr([str(rg_path)], required_cols=("id", "text"), max_retries=3, retry_base_sec=0.0))
        expect_err(ValueError, lambda: list(itr([str(rg_path)], required_cols=("missing",), max_retries=3, retry_base_sec=0.0)))
        with patch("ai_training.data.iter_once_parquet_rows.pq.ParquetFile", side_effect=lambda *_a, **_kw: (c404.append(1), (_ for _ in ()).throw(urllib.error.HTTPError("http://t", 404, "missing", None, None)))):
            expect_err(urllib.error.HTTPError, lambda: list(itr([str(rg_path)], required_cols=("id",), max_retries=3, retry_base_sec=0.0)))
        assert [r["id"] for r in rows] == [0, 1, 2, 3, 4, 5] and st["opens"] == 3 and st["closes"] == 3 and len(c404) == 1
    def check_tool_trace_and_sft(tmp: Path) -> Any:
        xml_py = "<tools>\n[{'type': 'function', 'function': {'name': 'lookup', 'parameters': {'type': 'object', 'properties': {'q': {'type': 'str'}}, 'required': ['q']}}}]\n</tools>"
        xml_nd = '{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"str"}},"required":["q"]}}}\n{"type":"function","function":{"name":"final_answer","parameters":{"type":"object","properties":{"answer":{"type":"str"}},"required":["answer"]}}}'
        tr_row = {"chat_template_kwargs": {"enable_thinking": False, "xml_tools": [xml_nd]}, "messages": [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "What year?"}, {"role": "assistant", "content": "<think>hidden</think><tool_call>{'name': 'lookup', 'arguments': {'q': 'year'}}</tool_call>"}, {"role": "tool", "content": '<tool_response>{"year": 1960}</tool_response>'}, {"role": "assistant", "content": "<tool_call>{'name': 'final_answer', 'arguments': {'answer': '1960'}}</tool_call>"}]}
        rec, py_row = adapt_tool_trace_row.adapt_tool_trace_row(tr_row), (lambda val: {"messages": [{"role": "system", "content": xml_py}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "lookup", "arguments": {"q": val}}}]}, {"role": "tool", "content": "1"}, {"role": "assistant", "content": "done"}]})
        assert normalize_tool_schema.normalize_tool_schema(xml_py) == [{"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}] and rec is not None and rec["mode"] == "no_think" and rec["turns"][0]["reply"] == "1960" and rec["turns"][0]["tool_exchanges"][0]["think"] == "" and [t["name"] for t in rec["tools"]] == ["lookup"]
        adapted = adapt_sft_row.adapt_sft_row(tr_row, {"format": "tool_trace", "min_reply_chars": 1})
        assert adapt_tool_trace_row.adapt_tool_trace_row(py_row("ok")) is not None and adapt_tool_trace_row.adapt_tool_trace_row(py_row(float("nan"))) is None and adapted is not None and adapt_sft_row.adapt_sft_row(tr_row, {"format": "tool_trace", "min_reply_chars": 10}) is None
        (c := tmp / "tok_corpus.txt").write_text("Use tools lookup year 1960 answer explain hash tables map keys to buckets.\n" * 8, encoding="utf-8")
        tok, flat = train_bpe_tokenizer([str(c)], str(tmp / "tok.json"), vocab_size=512), adapted["row"]
        norm, enc = normalize_sft_record.normalize_sft_record(flat), encode_sft_conversation.encode_sft_conversation(flat, tok, max_seq_len=512)
        assert set(flat) == {"mode", "system", "tools", "turns", "max_think_tokens"} and isinstance(flat["tools"], str) and isinstance(norm["tools"], list) and isinstance(norm["turns"], list) and enc is not None and len(enc[0]) % 32 == 0 and any(t != -100 for t in enc[1])
        return tok
    def check_contamination(tmp: Path) -> None:
        cat = json.loads((Path(__file__).resolve().parents[1] / "configs" / "curation_sources.json").read_text(encoding="utf-8"))
        assert all(not any(b in str(p["spec"]).lower() for b in ("test", "validation", "eval", "mceval")) for p in cat["pools"].values()) and all(math.isclose(sum(float(s["weight"]) for s in subs), 1.0, abs_tol=1e-9) for dom in cat["domains"].values() for subs in dom.values())
        (c_dir := tmp / "clean").mkdir()
        local_cat = {**cat, "pools": {k: {**v, "spec": str(c_dir / "part_*.parquet")} for k, v in cat["pools"].items()}}
        [wr(c_dir / f"part_{i}.parquet", [{"text": f"Clean document {i}."}]) for i in range(2)] and None
        (ok_cat := tmp / "ok_cat.json").write_text(json.dumps(local_cat), encoding="utf-8")
        assert build_curation_plan.build_curation_plan("tiny", lang="en_code", stages="pretrain", catalog_path=ok_cat)["scale"] == "tiny"
        for rel in ("test.parquet", "test_000.parquet", "test-000.parquet", "bench.parquet", "validation/s0.parquet", "mceval_0.parquet"):
            (bp := tmp / "bad" / rel).parent.mkdir(parents=True, exist_ok=True)
            wr(bp, [{"text": "x"}])
            (bc_p := tmp / "bad_cat.json").write_text(json.dumps({**local_cat, "pools": {**local_cat["pools"], "finemath_3plus": {**local_cat["pools"]["finemath_3plus"], "spec": str(bp)}}}), encoding="utf-8")
            expect_err(ValueError, lambda p=bc_p: build_curation_plan.build_curation_plan("tiny", lang="en_code", stages="pretrain", catalog_path=p))
        pair, pos, neg = {"inputs": "Explain sorting.", "targets": "Merge sort divides arrays recursively and merges sorted halves reliably."}, list(iter_tool_sft_records.iter_tool_sft_records("positive", seed=42)), list(iter_tool_sft_records.iter_tool_sft_records("negative", seed=42))
        exprs = [str(c["arguments"]["expr"]) for r in pos for t in r["turns"] for ex in t["tool_exchanges"] for c in ex["tool_calls"] if c["name"] == "calculator"]
        assert adapt_sft_row.adapt_sft_row(pair, {"format": "pair", "min_reply_chars": 16}) is not None and adapt_sft_row.adapt_sft_row({**pair, "split": "test"}, {"format": "pair", "min_reply_chars": 16}) is None and adapt_sft_row.adapt_sft_row({**pair, "dataset_name": "PIQA (T)"}, {"format": "pair", "min_reply_chars": 16, "exclude_dataset_names": ["PIQA (T)"]}) is None
        assert pos and exprs and all(2 <= int(n) <= 99 for e in exprs for n in re.findall(r"\d+", e)) and neg and all(not t["tool_exchanges"] and not adapt_sft_row.TRIGGER_RE.search(str(t["user"])) for r in neg for t in r["turns"])
    def check_e2e_curation(tmp: Path, tok: Any) -> None:
        dd, sd = tmp / "curated", tmp / "curated/.curation_state"
        (rd := tmp / "raw").mkdir()
        fp, pre_spec = {"scale": "tiny", "lang": "en_code", "budget_ratio": 0.01, "catalog_sha256": "a" * 64}, (("pretrain_web", "web", False), ("pretrain_code", "code", True), ("pretrain_math", "math", False), ("pretrain_textbooks_wiki_qa", "textbooks_wiki_qa", False))
        pre_dirs, (seen_p, buf_p, _, k) = {d: (dd / "pretrain" / s, dd / "val/pretrain" / s) for d, s, _ in pre_spec}, make_dedup_filter.make_dedup_filter(1024)
        nb, done_p, pre_tr, pre_va = len(buf_p), set(), set(), set()
        load_st = lambda stg, dirs, **kw: load_curation_state.load_curation_state(sd, stg, expected_n_bytes=nb, expected_k=k, fingerprint=fp, domain_dirs=dirs, **kw)
        def run_dom(stg: str, dom: str, fac: Callable[[int], Any], dirs: tuple[Path, Path], seen: Any, buf: bytearray, done: set[str], col: str, tc: int, vc: int, sch: pa.Schema) -> tuple[dict[str, object], set[Any], set[Any]]:
            st = stream_split_parquet.stream_split_parquet([fac], [1.0], seen_or_add=seen, train_dir=dirs[0], val_dir=dirs[1], train_target_chars=tc, val_target_chars=vc, max_epochs=1.0, out_schema=sch, seed=42)
            commit_curation_state.commit_curation_state(sd, stg, dom, dirs[0], st, buf, done, n_bytes=nb, k=k, fingerprint=fp)
            done.add(dom)
            tr_v, va_v = ({r[col] for f in sorted(d.glob("*.parquet")) for r in pq.read_table(f).to_pylist()} for d in dirs)
            assert tr_v and va_v and tr_v.isdisjoint(va_v)
            return st, tr_v, va_v
        for dom, slug, is_c in pre_spec:
            wr(src := rd / f"{slug}.parquet", [{"text": f"Domain {slug} sample {i} explains modular systems, compilers, algorithms, graphs, and algebra item_{slug}_{i}."} for i in range(160)])
            _, tr_t, va_t = run_dom("pretrain", dom, lambda ep, p=str(src), ic=is_c: iter_prose_candidates.iter_prose_candidates([p], min_chars=50, is_code=ic, epoch=ep), pre_dirs[dom], seen_p, buf_p, done_p, "text", 4000, 400, run_dataset_curation.PROSE_SCHEMA)
            pre_tr, pre_va = pre_tr | tr_t, pre_va | va_t
        orig_comp = (comp_p := pre_dirs["pretrain_web"][0] / "_COMPLETE.json").read_text(encoding="utf-8")
        for act in (lambda: comp_p.write_text("{corrupt", encoding="utf-8"), comp_p.unlink):
            act()
            expect_err(ValueError, lambda: load_st("pretrain", pre_dirs))
        comp_p.write_text(orig_comp, encoding="utf-8")
        wr(mid_src := rd / "mid.parquet", [{"text": t} for t in sorted(pre_tr)[:40]] + [{"text": f"Midtrain annealing document {i} covers long-context proofs, distributed systems, and kernels mid_{i}."} for i in range(160)])
        seen_m, mid_buf, _, _ = make_dedup_filter.make_dedup_filter(1024, init_buf=load_st("midtrain", mid_dirs := {"midtrain_web": (dd / "midtrain/web", dd / "val/midtrain/web")}, planned_pretrain_domains=done_p)[0])
        m_st, m_tr, m_va = run_dom("midtrain", "midtrain_web", lambda ep: iter_prose_candidates.iter_prose_candidates([str(mid_src)], min_chars=50, epoch=ep), mid_dirs["midtrain_web"], seen_m, mid_buf, set(), "text", 4000, 400, run_dataset_curation.PROSE_SCHEMA)
        ow_buf, ow_done = load_st("midtrain", mid_dirs, overwrite=True, planned_pretrain_domains=done_p)
        assert load_st("pretrain", pre_dirs)[1] == done_p and int(m_st["dup_dropped"]) > 0 and (m_tr | m_va).isdisjoint(pre_tr | pre_va) and ow_buf is not None and not ow_done and make_dedup_filter.make_dedup_filter(1024, init_buf=bytearray(ow_buf))[0](hashlib.blake2b(unicodedata.normalize("NFKC", next(iter(pre_tr))).encode("utf-8"), digest_size=16).digest())
        wr(sft_src := rd / "sft.parquet", [{"inputs": f"Question {i} about algorithms?", "targets": f"Answer {i} explains sorting, trees, hashing, graphs, and invariant checks cleanly."} for i in range(160)])
        (seen_s, buf_s, _, _), s_dirs = make_dedup_filter.make_dedup_filter(1024), (dd / "sft/general_qa", dd / "val/sft/general_qa")
        run_dom("sft", "sft_general_qa", lambda ep: (a for r in iter_once_parquet_rows.iter_once_parquet_rows([str(sft_src)], required_cols=("inputs", "targets")) if (a := adapt_sft_row.adapt_sft_row(r, {"format": "pair", "min_reply_chars": 16}, epoch=ep)) is not None), s_dirs, seen_s, buf_s, set(), "turns", 3000, 300, run_dataset_curation.SFT_SCHEMA)
        sample_stage1_bpe_corpus.sample_stage1_bpe_corpus(dd, Path(write_localized_mixes.write_localized_mixes(dd, lang="en_code")["pretrain_en_code"]), bpe_p := dd / "bpe_train_sample.txt", max_chars=200_000, seed=42)
        assert (bpe_lines := [ln for ln in bpe_p.read_text(encoding="utf-8").splitlines() if ln.strip()]) and set(bpe_lines) <= pre_tr and set(bpe_lines).isdisjoint(pre_va) and encode_sft_conversation.encode_sft_conversation(pq.read_table(next(s_dirs[0].glob("*.parquet"))).to_pylist()[0], tok, 512) is not None
        expect_err(ValueError, lambda: run_dataset_curation.run_dataset_curation("tiny", stages="sft", tokenizer_out=tmp / "bad_tok.json"))
    check_dedup_and_filter()
    with tempfile.TemporaryDirectory(prefix="fire_curate_", ignore_cleanup_errors=True) as td:
        check_parquet_retry(p := Path(td)), check_contamination(p), check_e2e_curation(p, check_tool_trace_and_sft(p))
    print("DATASET_CURATION_OK")
if __name__ == "__main__":
    test_dataset_curation()

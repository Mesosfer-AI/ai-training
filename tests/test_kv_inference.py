"""Verify linear KV-cache parity, overflow guard, token 13 ingestion, and rollback."""

from __future__ import annotations

import tempfile
from pathlib import Path

import fire

from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.inference.allocate_kv_cache import allocate_kv_cache
from ai_training.inference.decode_next_token import decode_next_token
from ai_training.inference.generate_turn import generate_turn
from ai_training.model.llm_model import FireLLM
from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer


def test_kv_inference() -> None:
    def make_scripted(base: FireLLM, script: list[int]) -> object:
        class _Scripted:
            def __init__(self) -> None:
                self.cfg = base.cfg
                self.step = 0
                self.seen_inputs: list[list[int]] = []

            def __call__(
                self, input_ids: fire.Tensor, act_dtype: str = "f32", cache: object = None, return_last_logits: bool = True
            ) -> tuple[fire.Tensor, dict[int, fire.Tensor]]:
                seq = [int(v) for v in input_ids.reshape(-1).tolist()]
                self.seen_inputs.append(seq)
                real_logits, loads = base(input_ids, act_dtype=act_dtype, cache=cache, return_last_logits=return_last_logits)
                target = script[min(self.step, len(script) - 1)]
                if seq != [13]:
                    self.step += 1
                vals = [-10.0] * int(real_logits.shape[-1])
                vals[target] = 10.0
                return fire.tensor([[vals]], dtype="f32", device=str(real_logits.device)), loads

        return _Scripted()

    tmp_dir = Path(tempfile.mkdtemp())
    corpus = tmp_dir / "corpus.txt"
    corpus.write_text("hello world calculator 6*7 jakarta weather\n", encoding="utf-8")
    tok = train_bpe_tokenizer([str(corpus)], str(tmp_dir / "tok.json"), vocab_size=512)

    for variant in ("smoke-dense", "smoke-moe"):
        cfg = get_smoke_preset(variant)
        model = FireLLM(cfg, device="cpu")
        cache = allocate_kv_cache(cfg, max_seq_len=32, device="cpu", dtype="f32", batch_size=1)
        assert len(cache.k_caches) == cfg.n_layers and int(cache.cache_seqlens.item()) == 0
        seq = [1, 8, 64, 65, 66, 67, 68]
        with fire.no_grad():
            full_logits, _ = model(fire.tensor([seq], dtype="i32"), act_dtype="f32", return_last_logits=True)
        last_logits = decode_next_token(model, seq[:4], cache, "f32", "cpu")
        assert last_logits is not None and int(cache.cache_seqlens.item()) == 4
        for tok_id in seq[4:]:
            last_logits = decode_next_token(model, [tok_id], cache, "f32", "cpu")
            assert last_logits is not None
        diff = float((full_logits.reshape(-1) - last_logits).abs().max().item())
        assert diff < 1e-4, f"{variant} KV parity diff {diff} >= 1e-4"
        assert int(cache.cache_seqlens.item()) == len(seq)

    cfg = get_smoke_preset("smoke-dense")
    base_model = FireLLM(cfg, device="cpu")
    try:
        allocate_kv_cache(cfg, max_seq_len=16, device="cpu", dtype="f32", batch_size=2)
        raise AssertionError("batch_size=2 must raise ValueError")
    except ValueError:
        pass

    small_cache = allocate_kv_cache(cfg, max_seq_len=5, device="cpu", dtype="f32")
    assert decode_next_token(base_model, [1, 2, 3, 4], small_cache, "f32", "cpu") is not None
    assert decode_next_token(base_model, [5, 6], small_cache, "f32", "cpu") is None
    assert int(small_cache.cache_seqlens.item()) == 4

    prefill_nt = [1, 8, 64, 9, 10, 65, 11, 12, 16, 17]
    cache_tool = allocate_kv_cache(cfg, max_seq_len=32, device="cpu", dtype="f32")
    scripted_tool = make_scripted(base_model, [24, 64, 65, 25, 13])
    turn_tool = generate_turn(scripted_tool, tok, cache_tool, prefill_nt, "f32", "cpu", tools_enabled=True, no_think=True)
    assert turn_tool["stop_reason"] == "tool_turn" and turn_tool["state"] == "AFTER_TOOL_END"
    assert turn_tool["rolled_back"] is False and turn_tool["tokens"] == [24, 64, 65, 25, 13]
    assert int(cache_tool.cache_seqlens.item()) == len(prefill_nt) + 5 and scripted_tool.seen_inputs[-1] == [13]

    prefill_th = [1, 8, 64, 9, 10, 65, 11, 12, 16]
    cache_th = allocate_kv_cache(cfg, max_seq_len=32, device="cpu", dtype="f32")
    turn_th = generate_turn(make_scripted(base_model, [64, 65, 66, 67]), tok, cache_th, prefill_th, "f32", "cpu", False, False, max_new_tokens=3)
    assert turn_th["rolled_back"] is True and turn_th["state"] == "IN_THINK"
    assert int(cache_th.cache_seqlens.item()) == len(prefill_th) - 1

    think_seq = [64, 65, 17]
    cache_pt = allocate_kv_cache(cfg, max_seq_len=32, device="cpu", dtype="f32")
    turn_pt = generate_turn(
        make_scripted(base_model, [*think_seq, 24, 66, 67]), tok, cache_pt, prefill_th, "f32", "cpu", True, False, max_new_tokens=5
    )
    assert turn_pt["rolled_back"] is True and turn_pt["state"] == "IN_TOOL"
    assert int(cache_pt.cache_seqlens.item()) == len(prefill_th) + len(think_seq)

    cache_it = allocate_kv_cache(cfg, max_seq_len=32, device="cpu", dtype="f32")
    turn_it = generate_turn(make_scripted(base_model, [24, 64, 65, 66]), tok, cache_it, prefill_nt, "f32", "cpu", True, True, max_new_tokens=3)
    assert turn_it["rolled_back"] is True and turn_it["state"] == "IN_TOOL" and int(cache_it.cache_seqlens.item()) == len(prefill_nt)

    cache_ae = allocate_kv_cache(cfg, max_seq_len=32, device="cpu", dtype="f32")
    turn_ae = generate_turn(make_scripted(base_model, [24, 64, 25]), tok, cache_ae, prefill_nt, "f32", "cpu", True, True, max_new_tokens=3)
    assert turn_ae["rolled_back"] is True and turn_ae["state"] == "AFTER_TOOL_END" and int(cache_ae.cache_seqlens.item()) == len(prefill_nt)

    cache_o13 = allocate_kv_cache(cfg, max_seq_len=len(prefill_nt) + 3, device="cpu", dtype="f32")
    turn_o13 = generate_turn(make_scripted(base_model, [24, 64, 25, 13]), tok, cache_o13, prefill_nt, "f32", "cpu", True, True, max_new_tokens=8)
    assert turn_o13["rolled_back"] is True and turn_o13["stop_reason"] == "max_seq_len"
    assert int(cache_o13.cache_seqlens.item()) == len(prefill_nt)

    print("TEST_KV_INFERENCE_PASS")


if __name__ == "__main__":
    test_kv_inference()

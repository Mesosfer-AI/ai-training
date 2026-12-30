"""Verify zero-byte meta-device scaling, parameter counts, and MoE offs across all presets."""

from __future__ import annotations

import fire

from ai_training.configs.get_scale_preset import get_scale_preset
from ai_training.configs.get_smoke_preset import get_smoke_preset
from ai_training.model.build_rope_cache import build_rope_cache
from ai_training.model.compute_param_counts import compute_param_counts
from ai_training.model.compute_token_loss import compute_token_loss
from ai_training.model.llm_model import FireLLM

EXPECTED_COUNTS: dict[str, tuple[int, int]] = {
    "tiny": (19_927_296, 19_927_296),
    "1b": (1_005_275_136, 1_005_275_136),
    "3b": (3_022_138_368, 3_022_138_368),
    "7b": (6_916_673_536, 6_916_673_536),
    "14b": (13_891_752_960, 13_891_752_960),
    "1b-moe": (1_156_359_168, 319_595_520),
    "3b-moe": (3_039_634_944, 760_555_008),
    "8b-moe": (8_178_878_464, 1_610_598_400),
    "smoke-dense": (107_328, 107_328),
    "smoke-moe": (119_872, 107_584),
}


def test_meta_scaling() -> None:
    for rope_dtype in ("bf16", "f16", "f32"):
        cos, sin = build_rope_cache(16, 128, 10_000.0, "meta", rope_dtype)
        assert tuple(cos.shape) == (1, 16, 1, 64) and tuple(sin.shape) == (1, 16, 1, 64)
        assert str(cos.dtype) == rope_dtype and str(sin.dtype) == rope_dtype

    configs = [get_scale_preset(s) for s in ("tiny", "1b", "3b", "7b", "14b", "1b-moe", "3b-moe", "8b-moe")]
    configs.extend([get_smoke_preset("smoke-dense"), get_smoke_preset("smoke-moe")])

    for cfg in configs:
        total_params, active_params = compute_param_counts(cfg)
        assert (total_params, active_params) == EXPECTED_COUNTS[cfg.name], (cfg.name, total_params, active_params)

        model = FireLLM(cfg, device="meta")
        named_params = dict(model.named_parameters())
        actual_params = sum(int(p.numel()) for p in named_params.values())
        assert actual_params == total_params, (cfg.name, actual_params, total_params)
        assert isinstance(model.tok_emb, fire.nn.Embedding) and "tok_emb.weight" in named_params
        assert all(p.requires_grad for p in named_params.values()), cfg.name
        assert hasattr(model, "lm_head") == (not cfg.tie_word_embeddings), cfg.name
        assert ("lm_head.weight" in named_params) == (not cfg.tie_word_embeddings), cfg.name
        if not cfg.tie_word_embeddings:
            assert isinstance(model.lm_head, fire.nn.Linear), cfg.name

        moe_layers = (cfg.n_layers - min(cfg.first_k_dense_layers, cfg.n_layers)) if cfg.num_routed_experts > 0 else 0
        buffers_before = list(model.named_buffers())
        assert len(buffers_before) == moe_layers, (cfg.name, len(buffers_before), moe_layers)
        assert all(name.endswith(".expert_bias") and str(buf.dtype) == "f32" for name, buf in buffers_before)

        ids = fire.empty((1, 5), dtype="i32", device="meta")
        h_final, load_counts = model(ids, act_dtype="bf16")
        assert tuple(h_final.shape) == (1, 5, cfg.dim) and str(h_final.dtype) == "bf16"
        assert len(load_counts) == moe_layers

        logits, logits_counts = model(ids, act_dtype="bf16", return_last_logits=True)
        assert tuple(logits.shape) == (1, 1, cfg.vocab_size) and str(logits.dtype) == "f32"
        assert len(logits_counts) == moe_layers

        buffers_after = list(model.named_buffers())
        assert len(buffers_after) == moe_layers, (cfg.name, len(buffers_after), moe_layers)
        assert [n for n, _ in buffers_after] == [n for n, _ in buffers_before], cfg.name
        assert all(name.endswith(".expert_bias") and str(buf.dtype) == "f32" for name, buf in buffers_after)

        head_w = model.tok_emb.weight if cfg.tie_word_embeddings else model.lm_head.weight
        targets = fire.empty((1, 5), dtype="i32", device="meta")
        loss = compute_token_loss(h_final, head_w, targets)
        assert tuple(loss.shape) == () and str(loss.dtype) == "f32"

    for scale in ("1b", "1b-moe", "8b-moe"):
        cfg = get_scale_preset(scale)
        model = FireLLM(cfg, device="meta")
        moe_layers = (cfg.n_layers - min(cfg.first_k_dense_layers, cfg.n_layers)) if cfg.num_routed_experts > 0 else 0
        ids = fire.empty((1, 5), dtype="i32", device="meta")
        nonpad = fire.ones((1, 5), dtype="f32", device="meta")
        for act_dtype in ("f32", "f16"):
            h_out, counts_out = model(ids, act_dtype=act_dtype, nonpad_mask=nonpad)
            assert tuple(h_out.shape) == (1, 5, cfg.dim) and str(h_out.dtype) == act_dtype
            assert len(counts_out) == moe_layers
            assert all(tuple(c.shape) == (cfg.num_routed_experts,) for c in counts_out.values())
            logits_out, _ = model(ids, act_dtype=act_dtype, return_last_logits=True)
            assert tuple(logits_out.shape) == (1, 1, cfg.vocab_size) and str(logits_out.dtype) == "f32"
            buffers_post = list(model.named_buffers())
            assert len(buffers_post) == moe_layers
            assert all(name.endswith(".expert_bias") and str(buf.dtype) == "f32" for name, buf in buffers_post)

    smoke_moe_cfg = get_smoke_preset("smoke-moe")
    smoke_moe = FireLLM(smoke_moe_cfg, device="cpu")
    cpu_bufs_before = list(smoke_moe.named_buffers())
    assert len(cpu_bufs_before) == 1 and cpu_bufs_before[0][0].endswith(".expert_bias")
    smoke_moe(fire.tensor([[1, 2, 3, 4]], dtype="i32", device="cpu"), act_dtype="f32")
    assert smoke_moe.layers[-1].ffn._tri_prefix is not None
    assert smoke_moe.layers[-1].ffn._expert_ids is not None
    assert len(smoke_moe._rope_cache) > 0
    cpu_bufs_after = list(smoke_moe.named_buffers())
    assert [n for n, _ in cpu_bufs_after] == [n for n, _ in cpu_bufs_before]
    assert all(name.endswith(".expert_bias") and str(buf.dtype) == "f32" for name, buf in cpu_bufs_after)

    print("META_SCALING_OK")


if __name__ == "__main__":
    test_meta_scaling()

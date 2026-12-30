"""Unified Dense and 3D Fine-Grained MoE FireLLM backbone with on-demand RoPE caching."""

from __future__ import annotations

import fire
import fire.nn.functional as F
from fire.utils.checkpoint import checkpoint

from ai_training.model.build_rope_cache import build_rope_cache
from ai_training.model.transformer_block import TransformerBlock
from ai_training.types.kv_cache_state import KVCacheState
from ai_training.types.model_config import ModelConfig


class FireLLM(fire.nn.Module):
    def __init__(self, cfg: ModelConfig, device: str = "cpu") -> None:
        super().__init__()
        self.cfg = cfg
        emb_t = (
            fire.empty((cfg.vocab_size, cfg.dim), dtype="f32", device="meta")
            if device == "meta"
            else fire.randn((cfg.vocab_size, cfg.dim), dtype="f32", device=device) * 0.02
        )
        self.tok_emb = fire.nn.Embedding.from_weight(fire.nn.Parameter(emb_t))
        self.layers = fire.nn.ModuleList(
            [TransformerBlock(cfg, i, device=device) for i in range(cfg.n_layers)]
        )
        self.final_norm_gamma = fire.nn.Parameter(fire.ones((cfg.dim,), dtype="f32", device=device))
        if not cfg.tie_word_embeddings:
            head_t = (
                fire.empty((cfg.vocab_size, cfg.dim), dtype="f32", device="meta")
                if device == "meta"
                else fire.randn((cfg.vocab_size, cfg.dim), dtype="f32", device=device) * 0.02
            )
            self.lm_head = fire.nn.Linear.from_tensors(fire.nn.Parameter(head_t))
        self._rope_cache: dict[tuple[str, str, bool], tuple[fire.Tensor, fire.Tensor]] = {}

    def _get_rope(
        self,
        seq_len: int,
        is_global: bool,
        device: str,
        dtype: str,
        has_cache: bool,
    ) -> tuple[fire.Tensor, fire.Tensor]:
        key = (device, dtype, is_global)
        cached = self._rope_cache.get(key)
        if cached is None or int(cached[0].shape[1]) < seq_len:
            theta = self.cfg.rope_theta_global if is_global else self.cfg.rope_theta_local
            cached = build_rope_cache(seq_len, self.cfg.head_dim, theta, device, dtype)
            self._rope_cache[key] = cached
        cos, sin = cached
        if has_cache or int(cos.shape[1]) == seq_len:
            return (cos, sin)
        return (cos.narrow(1, 0, seq_len), sin.narrow(1, 0, seq_len))

    def forward(
        self,
        input_ids: fire.Tensor,
        act_dtype: str = "f32",
        cache: KVCacheState | None = None,
        nonpad_mask: fire.Tensor | None = None,
        grad_checkpointing: bool = False,
        return_last_logits: bool = False,
    ) -> tuple[fire.Tensor, dict[int, fire.Tensor]]:
        emb_w = self.tok_emb.weight
        if emb_w.dtype == "f32" and act_dtype != "f32":
            x = F.embedding_cast(input_ids, emb_w, out_dtype=act_dtype)
        else:
            x = F.embedding(emb_w, input_ids)

        dev = str(x.device)
        target_len = cache.max_seq_len if cache is not None else int(input_ids.shape[1])
        use_ckpt = grad_checkpointing and cache is None
        load_counts_by_layer: dict[int, fire.Tensor] = {}

        for layer in self.layers:
            cos, sin = self._get_rope(target_len, layer.attn.is_global, dev, act_dtype, cache is not None)
            if use_ckpt:
                x, load_counts = checkpoint(
                    layer, x, cos, sin, act_dtype, None, nonpad_mask, preserve_rng_state=False
                )
            else:
                x, load_counts = layer(x, cos, sin, act_dtype, cache=cache, nonpad_mask=nonpad_mask)
            if load_counts is not None:
                load_counts = load_counts.detach()
                load_counts_by_layer[layer.layer_idx] = load_counts

        fg = self.final_norm_gamma if self.final_norm_gamma.dtype == act_dtype else self.final_norm_gamma.to(dtype=act_dtype)
        h_final = F.rms_norm(x, fg, eps=self.cfg.rms_norm_eps)
        if not return_last_logits:
            return (h_final, load_counts_by_layer)

        last_h = h_final[:, -1:, :]
        head_w = self.tok_emb.weight if self.cfg.tie_word_embeddings else self.lm_head.weight
        if head_w.dtype == "f32" and act_dtype != "f32":
            logits = F.linear_fp32_grad(last_h, head_w, fp32_out=True)
        else:
            logits = F.linear(last_h, head_w).to(dtype="f32")
        return (logits, load_counts_by_layer)

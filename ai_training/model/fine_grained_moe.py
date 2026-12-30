"""Zero-host-fallback 3D Fine-Grained MoE FFN with shared SwiGLU and F.grouped_mm."""

from __future__ import annotations

import math

import fire
import fire.nn.functional as F

from ai_training.types.model_config import ModelConfig


class FineGrainedMoE(fire.nn.Module):
    def __init__(self, cfg: ModelConfig, device: str = "cpu") -> None:
        super().__init__()
        self.num_routed = cfg.num_routed_experts
        self.num_shared = cfg.num_shared_experts
        self.top_k = cfg.top_k
        self.d_moe = cfg.d_moe
        self.dim = cfg.dim
        d_shared = cfg.num_shared_experts * cfg.d_moe
        std = 0.02
        down_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)

        self.w_router = self._make_param((cfg.num_routed_experts, cfg.dim), std, device)
        self.shared_w_gate_up = self._make_param((2 * d_shared, cfg.dim), std, device)
        self.shared_w_down = self._make_param((cfg.dim, d_shared), down_std, device)
        self.w_gate_up = self._make_param((cfg.num_routed_experts, cfg.dim, 2 * cfg.d_moe), std, device)
        self.w_down = self._make_param((cfg.num_routed_experts, cfg.d_moe, cfg.dim), down_std, device)
        self.register_buffer("expert_bias", fire.zeros((cfg.num_routed_experts,), dtype="f32", device=device))

        self._tri_prefix: fire.Tensor | None = None
        self._tri_device: str | None = None
        self._expert_ids: fire.Tensor | None = None
        self._expert_ids_key: tuple[str, str] | None = None

    def _make_param(self, shape: tuple[int, ...], std: float, device: str) -> fire.nn.Parameter:
        if device == "meta":
            return fire.nn.Parameter(fire.empty(shape, dtype="f32", device=device))
        return fire.nn.Parameter(fire.randn(shape, dtype="f32", device=device) * std)

    def _get_tri_prefix(self, device: str) -> fire.Tensor:
        if self._tri_prefix is None or self._tri_device != device:
            with fire.no_grad():
                r = fire.arange(0, self.num_routed, dtype="i32", device=device)
                self._tri_prefix = (r.unsqueeze(1) >= r.unsqueeze(0)).to(dtype="f32")
                self._tri_device = device
        return self._tri_prefix

    def _get_expert_ids(self, device: str, dtype: str) -> fire.Tensor:
        key = (device, dtype)
        if self._expert_ids is None or self._expert_ids_key != key:
            with fire.no_grad():
                self._expert_ids = fire.arange(0, self.num_routed, dtype=dtype, device=device)
                self._expert_ids_key = key
        return self._expert_ids

    def _compute_offs(self, device: str, n_tokens: int, dispatch_counts: fire.Tensor) -> fire.Tensor:
        if device == "meta":
            base, rem = divmod(n_tokens * self.top_k, self.num_routed)
            offs_vals = [(i + 1) * base + min(i + 1, rem) for i in range(self.num_routed)]
            return fire.tensor(offs_vals, dtype="i32", device="meta")
        return (self._get_tri_prefix(device) @ dispatch_counts).to(dtype="i32")

    def _linear(self, x: fire.Tensor, weight: fire.Tensor, act_dtype: str, fp32_out: bool = False) -> fire.Tensor:
        if weight.dtype == "f32" and act_dtype != "f32":
            return F.linear_fp32_grad(x, weight, fp32_out=fp32_out)
        out = F.linear(x, weight)
        return out if (not fp32_out or out.dtype == "f32") else out.to(dtype="f32")

    def forward(
        self,
        x: fire.Tensor,
        act_dtype: str,
        nonpad_mask: fire.Tensor | None = None,
    ) -> tuple[fire.Tensor, fire.Tensor]:
        bsz, seq_len, dim = x.shape
        n_tokens = bsz * seq_len
        dev = str(x.device)
        x_flat = x.reshape(n_tokens, dim)
        scores = F.sigmoid(self._linear(x_flat, self.w_router, act_dtype, fp32_out=True))

        with fire.no_grad():
            _, top_idx = (scores + self.expert_bias).topk(self.top_k, dim=-1)
            flat_experts = top_idx.reshape(-1)
            order = flat_experts.argsort()
            src_tokens = (order.to(dtype="f32") / float(self.top_k)).floor().to(dtype="i32")
            inv_order = order.argsort()
            expert_ids = self._get_expert_ids(dev, str(flat_experts.dtype))
            eq_top = (top_idx.unsqueeze(-1) == expert_ids.reshape(1, 1, self.num_routed)).to(dtype="f32")
            dispatch_counts = (flat_experts.unsqueeze(0) == expert_ids.unsqueeze(1)).to(dtype="f32").sum(dim=1)
            if nonpad_mask is None:
                load_counts = dispatch_counts.detach()
            else:
                mask_f32 = nonpad_mask.reshape(n_tokens, 1, 1).to(dtype="f32")
                load_counts = (eq_top * mask_f32).sum(dim=1).sum(dim=0).detach()
            offs = self._compute_offs(dev, n_tokens, dispatch_counts)

        top_scores = (scores.unsqueeze(1) * eq_top).sum(dim=-1)
        weights = (top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-6)).to(dtype=act_dtype)

        x_perm = F.embedding(x_flat, src_tokens)
        w_gu = self.w_gate_up if self.w_gate_up.dtype == act_dtype else self.w_gate_up.to(dtype=act_dtype)
        w_dn = self.w_down if self.w_down.dtype == act_dtype else self.w_down.to(dtype=act_dtype)
        gate, up = F.grouped_mm(x_perm, w_gu, offs=offs).chunk(2, dim=-1)
        y_perm = F.grouped_mm(F.silu(gate) * up, w_dn, offs=offs)
        y_routed = (
            F.embedding(y_perm, inv_order).reshape(n_tokens, self.top_k, dim) * weights.unsqueeze(-1)
        ).sum(dim=1)

        sh_g, sh_u = self._linear(x_flat, self.shared_w_gate_up, act_dtype).chunk(2, dim=-1)
        y_shared = self._linear(F.silu(sh_g) * sh_u, self.shared_w_down, act_dtype)
        return ((y_routed + y_shared).reshape(bsz, seq_len, dim), load_counts.detach())

# AI Training Framework Design Specification (v4)

**Date:** 2026-12-31
**Status:** Approved v4 (EGM 3/3 PASS and User Approved on 2026-12-31)
**Repository:** `https://github.com/Mesosfer-AI/ai-training`
**Governing Constitution:** `AGENTS.md` (Rules 1-5, zero exceptions)

## 1. Intent, Goals, Non-Goals, and Constraints

### 1.1 Intent and Target Capabilities

This specification defines a modular Python LLM training, data-streaming, and verification framework built exclusively on `fire-ai` (`import fire`). Trained models target three capabilities within one instruction and tool-calling protocol:

1. **General QA and Reasoning**: Direct answers and chain-of-thought reasoning controlled by an explicit system mode header (`mode: think` or `mode: no_think`).
2. **Multi-Turn Tool Use and Function Calling (MCP)**: Structured JSON tool schemas, parallel multi-call turns, sandboxed tool-output ingestion, and irrelevance/refusal calibration.
3. **Software Engineering and Coding**: Fill-in-the-Middle (FIM) code completion, multi-language synthesis, and verified software-engineering trajectories.

### 1.2 Four-Stage Lifecycle and `--scale` Scaling System

One model architecture and checkpoint contract spans all four stages:

1. **Stage 1 (`pretrain`)**: Next-token pretraining over streaming web, code, math, and encyclopedic corpora using Warmup-Stable-Decay (WSD) constant learning rate at `4096` context with pre-shifted BOS-aligned best-fit packing (`T % 32 == 0`).
2. **Stage 2 (`midtrain`)**: High-quality reasoning, code, and long-context annealing (`8192` to `16384` context, `--grad-checkpointing` auto-enabled at `seq_len >= 8192`) starting from `--init-from` (`step = 0`) with `1-2%` linear re-warmup before deterministic `1 - sqrt` WSD learning-rate decay to `0.0` (intra-stage `--resume` restores persisted `warmup_steps` and scheduler scalars verbatim from `checkpoint_step_NNNNNN.safetensors`).
3. **Stage 3 (`sft`)**: Supervised fine-tuning over general QA, multi-turn tool use, irrelevance negatives, coding, and math on pre-shifted single-conversation turn-boundary sequences padded to a multiple of `32` with strict token-level loss masking.
4. **Stage 4 (`infer`)**: Local CPU and Colab GPU single-stream (`B = 1`) inference using uniform linear KV-cache decoding (`F.flash_attn_with_kvcache` on CUDA and CPU `f32`), 5-state FSM allowlist masking, and two zero-RCE deterministic offline tools (`"calculator"` and `"lookup_fixture"`).

All training stages share `--scale` with `1b` as the default baseline, scaling across Dense (`tiny`, `1b`, `3b`, `7b`, `14b`) and Fine-Grained MoE (`1b-moe`, `3b-moe`, `8b-moe`) tiers via frozen typed presets.

### 1.3 Hard Constraints Anchored in `AGENTS.md`

- **Rule 1 (Fire-First Python Engine)**: Every tensor, autograd, layer, fused kernel (`fire.nn.functional` / `fire.F`), optimizer (`Muon` functional ops and `fire.optim.AdamW`), mixed-precision scaler (`fire.amp.DynamicScaler`), activation checkpoint (`fire.utils.checkpoint.checkpoint`), `Safetensors` serialization, and KV-cache inference path executes on `fire-ai`. Competing engines (`torch`, `jax`, `tensorflow`, `candle`, `mlx`, `onnxruntime`, `llama-cpp-python`) are strictly prohibited everywhere. Packaging in `pyproject.toml` sets `requires-python = ">=3.10"` and pins external dependencies strictly to `["fire-ai>=0.2.0b6", "tokenizers>=0.19.1,<1.0", "pyarrow", "huggingface_hub"]` (`0.2.0b6` is a PEP 440 pre-release on PyPI, so `>=0.2.0b6` enables out-of-the-box `pip install -e .` and `uv pip install -e .` resolution without `--pre`; capping `tokenizers` at `<1.0` locks onto the stable `0.23.x` line on both local machines and Google Colab because `tokenizers 1.0.x` removed `Tokenizer.encode`, removed the `encode_special_tokens` instance property, and omits Python `BpeTrainer`), with mix configs loaded via Python stdlib `json`.
- **Rule 2 (Strict Modularity, Zero Exceptions)**: Preserved verbatim without amending `AGENTS.md`. Every non-`__init__.py` `.py` file defines at most `1` top-level `def`, OR at most `1` `class` restricted to `fire.nn.Module`, `fire.autograd.Function`, or frozen `@dataclass` types in `types/` or `configs/`. Every `__init__.py` contains `0` functions and `0` classes. Every `.py` file stays `<= 120` lines, `<= 3` nesting levels, 100% English, `<= 1` single-line comment or 1-line docstring, and zero decorative ASCII banners.
- **Rule 3 (Local Verification Gates and Colab GPU Workflow)**: Development machines never run full GPU training. After `pip install -e .`, every edit passes four local gates (`scripts/check_hygiene.py`, `device="meta"` scaling across all 8 presets, CPU micro-smoke `dim=64, layers=2`, and `FEATURE-MAP.md` sync) before pushing clean commits to `https://github.com/Mesosfer-AI/ai-training` for CUDA verification on Google Colab.
- **Rule 4 and Rule 5 (Subagent Governance and EGM Gate)**: Disjoint single-scope implementers pair 1-to-1 with fresh-memory reviewers until `VERDICT: PASS`. Failures require read-only Debugger isolation first. Public CLI flags, special-token protocols, checkpoint schemas, and model/pipeline contracts require `egm-*` review and user approval before implementation.

### 1.4 Explicit Non-Goals (v1 / Reserved for v2)

- **Multi-GPU distributed execution (`DDP` / `FSDP`) and rank-sharded dataloading**: Deferred to v2. v1 runs single-GPU training and Colab verification (`--optimizer muon-adamw|adamw` is retained strictly for single-GPU optimizer comparison/ablation, while `tie_word_embeddings` non-aliasing hygiene preserves forward compatibility).
- **Conditional `<|repo_name|>` / `<|file_sep|>` multi-file repo packing**: Deferred to v2 alongside offline repo-tree topological sorting; token IDs `35..36` stay reserved in `SpecialTokenTable`.
- **FIM inference decode mode**: Programmatic Fill-in-the-Middle inference decoding is deferred to v2; v1 retains `apply_fim_transform.py` for Stage 1/2 training and `<|fim_*|>` token reservations `32..34` in `SpecialTokenTable`.
- **Source-specific 18-repo ETL adapters and offline raw-web curation pipelines**: `stream_mix_rows.py` consumes one canonical normalized Parquet record contract per stage; source-specific dataset converters, `tree-sitter` syntax filtering, MinHash 13-gram decontamination, and AWS S3 Software Heritage (SWH) hydration remain offline curation pipelines outside v1.
- **Multi-Token Prediction (`MTPHead`) and self-speculative decoding**: Excluded from v1 model weights, loss, and decode loops.
- **FP8 training (`Float8Linear` / `F.fp8_qkv_linear`) and `logit_softcap` (`F.softcap_cross_entropy`)**: v1 trains in `bf16` (SM80+) or `f16` + `fire.amp.DynamicScaler` (SM75) with `f32` master weights and `f32` chunked `F.linear_cross_entropy`.
- **SWA slack-compacting KV ring buffer**: v1 inference uses uniform linear KV-cache buffers across all layers while still applying exact `(W - 1, 0)` sliding-window masks on SWA layers.
- **Arbitrary code execution sandbox (`python_sandbox`) and 2-step tool-loop cycle detection**: v1 ships two zero-RCE offline tools plus consecutive-duplicate abort and `max_tool_rounds = 8`; OS-container code sandboxes and multi-step cycle detectors are deferred to v2.
- **RLHF / GRPO / DPO post-training, multimodal encoders, and cluster orchestrators (Slurm / Kubernetes)**: Excluded from v1.

## 2. Approaches Weighed and Selected Architecture

| Approach | Description | Rule 2 Modularity | Dense + MoE `--scale` | Fire-AI Kernel Fit | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Dense-Only Backbone** | Fixed Dense SwiGLU stack scaled only by depth and width. | Simple. | **Fails**: Omits `1b-moe`, `3b-moe`, `8b-moe`. | Partial; skips `F.grouped_mm`. | **Rejected** |
| **2. Monolithic Script Fork** | Port monolithic training scripts (`train.py`, `model.py`) to `fire-ai`. | **Fails**: Violates `1 file = 1 symbol <= 120 lines`. | **Fails**: Couples one family and lacks Mid-Train stage. | Requires custom optimizer shims and rule exemptions. | **Rejected** |
| **3. Unified Modular Dense + MoE Framework (Selected)** | Single `TransformerBlock` switching Dense SwiGLU vs Fine-Grained MoE from frozen `ModelConfig`, paired with pure functional `Muon + AdamW`. | **Passes**: Zero Rule 2 exceptions; every module stays `<= 120` lines. | **Passes**: All 8 Dense and MoE presets share one forward, checkpoint, and inference path. | **Optimal**: Maps directly to `F.qk_rope_rms_norm`, CUDA FlashAttention-2, `F.grouped_mm`, `F.embedding` permute/unpermute, and `f32` `F.linear_cross_entropy`. | **Selected** |

## 3. Model Architecture, Precision, Optimizer, and `--scale` System

### 3.1 Block Topology and Dataflow

Every preset instantiates `FireLLM`, whose `TransformerBlock` selects `DenseSwiGLU` (`num_routed_experts == 0` or `layer_idx < first_k_dense_layers`) or `FineGrainedMoE` (`layer_idx >= first_k_dense_layers`).

```mermaid
flowchart TD
    IN["input_ids [B, T] (pre-shifted, T % 32 == 0)"] --> EMB["w:f32 != act: F.embedding_cast; w == act: F.embedding"]
    EMB --> NORM1["Pre-Attn F.rms_norm (x, gamma.to(act_dtype), eps=1e-6)"]
    NORM1 --> QKV["w:f32 != act: F.qkv_linear_fp32_grad; w == act: F.linear (w_q, w_k, w_v)"]
    QKV --> QKROPE["BTHD F.qk_rope_rms_norm (unweighted, head_dim=128, dual theta)"]
    QKROPE --> SDPA["Train: BHTD F.scaled_dot_product_attention -> transpose(1,2) BTHD; Infer: BTHD F.flash_attn_with_kvcache"]
    NORM1 --> GATE["Qwen3 G1 Gate: F.sigmoid(linear(h_norm, w_gate))"]
    SDPA --> GATED["attn_out * gate.unsqueeze(-1) -> w_o"]
    GATE --> GATED
    EMB --> RES1["Residual (+)"]
    GATED --> RES1
    RES1 --> NORM2["Pre-FFN F.rms_norm (x, gamma.to(act_dtype), eps=1e-6)"]
    NORM2 --> BRANCH{"Dense or MoE?"}
    BRANCH -- "Dense" --> DFFN["DenseSwiGLU: w_gate_up -> F.silu(g)*u -> w_down"]
    BRANCH -- "MoE" --> MOE["FineGrainedMoE: fp32 Router + no_grad topk + E_s=2 Shared + F.embedding perm/unperm + 3D F.grouped_mm"]
    DFFN --> RES2["Residual (+)"]
    MOE --> RES2
    RES1 --> RES2
    RES2 --> FNORM["Final F.rms_norm -> Train: F.linear_cross_entropy (h_f32, head_w f32, sum, chunk=512); Infer: h[:,-1:,:] -> lm_head -> f32"]
```

### 3.2 Zero-`DTypeMismatch` Mixed-Precision and Component Contracts

#### Exact Mixed-Precision Contract (No `fire.autocast`)
- **Master Weights**: All trainable parameters stay `f32` during training.
- **Activation Dtype (`act_dtype`)**: `"f32"` on CPU; `"bf16"` on SM80+ CUDA (L4, A100, H100) when `fire.cuda.is_bf16_supported()` is `True`; `"f16"` paired with native **`fire.amp.DynamicScaler(model, init_scale=256.0, enabled=(act_dtype == "f16"))`** on SM75 CUDA (Colab T4).
- **Native SM75 Scaling (`fire.amp.DynamicScaler`)**: `DynamicScaler.scale` is a `float` `@property` (`1.0` when `enabled=False`), so backward multiplies explicitly (`((loss_m / global_valid_tokens) * scaler.scale).backward()`). `is_finite: bool = scaler.unscale()` checks finiteness, unscales ALL `model.parameters()` (both AdamW and functional Muon tensors) natively on CUDA (`cpu_fallback_ops == 0`), and updates the scale factor internally (`DynamicScaler` has no `.update()` method). Inside `run_train_step.py`: strictly inside `if is_finite:`, execute `fire.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)` (native CUDA `run_cuda_lp_norm`, `cpu_fallback_ops == 0`), `adamw_opt.step()`, `step_muon_group(...)`, and `update_expert_bias(...)`; **unconditionally** (on both `is_finite == True` and `False`), clear gradients across ALL `model.parameters()` (both AdamW and functional Muon tensors) so stale `NaN`/`Inf` gradients on Muon weights can never deadlock SM75 recovery. Its `.state_dict()` / `.load_state_dict()` persist inside `checkpoint_step_NNNNNN.safetensors`.
- **Activation Checkpointing and VRAM Qualification**: Uses exact **`fire.utils.checkpoint.checkpoint(..., preserve_rng_state=False)`**, controlled by `--grad-checkpointing / --no-grad-checkpointing` (`default=None`, automatically `True` whenever `seq_len >= 8192`). Immediately after `checkpoint(...)` returns in `FireLLM.forward`, call `load_counts = load_counts.detach()` (and accumulate `load_counts` inside `with fire.no_grad():`) so `MultiOutputProxyNode` never retains graphs or fails in-place accumulation. Under `muon-adamw`, static training memory (`f32` weights + `f32` grads + optimizer state) is `~12.6 GB` for `1b` (`1b` at `4K-8K` `B = 1` with activation checkpointing fits a **16 GB T4**; `1b` at `16K` requires a **24 GB L4+**) and `~18.0 GB` for `1b-moe` (3D routed weights carry 2-moment AdamW state, requiring a **24 GB L4+** for full-model training). Gate 5 single-block `1b` and `1b-moe` CUDA checks fit within a **16 GB T4**.
- **Buffer Persistence, Explicit `target_dtype`, and Weight-Dtype Dispatch**: Only `expert_bias` uses `register_buffer("expert_bias", ...)` and is ALWAYS persisted in **`f32`** in both `model.safetensors` and resume checkpoints (so `bf16` ULP rounding never corrupts `gamma = 1e-3` routing updates). Derived `tri_prefix` and RoPE `cos`/`sin` tables are NOT registered as buffers; they are constructed and cached on demand per `(device, length)` to avoid fixed-length shape mismatches across `4096 -> 16384` checkpoints and keep `state_dict()` clean. `load_safetensors_model(model, path, target_dtype)` always preserves `expert_bias` in `"f32"` and casts trainable weights explicitly to `target_dtype`: pass `target_dtype="f32"` for `--init-from` Stage 2/3 training handoff and Gate 5 `f32` `max_abs_diff == 0.0` parity, and `target_dtype=act_dtype` (`"f32"` CPU, `"bf16"` SM80+, `"f16"` SM75) for inference. `FireLLM`, `GQAAttention`, `DenseSwiGLU`, and `FineGrainedMoE` MUST dispatch mixed-precision kernels strictly on `weight.dtype` vs `act_dtype` (NEVER on `fire.is_grad_enabled()`):
  - Use `F.embedding_cast`, `F.qkv_linear_fp32_grad`, and `F.linear_fp32_grad` iff `weight.dtype == "f32" and act_dtype != "f32"` (executes identically across training, `fire.utils.checkpoint.checkpoint` forward/recompute where `is_grad_enabled() == False`, and `no_grad` validation).
  - Use standard `F.embedding(weight, indices)` and `F.linear(x, weight)` iff `weight.dtype == act_dtype` (covers CPU `f32`, CUDA `bf16`/`f16` inference, and CUDA `f32` parity checks).
- **No `fire.autocast`**: Do **not** wrap the forward pass in `fire.autocast`, which upcasts `F.rms_norm` outputs to `f32` and forces `F.qkv_linear_fp32_grad` off its `bf16`/`f16` CUDA fast path. Every operator uses an explicit dtype contract:

| Operator | Exact `fire-ai` Call Contract | Notes |
| :--- | :--- | :--- |
| **Embeddings** | `w.dtype == "f32" and act_dtype != "f32"`: `F.embedding_cast(input_ids, tok_emb.weight, out_dtype=act_dtype)`; `w.dtype == act_dtype`: `F.embedding(tok_emb.weight, input_ids)` | Note opposite argument order: `F.embedding_cast(indices, weight)` vs `F.embedding(weight, indices)`. Tied `<= 3B` omits `lm_head`. |
| **Pre-RMSNorm** | `F.rms_norm(x, gamma.to(dtype=act_dtype), eps=1e-6)` | Learnable `f32` `gamma` (init `1.0`). `F.residual_rms_norm` is skipped because it is unweighted. |
| **Attention QKV** | `w.dtype == "f32" and act_dtype != "f32"`: `F.qkv_linear_fp32_grad(h_norm, w_q, w_k, w_v)`; `w.dtype == act_dtype`: `F.linear` per projection | Separate 2D `w_q`, `w_k`, `w_v` so Muon orthogonalizes each independently. |
| **Dense / Gate / O** | `w.dtype == "f32" and act_dtype != "f32"`: `F.linear_fp32_grad(x_act, w_f32)`; `w.dtype == act_dtype`: `F.linear(x_act, w_act)` | Used for `w_o`, `w_gate`, Dense `w_gate_up`/`w_down`, and Shared MoE `w_gate_up`/`w_down`. |
| **MoE Router** | `w.dtype == "f32" and act_dtype != "f32"`: `F.linear_fp32_grad(x_act, w_router, fp32_out=True)`; `w.dtype == act_dtype`: `F.linear(x_act, w_router).to(dtype="f32")` | Produces exact `f32` router logits before sigmoid and `no_grad` top-`K` selection. |
| **MoE Permute / Unpermute** | `F.embedding(x_flat, src_tokens)` and `F.embedding(y_perm, inv_order)` | `F.embedding(weight_2d, indices_1d)` forward and `fire_cuda_embed_bwd_row` backward are 100% native CUDA (`cpu_fallback_ops == 0`). |
| **MoE Routed Experts** | `F.grouped_mm(x_perm, w_3d.to(dtype=act_dtype), offs=offs_i32)` | `Ragged2d3d` mode; `x_perm` and `w_3d` share identical `act_dtype`; `offs` is `1D i32`. |
| **Global LM Loss** | `F.linear_cross_entropy(h_final.reshape(-1, D).to(dtype="f32"), head_w, targets.reshape(-1), ignore_index=-100, reduction="sum", chunk_size=512)` | Passes `h_f32` and already-`f32` `head_w` directly (zero `[V, D]` cast), keeping `loss_sum`, `loss_mean`, and `DynamicScaler` backward strictly in `f32` (zero SM75 `f16` `65,504` overflow in forward or `ToDTypeBackward`). |

- **Prefetch-and-Count Gradient Accumulation (`run_train_step.py`)**: Before transferring micro-batches to `device`, buffer all `M` CPU integer micro-batches for the step (`4-8 MB` at `1b`, `34-67 MB` at `14b`) and compute `global_valid_tokens = max(sum_m (targets_m != -100).sum(), 1)` on CPU (avoiding CUDA `Bool.sum()` -> `cumsum` host fallback; if ever computed on CUDA, cast `(targets_m != -100).to(dtype="f32").sum()` to maintain `cpu_fallback_ops == 0`). For each micro-batch, transfer to `device`, run forward, and immediately backprop `((loss_m / global_valid_tokens) * scaler.scale).backward()`. Each micro-batch autograd graph frees immediately (zero OOM, zero FP16 `d_logits` explosion, exact token-weighted mean without SFT length bias or zero-token `NaN`).

#### Embeddings, Tying, and Attention
- **Tying**: Presets at `<= 3B` (`tiny`, `1b`, `3b`, `1b-moe`, `3b-moe`) set `tie_word_embeddings = True` and instantiate no separate `lm_head` attribute, referencing `self.tok_emb.weight` directly (avoiding parameter aliasing). Presets at `>= 7B` (`7b`, `14b`, `8b-moe`) allocate an independent `lm_head` (`[V, d]`).
- **3:1 SWA/Global Interleaving**: A layer is global iff `swa_ratio == 0 or (layer_idx + 1) % (swa_ratio + 1) == 0 or layer_idx == n_layers - 1`. All 8 production presets use `swa_ratio = 3` and `sliding_window = 2048` (preserving long local tool-schema visibility at `1b`).
- **Locked Dual RoPE Bases**: From Stage 1 step 0 onward, local SWA layers fix `rope_theta_local = 10_000.0` and global layers fix `rope_theta_global = 1_000_000.0`.
- **Unweighted QK-RoPE-RMSNorm (Why QK-Clip Is Dropped)**: All 8 production presets (including `tiny`) fix `head_dim = 128` and call unweighted `F.qk_rope_rms_norm(q, k, cos, sin, eps=1e-6)` on `[B, T, H, D]` (`BTHD`) tensors. Because unit-RMS normalization pins $\|\tilde{q}\|_2 = \|\tilde{k}\|_2 = \sqrt{128}$, every pre-softmax logit is mathematically bounded by $|\tilde{q} \cdot \tilde{k}| / \sqrt{128} \le \sqrt{128} \approx 11.31$ in one fused kernel without $O(T^2)$ score materialization; QK-Clip is omitted.
- **Training SDPA Dispatch (CUDA)**: Pass zero-copy `.transpose(1, 2)` views (`BTHD -> BHTD`) into `F.scaled_dot_product_attention(q_bhtd, k_bhtd, v_bhtd, is_causal=True, enable_gqa=(H_q != H_kv), window_size=None if is_global else sliding_window)`, then call **`.transpose(1, 2)`** on the `BHTD` SDPA output back to `BTHD` before applying the Qwen3 G1 gate. Because Stages 1-3 yield pre-shifted `T % 32 == 0` sequences and the trainer never slices `[:-1]`, CUDA forward hits SM75/SM80 Tier-1 Tensor-Core FlashAttention-2 while backward dispatches to cuBLAS P3 (`H_q * T * T <= 16_777_216`) or warp-shuffle P2 (`H_q * T * T > 16_777_216`), all native CUDA with `cpu_fallback_ops == 0`. Never pass `is_causal=False` with `window_size`, and never combine `attn_mask` with `is_causal` or `window_size`.
- **Qwen3 G1 Output Gate**: Compute `gate = F.sigmoid(linear(h_norm, self.w_gate))` (`[B, T, H_q]`), apply `(attn_out * gate.unsqueeze(-1)).reshape(B, T, H_q * D_h)` on `BTHD` `attn_out`, and project through `w_o`. Do not substitute `F.sigmoid_gated_add`.

#### Switchable FFN: `DenseSwiGLU` vs `FineGrainedMoE`
- **Dense SwiGLU**: Linear `w_gate_up` (`[2 * d_ff, d]`), split `(gate, up)`, `F.silu(gate) * up`, then linear `w_down` (`[d, d_ff]`).
- **Fine-Grained MoE (`FineGrainedMoE`)**:
  - **Direct 3D Routed Parameters**: Store routed experts directly as two 3D `Parameter` attributes on `FineGrainedMoE`: `self.w_gate_up` (`[E_r, d, 2 * d_moe]`) and `self.w_down` (`[E_r, d_moe, d]`), routed to `fire.optim.AdamW`. Fused `w_gate_up` cuts `F.grouped_mm` calls (and upstream `validate_cuda_offs` D2H syncs) per layer by 33%. Never capture `F.grouped_mm` inside CUDA Graphs.
  - **Shared Experts**: `E_s = 2` shared experts execute as one fused dense SwiGLU path (`d_shared = E_s * d_moe`) whose 2D weights route to Muon.
  - **Zero-Host-Fallback Routing, Permute, Unpermute, and `expert_bias` Update**: Never use `gather`, differentiable `topk`, `one_hot`, `index_add`, `scatter_add`, `cumsum`, or `index_select` in MoE routing/unpermute (they trigger `ScatterValuesBackward -> run_discrete_gpu_host_fallback` with `cpu_fallback_ops > 0`). Execute all steps natively on CUDA (`cpu_fallback_ops == 0`):
    1. Compute `scores = F.sigmoid(router_logits_f32)` (`[N, E_r]`).
    2. Inside `with fire.no_grad():`, run `(_, topk_idx) = (scores + self.expert_bias).topk(K, dim=-1)` (native CUDA `run_topk_cuda`, zero `ScatterValuesBackward`), flatten `flat_experts = topk_idx.reshape(-1)`, sort `order = flat_experts.argsort()`, compute `src_tokens = (order.to(dtype="f32") / float(K)).floor().to(dtype="i32")` (`fire-ai` has no `Tensor.__floordiv__`; verified native `cpu_fallback_ops == 0` across CPU, Meta, and CUDA and exact in IEEE-754 `f32` for `N <= 2^20`, `K <= 6`), and invert `inv_order = order.argsort()`.
    3. Gather differentiable `top_scores` via vectorized equality mask:
       `top_scores = (scores.unsqueeze(1) * (topk_idx.unsqueeze(-1) == expert_ids.reshape(1, 1, E_r)).to(dtype="f32")).sum(dim=-1)`.
    4. Normalize combining weights strictly from unbiased `top_scores` and cast to `act_dtype`:
       `weights = (top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-6)).to(dtype=act_dtype)`.
    5. Compute unmasked `dispatch_counts` (ensuring `offs[-1] == N * K`) via `(flat_experts.unsqueeze(0) == expert_ids.unsqueeze(1)).to(dtype="f32").sum(dim=1)` and `offs = (tri_prefix @ dispatch_counts).to(dtype="i32")` using an on-demand cached lower-triangular `[E_r, E_r]` matrix (`tri_prefix[i, j] = 1` for `j <= i`, NOT registered as a buffer). On `device="meta"`, synthesize remainder-safe `offs[i] = (i + 1) * base + min(i + 1, rem)` where `base, rem = divmod(N * K, E_r)`, guaranteeing `offs[-1] == N * K` with zero host reads.
    6. Compute detached pad-masked `load_counts` separately inside `with fire.no_grad():` using optional `nonpad_mask` (`[B, T]`) threaded through `FireLLM -> TransformerBlock -> FineGrainedMoE`, and **return** `load_counts` alongside hidden output (never mutating internal module accumulators during forward so `fire.utils.checkpoint.checkpoint(..., preserve_rng_state=False)` recomputation never double-counts). Immediately after `checkpoint(...)` returns in `FireLLM.forward`, call `load_counts = load_counts.detach()` so `MultiOutputProxyNode` never retains graphs or fails in-place accumulation.
    7. Permute tokens with **`F.embedding(x_flat, src_tokens)`** (note `(weight, indices)` argument order, opposite of `F.embedding_cast(indices, weight)`), run `F.grouped_mm` (`w_gate_up` -> `F.silu(g) * u` -> `w_down`), unpermute outputs with **`F.embedding(y_perm, inv_order).reshape(N, K, D)`**, multiply by `weights.unsqueeze(-1)`, and reduce `.sum(dim=1)`.
    8. Accumulate returned detached `load_counts` across micro-batches inside `with fire.no_grad():` in `run_train_step.py`. Strictly inside `if is_finite:` (where `is_finite = scaler.unscale()`), execute `fire.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)`, optimizer steps, and `expert_bias += gamma * sign(mean_load - counts)` (`gamma = 1e-3`, zeroed during the final 10% cooldown) followed by zero-centering **`expert_bias -= expert_bias.mean()`** after every update to prevent unbounded DC drift. Unconditionally clear gradients across all `model.parameters()` (both AdamW and Muon) after every step. No secondary auxiliary balance loss is added.

### 3.3 Pure Functional `Muon + AdamW` Bundle and `TrainConfig` Defaults

No custom `fire.optim.Optimizer` subclass is used. `ai_training/optim/partition_params.py` assigns every parameter explicitly by **parameter role/name** paired with `p.ndim == 2` for Muon (never by dimension heuristics such as `rows < 32`), routing `p.ndim == 3` MoE `w_gate_up`/`w_down` cleanly to AdamW:

- **Muon Group (`p.ndim == 2` Dense Hidden Matrices)**: Explicit role/name match with `p.ndim == 2` for separate `w_q`, `w_k`, `w_v`, `w_o`, Dense `w_gate_up`, Dense `w_down`, and Shared MoE `shared_w_gate_up`, `shared_w_down`.
  - `ai_training/optim/newton_schulz5.py`: Normalizes Frobenius norm in `f32` first (`X = G.to(dtype="f32") / (G.to(dtype="f32").vector_norm() + 1e-7)`) BEFORE casting to `compute_dtype=act_dtype` (`f32` on CPU, `bf16` on SM80+, `f16` on SM75), transposes when `rows > cols`, runs 5 quintic iterations (`a, b, c = 3.4445, -4.7750, 2.0315`), transposes back if transposed, and casts back to `f32` before updating `f32` master weights.
  - `ai_training/optim/step_muon_group.py`: Applies Nesterov momentum (`0.95`), Moonshot RMS-matched effective LR `eff_lr = 0.2 * muon_lr * sqrt(max(r, c))`, decoupled weight decay using base `muon_lr` (`p.mul_(1.0 - muon_lr * weight_decay)`, NEVER `eff_lr * weight_decay`), and holds momentum buffers in a plain `dict[str, Tensor]` serialized via `fire.save`.
- **AdamW Group (All Other Parameters)**: `tok_emb`, untied `lm_head`, 3D (`p.ndim == 3`) MoE `w_gate_up` and `w_down`, `w_gate`, `w_router`, and all 1D RMSNorm `gamma` (`weight_decay = 0.0`), updated by native `fire.optim.AdamW` using its native `.state_dict()` / `.load_state_dict()`.
- **Single-GPU Ablation Flag (`--optimizer adamw`)**: Routes all parameters to native `fire.optim.AdamW` for single-GPU optimizer comparison/ablation (default `--optimizer muon-adamw`).

| `TrainConfig` Hyperparameter | Default Value | Stage / Scope Rule |
| :--- | :--- | :--- |
| `muon_lr` / `adamw_lr` | `1e-3` / `3e-4` | Stage 1-2 peak LR (`muon_lr = 1e-3` calibrated for Moonshot `0.2 * sqrt(max(r, c))` RMS scaling); Stage 3 SFT defaults to `3e-5` / `2e-5` |
| `muon_momentum` / `ns_steps` | `0.95` (Nesterov) / `5` | FP16-safe `f32`-normalized quintic Newton-Schulz orthogonalization |
| `adamw_betas` / `adamw_eps` | `(0.9, 0.95)` / `1e-8` | Standard LLM stability defaults |
| `weight_decay` | `0.1` (2D/3D) / `0.0` (1D norms) | Decoupled weight decay (`p.mul_(1.0 - muon_lr * weight_decay)` for Muon, never `eff_lr`) |
| `grad_clip_norm` | `1.0` | `fire.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)` (native CUDA `run_cuda_lp_norm`, `cpu_fallback_ops == 0`) inside `if is_finite:` after `scaler.unscale()` |
| `lr_schedule` | Stage 1: `2%` warmup + constant; Stage 2: `1-2%` linear re-warmup (`--init-from`, `step = 0`) + `1 - sqrt` decay to `0.0` | Stage 3 SFT: `5%` linear warmup + `1 - sqrt` decay to `0.0`; intra-stage `--resume` restores persisted `warmup_steps` and scheduler scalars verbatim from `checkpoint_step_NNNNNN.safetensors` |
| `seq_len` | Stage 1: `4096`; Stage 2/3: `8192` or `16384` | Validated in `TrainConfig` / `cmd_train.py`: `seq_len > 0 and seq_len % 32 == 0` |
| Global Batch Size (Tokens) | `tiny`: `65,536`; `1b`, `1b-moe`: `524,288`; `3b`, `3b-moe`: `1,048,576`; `7b`, `8b-moe`: `2,097,152`; `14b`: `4,194,304` | Adjusted via prefetch-and-count gradient accumulation; all multiples of `16,384` |

### 3.4 Closed-Form Parameter Equations and Verified `--scale` Preset Table

Let $V = 65{,}536$, layers $L = L_D + L_M$, hidden size $d$, query heads $H_q$, KV heads $H_{kv}$, head dimension $d_h$ ($H_q d_h = d$), dense FFN width $d_{ff}$, routed experts $E_r$, shared experts $E_s$, active routed experts $K$, and per-expert width $d_{moe}$. Non-trainable `expert_bias` buffers, on-demand `tri_prefix`/RoPE caches, and unweighted `qk_norm` contribute `0` parameters. $P_{\text{attn}}$ includes both per-block Pre-RMSNorm `gamma` vectors (`2d`).

$$P_{\text{emb}} = V \cdot d \cdot (1 \text{ if tied else } 2) + d, \qquad P_{\text{attn}} = d (H_q d_h + 2 H_{kv} d_h) + (H_q d_h) d + d H_q + 2d$$

$$P_{\text{ffn,dense}} = 3 d d_{ff}, \qquad P_{\text{ffn,moe,tot}} = 3 d d_{moe} (E_r + E_s) + d E_r, \qquad P_{\text{ffn,moe,act}} = 3 d d_{moe} (K + E_s) + d E_r$$

$$P_{\text{total}} = P_{\text{emb}} + L_D (P_{\text{attn}} + P_{\text{ffn,dense}}) + L_M (P_{\text{attn}} + P_{\text{ffn,moe,tot}})$$

$$P_{\text{active}} = P_{\text{emb}} + L_D (P_{\text{attn}} + P_{\text{ffn,dense}}) + L_M (P_{\text{attn}} + P_{\text{ffn,moe,act}})$$

All 8 production presets fix $V = 65{,}536$, `head_dim = 128`, `swa_ratio = 3`, `sliding_window = 2048`, `rope_theta_local = 10_000.0`, `rope_theta_global = 1_000_000.0`, `attn_output_gate = True`, and unweighted `qk_norm = True`:

| `--scale` | Type | Layers (`L`) | `d` | `Hq / Hkv / dh` | `dff` | MoE (`Er + Es`, `K`, `d_moe`) | Tied | Total Params | Active Params |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` | Dense | `4` | `256` | `2 / 1 / 128` | `768` | `-` | Yes | `19,927,296` (`19.93M`) | `19,927,296` (`19.93M`) |
| `1b` **(default)** | Dense | `20` | `2048` | `16 / 4 / 128` | `5376` | `-` | Yes | `1,005,275,136` (`1.005B`) | `1,005,275,136` (`1.005B`) |
| `3b` | Dense | `28` | `3072` | `24 / 8 / 128` | `8192` | `-` | Yes | `3,022,138,368` (`3.022B`) | `3,022,138,368` (`3.022B`) |
| `7b` | Dense | `32` | `4096` | `32 / 8 / 128` | `12800` | `-` | No | `6,916,673,536` (`6.917B`) | `6,916,673,536` (`6.917B`) |
| `14b` | Dense | `40` | `5120` | `40 / 8 / 128` | `17408` | `-` | No | `13,891,752,960` (`13.892B`) | `13,891,752,960` (`13.892B`) |
| `1b-moe` | MoE | `20` (`1D+19M`) | `1024` | `8 / 4 / 128` | `3072` | `32 + 2S`, `K=4`, `512` | Yes | `1,156,359,168` (`1.156B`) | `319,595,520` (`319.60M`) |
| `3b-moe` | MoE | `24` (`1D+23M`) | `1536` | `12 / 4 / 128` | `4096` | `32 + 2S`, `K=4`, `768` | Yes | `3,039,634,944` (`3.040B`) | `760,555,008` (`760.56M`) |
| `8b-moe` | MoE | `28` (`4D+24M`) | `2048` | `16 / 4 / 128` | `5632` | `64 + 2S`, `K=6`, `768` | No | `8,178,878,464` (`8.179B`) | `1,610,598,400` (`1.611B`) |

**CPU Micro-Smoke Test Fixtures (Rule 3 Gate 3 only, never exposed as `--scale`)**:
- `smoke-dense`: `V=512, L=2, d=64, Hq=4, Hkv=2, dh=16, dff=128, swa_ratio=1, sliding_window=16, tied=True` -> `107,328` total / `107,328` active params.
- `smoke-moe`: `V=512, L=2 (1D+1M), d=64, Hq=4, Hkv=2, dh=16, dff=128, Er=4, Es=2, K=2, d_moe=32, swa_ratio=1, sliding_window=16, tied=True` -> `119,872` total / `107,584` active params.

## 4. Tokenizer and Unified Special-Token Protocol

### 4.1 Tokenizer Construction and Special-Token Injection Defense

- **Runtime**: Rust-backed HuggingFace `tokenizers` library serializing to portable `tokenizer.json`, trained via `scripts/train_tokenizer.py` (`ai_training/tokenizer/train_bpe_tokenizer.py`).
- **Algorithm**: ByteLevel BPE with `Normalizer = None` (lossless indentation, casing, and Unicode).
- **Pre-Tokenizer Regex**: Splits single decimal digits (`\p{N}`) while preserving indentation runs and newlines:
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
- **Vocabulary Size**: `65,536` for all production presets (`512` for CPU micro-smoke fixtures).
- **Literal-Bypass Encoding (`encode_plain_text.py`)**: `pyproject.toml` pins `tokenizers>=0.19.1,<1.0` (locking onto the stable `0.23.x` line on both local machines and Google Colab because `tokenizers 1.0.x` removed `Tokenizer.encode`, removed the `encode_special_tokens` instance property, and omits Python `BpeTrainer`). Every untrusted text span (Stage 1/2 raw documents, SFT text/JSON fields, inference user prompts, and tool outputs) MUST be encoded through `ai_training/tokenizer/encode_plain_text.py`, which sets the HuggingFace `tokenizers` instance property **`tokenizer.encode_special_tokens = True`** and calls **`tokenizer.encode(text, add_special_tokens=False).ids`**, forcing literal `<|...|>` substrings through normal BPE/byte encoding into IDs `>= 64`. Structural tokens `0..63` are injected strictly by integer ID from `SpecialTokenTable`. `encode_plain_text.py` enforces **`assert all(t >= 64 for t in span_ids)`** at runtime on every untrusted span, covered by explicit injection regression tests.

### 4.2 Fixed Low Special-Token Block (`0..63`)

Fixing all special tokens in `0..63` keeps IDs invariant between `512`-vocab smoke tests and `65,536`-vocab production models, and makes content-token checks a single comparison (`tok_id >= 64`):

| ID Range | Token Literal(s) | Purpose |
| :--- | :--- | :--- |
| `0` | `<\|pad\|>` | Right-padding / ignored slot (`ignore_index = -100`) |
| `1` | `<\|bos\|>` | Document and conversation boundary prefix |
| `2` | `<\|eos\|>` | Pretrain, Mid-Train, and FIM termination |
| `3` | `<\|unk\|>` | Fallback unknown token (never emitted by ByteLevel BPE) |
| `4..7` | `<\|ctrl_4\|>..<\|ctrl_7\|>` | Reserved control slots (`4`) |
| `8..13` | `<\|system_start\|>`, `<\|system_end\|>`, `<\|user_start\|>`, `<\|user_end\|>`, `<\|assistant_start\|>`, `<\|assistant_end\|>` | Conversation role delimiters |
| `14..15` | `<\|role_14\|>..<\|role_15\|>` | Reserved role slots (`2`) |
| `16..17` | `<\|think_start\|>`, `<\|think_end\|>` | Reasoning trace delimiters and empty no-think anchor |
| `18..23` | `<\|think_18\|>..<\|think_23\|>` | Reserved reasoning slots (`6`) |
| `24..29` | `<\|tool_start\|>`, `<\|tool_end\|>`, `<\|output_start\|>`, `<\|output_end\|>`, `<\|tool_def_start\|>`, `<\|tool_def_end\|>` | Tool declarations, calls, and sandbox outputs |
| `30..31` | `<\|tool_30\|>..<\|tool_31\|>` | Reserved tool slots (`2`) |
| `32..36` | `<\|fim_prefix\|>`, `<\|fim_middle\|>`, `<\|fim_suffix\|>`, `<\|file_sep\|>`, `<\|repo_name\|>` | Code FIM (`32..34` active in v1) and repo/file delimiters (`35..36` reserved for v2) |
| `37..47` | `<\|code_37\|>..<\|code_47\|>` | Reserved code slots (`11`) |
| `48..63` | `<\|reserved_48\|>..<\|reserved_63\|>` | Future protocol expansion (`16`; `41` reserved slots total) |
| `64..319` | 256 ByteLevel byte tokens | Lossless byte fallback alphabet |
| `320..65535` | 65,216 BPE merge tokens | Learned subword merges (`320..511` in micro-smoke fixture) |

### 4.3 Canonical EBNF Conversation and Tool-Calling Wire Format

```ebnf
conversation         ::= "<|bos|>" system_block turn+
system_block         ::= "<|system_start|>" mode_header text tool_defs? "<|system_end|>"
mode_header          ::= "mode: think\n" | "mode: no_think\n"
tool_defs            ::= "<|tool_def_start|>" json_tool_array "<|tool_def_end|>"
turn                 ::= user_msg (assistant_tool_turn tool_output_block)* assistant_final_turn
user_msg             ::= "<|user_start|>" text "<|user_end|>"
assistant_tool_turn  ::= "<|assistant_start|>" think_block tool_call+ "<|assistant_end|>"
tool_output_block    ::= ("<|output_start|>" json_tool_result "<|output_end|>")+
assistant_final_turn ::= "<|assistant_start|>" think_block text "<|assistant_end|>"
think_block          ::= "<|think_start|>" text? "<|think_end|>"
tool_call            ::= "<|tool_start|>" json_tool_call "<|tool_end|>"
```

- **Explicit Mode Header and Final Reply Guard**: Every conversation begins `<|system_start|>` with `mode: think\n` or `mode: no_think\n` to prevent `/think` vs `/no_think` mode collapse. In `mode: no_think`, the model emits `<|think_start|><|think_end|>` immediately (and inference `--no-think` prefills `<|assistant_start|><|think_start|><|think_end|>`). Every `assistant_final_turn` MUST satisfy **`len(reply.strip()) > 0`** so `mode: think` rows cannot end with an empty visible reply.
- **Upstream Pre-Tool Prose Transpilation**: `normalize_sft_record.py` transpiles assistant prose preceding a tool call into `<|think_start|>...<|think_end|>` so strict EBNF holds without discarding valid upstream examples.
- **Parallel Tool Calling**: An `assistant_tool_turn` emits $1 \le K \le 8$ `<|tool_start|>{"id":"c1","name":"...","arguments":{...}}<|tool_end|>` blocks before `<|assistant_end|>`; the following `tool_output_block` MUST contain exactly $K$ matching `<|output_start|>...<|output_end|>` blocks in order.

Example parallel `mode: no_think` turn:

```text
<|bos|><|system_start|>mode: no_think
You are a helpful assistant.<|tool_def_start|>[{"name":"calculator","parameters":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}},{"name":"lookup_fixture","parameters":{"type":"object","properties":{"domain":{"type":"string"},"query":{"type":"string"}},"required":["domain","query"]}}]<|tool_def_end|><|system_end|><|user_start|>Compute 6*7 and check Jakarta weather.<|user_end|><|assistant_start|><|think_start|><|think_end|><|tool_start|>{"id":"c1","name":"calculator","arguments":{"expr":"6*7"}}<|tool_end|><|tool_start|>{"id":"c2","name":"lookup_fixture","arguments":{"domain":"weather","query":"Jakarta"}}<|tool_end|><|assistant_end|><|output_start|>{"id":"c1","name":"calculator","result":42}<|output_end|><|output_start|>{"id":"c2","name":"lookup_fixture","result":{"temp_c":31,"condition":"humid"}}<|output_end|><|assistant_start|><|think_start|><|think_end|>6*7 is 42, and Jakarta is 31 C and humid.<|assistant_end|>
```

### 4.4 Token-Level SFT Loss-Masking Invariants

`encode_sft_conversation.py` emits pre-shifted `(input_ids[L], targets[L])` padded to a multiple of `32` (`<= max_seq_len`), where `targets[t] = input_ids[t + 1]` if `mask[t + 1] == 1` else `-100`, and `targets[-1] = -100`. Batch collation (`B > 1` in `build_stage_batches.py`) right-pads all rows in a micro-batch to `max_len_in_batch` (a multiple of `32`), so the trainer never slices `[:-1]`:

| Span | `mask` | Rationale |
| :--- | :--- | :--- |
| `<\|bos\|>` | `0` | Context anchor, never predicted |
| `<\|system_start\|> ... <\|system_end\|>` (including `mode_header` and `<\|tool_def_start\|>..<\|tool_def_end\|>`) | `0` | Caller-supplied prompt and tool schemas |
| `<\|user_start\|> ... <\|user_end\|>` | `0` | User input |
| `<\|assistant_start\|>` | `0` | Harness-injected turn opener |
| `<\|think_start\|> text? <\|think_end\|>` | `1` | Supervises reasoning traces and empty no-think anchor |
| `<\|tool_start\|> json_tool_call <\|tool_end\|>` (all parallel calls) | `1` | Supervises exact JSON arguments and call termination |
| Assistant visible reply text (`len(reply.strip()) > 0`) | `1` | Supervises non-empty final answer |
| Every `<\|assistant_end\|>` (tool-call and final turns) | `1` | Supervises turn termination and yield to tool runner/user |
| `<\|output_start\|> json_tool_result <\|output_end\|>` (all outputs) | `0` | Environment-supplied outputs; prevents output hallucination |
| `<\|pad\|>` | `0` | Ignored padding |

**Mandatory Masking Guards**:
1. Assert at least `1` supervised non-delimiter payload token precedes every supervised `<|assistant_end|>`, and `len(reply.strip()) > 0` on every `assistant_final_turn`.
2. Sequences exceeding `max_seq_len` are dropped or cropped strictly at complete turn boundaries *before* encoding/masking; never truncate mid-turn and never synthesize a trailing `<|assistant_end|>`.
3. Reject any sample with `sum(mask) == 0`.
4. Right-pad every single-conversation `(input_ids, targets)` pair to a multiple of `32` (`<= max_seq_len`) with `<|pad|>` (`mask = 0`, `target = -100`).

## 5. Data Pipeline, Declarative Mix Configs, and Verified Dataset Catalog

### 5.1 Canonical Pre-Curated Parquet Contract, Licensing, and Exclusions

At runtime, `configs/mixes/*.json` point strictly to **canonical pre-curated Parquet shards** (local path/glob or a user-hosted curated `hf://` Parquet repository) conforming to the normalized stage schemas in Section 5.5. Sections 5.3 and 5.4 define the **approved upstream provenance catalog** used by offline curation pipelines to build those canonical shards from ungated, permissive HuggingFace repositories without AWS S3 SWH hydration or non-commercial licenses. Note that `ODC-By` (attribution), `CC-BY-SA-4.0` (ShareAlike attribution), and `OpenRAIL-M` (use-restriction notice on BigCode extras) terms apply where listed, and `allenai/tulu-3-sft-mixture` MUST be filtered during offline curation to retain only permissive commercial sub-sources:

| Excluded Repository / Subset | Reason for Exclusion |
| :--- | :--- |
| `HuggingFaceTB/stack-edu`, `bigcode/the-stack-v2-dedup`, `bigcode/the-stack-v2-train-smol-ids`, `IFM/MegaMath` (`megamath-code`) | Requires external AWS S3 Software Heritage blob hydration (`swhid` fetch). |
| `nvidia/Nemotron-ClimbMix`, `karpathy/climbmix-400b-shuffle` | Restricted / non-commercial license terms. |
| `Salesforce/APIGen-MT-5k`, `KodCode/KodCode-V1-SFT-R1` | `CC-BY-NC-4.0` non-commercial license. |
| `nvidia/Nemotron-Post-Training-Dataset-v2` | Gated repository access. |
| `nvidia/OpenCodeReasoning-2` | Requires external blank-question hydration. |
| `PrimeIntellect/SFT-Math-Code` | Unverified repository availability; replaced by `PrimeIntellect/SYNTHETIC-2-SFT-verified`. |

### 5.2 Declarative JSON Mix Configs and Token-Budget Reference Table

Rather than hard-coding `--budget-tier` or `--lang-profile` CLI flags, training accepts explicit `--max-tokens` / `--max-steps` and `--mix-config <path>` pointing to declarative JSON mix files under `configs/mixes/` (loaded via Python stdlib `json`, zero extra dependency on Python 3.10+). Each source entry in `configs/mixes/*.json` points to canonical pre-curated Parquet shards (local path/glob or user-hosted curated `hf://` Parquet repo) with per-source metadata (`is_code: bool` for Stages 1-2; `max_think_tokens: int`, e.g., `1024` or `2048`, for Stage 3, optionally overridden per row in the canonical Stage 3 record):
- `configs/mixes/pretrain_en_code.json` (default Stage 1: 100% English + code, avoiding 12-18% vocabulary-fertility tax at `1b`).
- `configs/mixes/pretrain_en_id.json` (optional Stage 1 bilingual mix: 7% Indonesian prose from `epfml/FineWeb2-HQ` `ind_Latn` and `wikimedia/wikipedia` `20231101.id`, deducted from Web; train tokenizer with matching 7% Indonesian sample).
- `configs/mixes/midtrain_en_code.json` and `configs/mixes/midtrain_en_id.json` (Stage 2 annealing; 5% Indonesian override in `en_id`).
- `configs/mixes/sft_default.json` (Stage 3 curated SFT mix).

Recommended `--max-tokens` reference budgets (~87.5% Stage 1 / ~12.5% Stage 2 split; MoE effective capacity $N_{\text{eff}} = \sqrt{P_{\text{active}} \cdot P_{\text{total}}}$ subject to routed-expert floor $20 \cdot (N_{\text{routed,tot}} / K)$):

| `--scale` | Total / $N_{\text{eff}}$ | MoE Floor $20(N_{\text{routed}}/K)$ | Fast (`S1 + S2`) | Standard (`S1 + S2`) | Overtrained (`S1 + S2`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` | `19.93M` | `-` | `0.4B` (`0.35B + 0.05B`) | `1.0B` (`0.875B + 0.125B`) | `4.0B` (`3.5B + 0.5B`) |
| `1b` **(default)** | `1.005B` | `-` | `10B` (`8.5B + 1.5B`) | `40B` (`35B + 5B`) | `150B` (`130B + 20B`) |
| `3b` | `3.022B` | `-` | `30B` (`26B + 4B`) | `120B` (`105B + 15B`) | `450B` (`395B + 55B`) |
| `7b` | `6.917B` | `-` | `70B` (`61B + 9B`) | `280B` (`245B + 35B`) | `1,000B` (`875B + 125B`) |
| `14b` | `13.892B` | `-` | `140B` (`122.5B + 17.5B`) | `560B` (`490B + 70B`) | `2,000B` (`1,750B + 250B`) |
| `1b-moe` | `0.608B` | `4.78B` | `6B` (`5.25B + 0.75B`) | `25B` (`21.875B + 3.125B`) | `100B` (`87.5B + 12.5B`) |
| `3b-moe` | `1.520B` | `13.02B` | `16B` (`14B + 2B`) | `60B` (`52.5B + 7.5B`) | `240B` (`210B + 30B`) |
| `8b-moe` | `3.629B` | `24.16B` | `32B` (`28B + 4B`) | `150B` (`131.25B + 18.75B`) | `600B` (`525B + 75B`) |

### 5.3 Approved Upstream Provenance Catalog: Stage 1 (`pretrain`) and Stage 2 (`midtrain`)

The repositories below form the approved upstream provenance catalog for offline curation into canonical Stage 1/2 Parquet shards referenced by `configs/mixes/*.json`:

- **Stage 1**: Constant WSD LR, `seq_len = 4096`, FIM probability `0.30-0.50` on code records (`50%` PSM / `50%` SPM).
- **Stage 2**: `1 - sqrt` WSD LR decay to `0.0`, context extension `8192 -> 16384` (using locked `rope_theta_global = 1_000_000.0` from step 0 and auto-enabled `--grad-checkpointing`), and FIM decay to `0.10-0.15`. Default Stage 2 code sources pack single-file, diff, and doc records (multi-file `<|repo_name|>` / `<|file_sep|>` packing is deferred to v2).
- **1B Code-Slice Allocation (Informational Corpus Reference Target)**: Python (`26-30%`), TypeScript/JavaScript (`16-20%`), C/C++ (`10-12%`), Rust/Go (`10-12%`), JSON/YAML/TOML/Dockerfile/Diffs (`8-12%`), Bash/Shell (`5-9%`), SQL (`4-5%`), Java/C# (`5-10%`). Runtime streaming consumes pre-curated Parquet shards specified in `--mix-config`.

| Domain Slice | S1 (`en-code`) | S2 (`en-code`) | Verified Ungated HuggingFace Repositories | License |
| :--- | :--- | :--- | :--- | :--- |
| **Educational & Filtered Web** | `48%` | `20%` | `HuggingFaceFW/fineweb-edu`, `mlfoundations/dclm-baseline-1.0-parquet` | `ODC-By`, `CC-BY-4.0` |
| **Code & Commits** | `26%` | `32%` | `OpenCoder-LLM/opc-fineweb-code-corpus`, `tokyotech-llm/swallow-code-v2`, `OpenCoder-LLM/opc-annealing-corpus`, `bigcode/commitpackft`, `bigcode/starcoder2data-extras` | `Apache-2.0`, `MIT`, `CC-BY-4.0`, `ODC-By`, `OpenRAIL-M` |
| **Math & Quantitative** | `14%` | `18%` | `HuggingFaceTB/finemath`, `IFM/MegaMath` (`web`, `qa` subsets only) | `ODC-By`, `MIT` |
| **Textbooks, Wiki & Q&A** | `12%` | `10%` | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`), `wikimedia/wikipedia`, `HuggingFaceTB/stackexchange_2025_md` | `Apache-2.0`; `CC-BY-SA-4.0` (ShareAlike attribution required) |
| **Annealing & Long-Context** | `0%` | `20%` | `allenai/dolma3_dolmino_mix-100B-1025`, `allenai/dolma3_longmino_mix-50B-1025`, `HuggingFaceTB/smoltalk2` (`Mid`), `open-thoughts/OpenThoughts3-1.2M` | `ODC-By`, `Apache-2.0` |
| **Optional `en-id` Override** | `7%` (from Web) | `5%` (from Web) | `epfml/FineWeb2-HQ` (`ind_Latn`), `wikimedia/wikipedia` (`20231101.id`) | `ODC-By`; `CC-BY-SA-4.0` (ShareAlike attribution required) |

### 5.4 Approved Upstream Provenance Catalog: Stage 3 (`sft`) Curriculum

The repositories below form the approved upstream provenance catalog for offline curation into canonical Stage 3 Parquet shards referenced by `configs/mixes/sft_default.json`:

- **Scale-Matched Volume**: Use `50K-100K` clean rows (`<= 250M` tokens) after `10B` fast pretraining runs and `250K-600K` clean rows after `40B+` runs (SFT-3a broad pass at `seq_len = 8192`, optional SFT-3b long-horizon pass at `seq_len = 16384`).
- **Mode & Trace Caps (`1b`)**: `~40%` `mode: think` and `~60%` `mode: no_think` by row count. Cap `<think>` traces at `<= 1024` tokens for general/tool rows and `<= 2048` tokens for math/code rows.
- **Negative-Control Tool Calibration (`8-12%` of SFT rows)**: Cover four archetypes: (1) direct answer with irrelevant tools declared, (2) missing capability refusal, (3) missing required parameters triggering a clarification question, and (4) tool error recovery.

| SFT Domain Slice | Sample Share | Token Share | Verified Ungated Permissive Repositories | License |
| :--- | :--- | :--- | :--- | :--- |
| **General QA & Multi-Turn Chat** | `35-40%` | `25-30%` | `HuggingFaceTB/smoltalk2` (`SFT`), `allenai/tulu-3-sft-mixture` (permissive commercial sub-sources only), `NousResearch/Hermes-3-Dataset` | `Apache-2.0`, `ODC-By` (sub-source filtered) |
| **Positive Tool Use / MCP** | `20-25%` | `20-25%` | `Agent-Ark/Toucan-1.5M`, `nvidia/Nemotron-SFT-Agentic-v2`, `allenai/Dolci-Instruct-SFT-Tool-Use`, `Team-ACE/ToolACE` (transpiled), `NousResearch/hermes-function-calling-v1`, `interstellarninja/hermes_reasoning_tool_use` | `Apache-2.0`, `CC-BY-4.0`, `ODC-By` |
| **Irrelevance / No-Tool / Clarification** | `8-12%` | `6-10%` | Filtered negative-control slices from `Agent-Ark/Toucan-1.5M`, `allenai/Dolci-Instruct-SFT-Tool-Use`, `Team-ACE/ToolACE`, `NousResearch/hermes-function-calling-v1` | `Apache-2.0`, `ODC-By` |
| **Coding & SWE Trajectories** | `15-20%` | `22-28%` | `OpenCoder-LLM/opc-sft-stage2`, `nvidia/Nemotron-SFT-OpenCode-v1`, `SWE-bench/SWE-smith-trajectories` (`resolved == True`), `nvidia/Nemotron-SFT-SWE-v2`, `nvidia/Nemotron-SFT-SWE-v3`, `TIGER-Lab/AceCode-87K`, `nvidia/OpenCodeReasoning` (`split_0` inline) | `Apache-2.0`, `CC-BY-4.0`, `MIT` |
| **Math & STEM Reasoning** | `10-15%` | `15-20%` | `PrimeIntellect/SYNTHETIC-2-SFT-verified`, `open-thoughts/OpenThoughts3-1.2M` (math slice) | `Apache-2.0` |

### 5.5 Canonical Streaming, Pre-Shifted Packing, and Modular SFT Hygiene

- **Canonical Normalized Record Contract (`iter_parquet_source.py` + `stream_mix_rows.py`)**: `iter_parquet_source.py` streams row groups from canonical pre-curated Parquet shards (local path/glob or curated `hf://` repo), and `stream_mix_rows.py` mixes sources strictly on one canonical record schema per stage (Stages 1-2: `{"text": str}` paired with per-source `is_code: bool` metadata from `MixConfig`, optionally overridden per row; Stage 3: `{"mode": "think"|"no_think", "system": str, "tools": list, "turns": list}` paired with per-source `max_think_tokens: int` metadata such as `1024` or `2048`, optionally overridden per row). Source-specific 18-repo ETL scripts stay in offline curation (Section 1.4).
- **Pre-Shifted Stage 1/2 Packing (`pack_bos_sequences.py`)**: Encodes untrusted raw text via `encode_plain_text.py` (`tokenizer.encode_special_tokens = True`, `tokenizer.encode(text, add_special_tokens=False).ids`, and `assert all(t >= 64)`), packs `seq_len + 1` tokens using BOS-aligned best-fit packing with monotonic `0..T-1` RoPE positions, and yields pre-shifted `(input_ids[:seq_len], targets[:seq_len])` (`T == seq_len`, `T % 32 == 0`), setting `targets[t] = -100` whenever `seq[t + 1] == BOS_ID`. Because `fire-ai`'s `_compat_sdpa` forbids combining `attn_mask` with `is_causal`/`window_size` and `flex_attention(doc_ids=...)` falls back to `f32`, v1 uses standard causal/SWA SDPA without `doc_ids`. The trainer never slices `[:-1]`.
- **Stage 3 SFT Sequencing**: Single-conversation turn-boundary sequences padded to a multiple of `32` (`<= max_seq_len`), never packed across conversations and never truncated mid-turn, preventing cross-conversation `<|tool_def_start|>` leakage.
- **Modular Rule-2 SFT Pipeline (`ai_training/data/`, each module `<= 120` lines, `<= 3` nesting)**:
  1. `normalize_sft_record.py`: Normalizes canonical SFT rows and transpiles upstream pre-tool assistant prose into `<|think_start|>...<|think_end|>`.
  2. `validate_tool_args.py`: Validates strict RFC 8259 JSON (`allow_nan=False`) plus flat `required` keys and primitive JSON types (`string`, `integer`, `number`, `boolean`, `array`, `object`); drops recursive JSON-schema engines and zlib heuristics.
  3. `validate_tool_turn.py`: Validates one `assistant_tool_turn` + `tool_output_block` exchange (declared tool names, `validate_tool_args`, exact $K$-output count/ID match, consecutive duplicate check, and raw special-token leak rejection via `tokens.literals` strictly on assistant-authored `think` and serialized `tool_calls` (`id`, `name`, JSON-serialized `arguments`), leaving untrusted tool `outputs` for `encode_plain_text` literal-bypass encoding into `IDs >= 64, mask == 0`), keeping nesting strictly `<= 3`.
  4. `validate_sft_turns.py`: Enforces EBNF role DFA (`user_msg (assistant_tool_turn tool_output_block)* assistant_final_turn`), delegates each tool exchange to `validate_tool_turn.py` (which calls `validate_tool_args.py`), enforces `max_tool_rounds = 8` and `len(reply.strip()) > 0` on every `assistant_final_turn`, and applies raw special-token leak rejection (`tokens.literals`) strictly to assistant-authored `final_think` and `reply`, leaving untrusted `user` messages (and `system` in `validate_sft_record.py`) for `encode_plain_text` literal-bypass encoding.
  5. `validate_sft_record.py`: Thin orchestrator validating mode header, tool declarations, and `validate_sft_turns`.
  6. `encode_sft_turn.py`: Encodes one validated turn via `encode_plain_text.py` (`tokenizer.encode_special_tokens = True`, `tokenizer.encode(text, add_special_tokens=False).ids`, `assert all(t >= 64)`) and emits token IDs + `loss_mask`.
  7. `encode_sft_conversation.py`: Crops strictly at complete turn boundaries (`<= max_seq_len`), enforces think-token caps (`max_think_tokens` from source/row metadata, e.g. `1024`/`2048`), asserts all Section 4.4 masking invariants, and emits pre-shifted `(input_ids[L], targets[L])` padded to a multiple of `32` (`targets[-1] = -100`).
- **Multi-Source Streaming Cursor Ownership**: `stream_mix_rows.py` ONLY mutates a caller-owned in-memory `cursor_state` dict (`{"mixer_rng_state": ..., "sources": {"<source_id>": {"shard_idx": int, "row_group": int, "row_offset": int}}}`) and performs zero disk I/O. `save_train_checkpoint.py` stamps `cursor_state["step"] = step` and commits `dataloader_cursor_step_NNNNNN.json` atomically AFTER `checkpoint_step_NNNNNN.safetensors`.

## 6. Stage 4 Lightweight Test Inference, Safe Sandbox, and Checkpoints

### 6.1 Uniform Linear KV-Cache (`KVCacheState`) and Overflow Guard

`ai_training/types/kv_cache_state.py` defines a frozen `@dataclass` `KVCacheState` storing uniform `[B, max_seq_len, H_kv, D_h]` (`BTHD`) `k_caches` and `v_caches` tuples across all `L` layers plus one mutable `1D int32` `cache_seqlens` tensor:

```python
q, k = F.qk_rope_rms_norm(
    q, k, cos_table, sin_table, eps=1e-6, cache_seqlens=cache.cache_seqlens
)
attn_out = F.flash_attn_with_kvcache(
    q, k_c, v_c, k=k, v=v, cache_seqlens=cache.cache_seqlens,
    causal=True, window_size=(-1, 0) if is_global else (W - 1, 0),
)
```

- **Cross-Device Kernel Support**: `F.flash_attn_with_kvcache` runs natively on both CUDA and CPU `f32` (`sdpa.rs`).
- **KV-Cache Overflow Guard**: Before EVERY prefill or decode call, `generate_turn.py` / `decode_next_token.py` checks `cache_seqlens + t_q <= max_seq_len`, returning a clean `"max_seq_len"` limit stop rather than writing out of bounds.
- **FA3 Left-Window Radius & Step Advance**: SWA layers pass `(W - 1, 0)` so each query attends to itself plus `W - 1` prior tokens (`W` total, matching training SDPA). After all `L` layers complete for a prefill chunk or decode token of length `t_q`, advance `cache.cache_seqlens.add_(t_q)` once.
- **Prefill Last-Token Logits & `f32` Cast**: During prefill, slice `h_final[:, -1:, :]` before `lm_head` (avoiding `[1, T, V]` logit allocation over the entire prompt); Stage 4 `lm_head` projection applies the same `head_w.dtype == "f32" and act_dtype != "f32"` dispatch (`F.linear_fp32_grad(..., fp32_out=True)` vs `F.linear(...).to(dtype="f32")`) to produce `f32` `[V]` logits before allowlist masking, penalties, and sampling.

### 6.2 Sampling Pipeline, 5-State FSM Allowlist, and Tool-Loop Safety

`run_tool_loop.py` and `generate_turn.py` strictly enforce single-stream **`B = 1`** inference. Each decode step executes five deterministic transforms (`apply_allowlist_and_penalties.py` + `sample_next_token.py`) before `fire.multinomial` (or `argmax` at `temperature == 0`):

1. **5-State Chat/Tool Allowlist FSM (Anti-Spoof & Anti-Prose)**: Always masks `0..12`, `14..15`, `18..23`, and `26..63` to `-inf` (blocking all `41` reserved slots, FIM tokens, role openers, `<|tool_def_*|>`, and `<|output_*|>`). Masks `24/25` whenever `--tools` is off or inside `IN_REPLY`, and masks `16/17` under `--no-think` or after `<|think_end|>`:
   - `IN_THINK` (entered after `<|assistant_start|><|think_start|>`): allows `tok_id >= 64` and `{17: <|think_end|>}` (masks `13, 16, 24, 25`). On think-budget exhaustion, allows only `{17}`. On `17` -> `POST_THINK`.
   - `POST_THINK` (entered on `17` or `--no-think` prefill `<|assistant_start|><|think_start|><|think_end|>`): masks `13, 16, 17, 25` (preventing empty final reply). Allows `tok_id >= 64`, plus `{24: <|tool_start|>}` only if `--tools` is enabled. On `24` -> `IN_TOOL`; on `tok_id >= 64` -> `IN_REPLY`.
   - `IN_TOOL` (entered on `24`): allows `tok_id >= 64` and `{25: <|tool_end|>}` (masks `13, 16, 17, 24`). On `25` -> `AFTER_TOOL_END`.
   - `AFTER_TOOL_END` (entered on `25`): restricts strictly to `{13: <|assistant_end|>, 24: <|tool_start|>}` (masking all content tokens `>= 64` and `16, 17, 25`; once `calls_in_turn == max_parallel_calls` [`8`], masks `24` as well so only `{13}` remains). Eliminates post-tool trailing prose at generation time. On `24` -> `IN_TOOL`; on `13` -> end of tool turn.
   - `IN_REPLY` (entered on first content token after `POST_THINK`): allows `tok_id >= 64` and `{13: <|assistant_end|>}` (masks `16, 17, 24, 25`). On `13` -> end of final turn.
2. **Special-Token-Exempt Penalties**: Apply repetition/presence penalties strictly to `tok_id >= 64`.
3. **Temperature**, **Top-K**, and **Top-P (Nucleus)** filtering.

**Protocol Boundary and Parallel-Tool Guards (`format_chat_prompt.py`, `parse_tool_calls.py`, `run_tool_loop.py`)**:
- Encode all untrusted user prompts and tool-output payloads via `encode_plain_text.py` (`tokenizer.encode_special_tokens = True`, `tokenizer.encode(text, add_special_tokens=False).ids`, and `assert all(t >= 64)`).
- On tool turns, ingest the sampled token `13` (`<|assistant_end|>`) into the KV cache before prefilling `<|output_start|>` so the cache preserves the exact EBNF turn boundary.
- Cap `max_parallel_calls = 8` per tool turn and `max_tool_rounds = 8` per user turn; abort on consecutive identical tool calls.
- Emit a 1:1 per-call error envelope `<|output_start|>{"id": ..., "name": ..., "status": "error", "error": ...}<|output_end|>` for any malformed or failing call inside a $K$-call parallel batch so output count always matches $K$.
- Roll back `cache.cache_seqlens` cleanly to the unclosed tag/turn start if `max_new_tokens` or `max_seq_len` hits mid-`<|think_start|>`, mid-`<|tool_start|>`, or inside `AFTER_TOOL_END` before `<|assistant_end|>`.

### 6.3 Complete 4-Stage CLI and Two Zero-RCE Offline Sandbox Tools

`python -m ai_training.cli` exposes `train` and `infer`, and `scripts/train_tokenizer.py` exposes BPE tokenizer training:

- `train`:
  `--stage pretrain|midtrain|sft` `--scale <preset>` `--mix-config <path>` `--tokenizer <path>` `--output-dir <dir>` `--max-tokens <int>` `--max-steps <int>` `--seq-len <int>` `--optimizer muon-adamw|adamw` `--export-dtype bf16|f32` `--init-from <dir>` `--resume <dir>` `--grad-checkpointing` / `--no-grad-checkpointing` (`default=None`, auto `True` at `seq_len >= 8192`).
  `TrainConfig` and `cmd_train.py` enforce `seq_len > 0 and seq_len % 32 == 0`. `--init-from` performs weight-only stage handoff via `load_safetensors_model(model, path, target_dtype="f32")` (`Pretrain -> Mid-Train -> SFT`, fresh optimizer and `step = 0`), whereas `--resume` performs intra-stage full state + cursor resume (mutually exclusive with `--init-from`).
- `infer`:
  `--checkpoint <dir>` `--tokenizer <path>` `--prompt <str>` `--no-think` `--tools` `--max-new-tokens <int>`.
- Tokenizer CLI (`scripts/train_tokenizer.py`, wiring `ai_training/tokenizer/train_bpe_tokenizer.py`):
  `python scripts/train_tokenizer.py --input <path> --output artifacts/tokenizer.json [--vocab-size 65536]`.

Offline tool execution ships **2 zero-RCE deterministic tools** in `ai_training/sandbox/` with standardized wire tool names **`"calculator"`** and **`"lookup_fixture"`**. `dispatch_tool_call.py` owns the single `try/except -> JSON error envelope` boundary around both `eval_calculator.py` and `lookup_fixture.py` (keeping `eval_calculator.py` shallow `<= 3` nesting and avoiding duplicate envelope logic):
1. `"calculator"` (`eval_calculator.py`): Pure Python `ast.parse` evaluator allowing arithmetic nodes only (`+`, `-`, `*`, `/`, `//`, `%`, `**`, unary `+/-`, numeric literals); caps input string length `<= 256` chars, `<= 64` AST nodes, `|exp| <= 100`, enforces `abs(val) <= 1e18` after EVERY evaluated AST node, explicitly rejects `bool`, `complex`, `NaN`, and `Inf`, and raises standard arithmetic/validation exceptions caught by `dispatch_tool_call.py` into structured JSON error envelopes; zero `eval`/`exec`.
2. `"lookup_fixture"` (`lookup_fixture.py`): Deterministic in-memory fixture lookup covering weather queries, offline docs/search entries, and explicit error-recovery cases.

### 6.4 Pickle-Free Checkpoint Contract (Atomic Persistence)

- **Export / Inference Checkpoint Directory**:
  - `model.safetensors`: Flat `fire.safetensors.save_file` storing `bf16` weights (or `f32` via `--export-dtype f32`) plus `expert_bias` buffers ALWAYS persisted in **`f32`**, omitting `lm_head.weight` when `tie_word_embeddings == True` and omitting all derived caches (`tri_prefix`, RoPE `cos`/`sin`). Written atomically via temp file + `os.replace`. `load_safetensors_model(model, path, target_dtype)` always preserves `expert_bias` in `"f32"` and casts trainable weights explicitly to `target_dtype` (`"f32"` for `--init-from` and Gate 5 `f32` parity; `act_dtype` for inference).
  - `config.json`: `dataclasses.asdict(model_cfg)` plus `schema_version = 1` and `special_token_version = 1`. Written atomically via temp file + `os.replace`.
  - `tokenizer.json`: Portable HuggingFace Rust tokenizer artifact.
- **Training Resume Checkpoint Directory**:
  - `checkpoint_step_NNNNNN.safetensors`: Single `fire.save` Safetensors manifest bundle holding `f32` model weights, `f32` `expert_bias` buffers, `adamw_opt.state_dict()`, plain `muon_state` `dict[str, Tensor]`, `scaler.state_dict()` (`DynamicScaler`), step/scheduler scalars (including `warmup_steps`), and plain dict `dataclasses.asdict(cfg)` (never raw `@dataclass` instances). Written atomically FIRST via temp file + `os.replace`.
  - `dataloader_cursor_step_NNNNNN.json`: `{"step": int, "mixer_rng_state": ..., "sources": {"<source_id>": {"shard_idx": int, "row_group": int, "row_offset": int}}}`, stamped with `cursor_state["step"] = step` by `save_train_checkpoint.py` and written atomically SECOND via temp file + `os.replace` so crash preemption never invalidates prior step-versioned checkpoints. On `--resume <dir>`, `load_train_checkpoint.py` selects the highest step `N` having BOTH `checkpoint_step_NNNNNN.safetensors` and `dataloader_cursor_step_NNNNNN.json` present, loads the paired files, and asserts `cursor["step"] == ckpt["step"]`.

## 7. Modular Repository Layout and Google Colab GPU Verification

### 7.1 Strictly Rule-2-Compliant Repository Tree (`57` Package Files + `9` Scripts + `9` Tests; `75` Total)

Every package directory under `ai_training/`, `scripts/hygiene/`, and `scripts/colab/` contains a minimal `__init__.py` (`0` functions, `0` classes), omitted below for brevity. Every listed `.py` module (other than `__main__.py`) defines `<= 1` top-level `def` or approved `class` in `<= 120` lines with `<= 3` nesting depth.

```text
ai-training/
|-- AGENTS.md, FEATURE-MAP.md, pyproject.toml, .gitignore
|-- configs/mixes/                   # Declarative JSON mixes: pretrain_{en_code,en_id}, midtrain_{en_code,en_id}, sft_default (.json)
|-- docs/specs/2026-12-31-ai-training-framework-design.md
|-- ai_training/                     # 57 files (56 operational modules + __main__.py, runtime code only)
|   |-- types/                       # 5 frozen @dataclass schemas
|   |   |-- model_config.py          # class ModelConfig
|   |   |-- train_config.py          # class TrainConfig
|   |   |-- mix_config.py            # class MixConfig
|   |   |-- kv_cache_state.py        # class KVCacheState
|   |   `-- special_tokens.py        # class SpecialTokenTable
|   |-- configs/                     # 3 preset & JSON mix loaders
|   |   |-- get_scale_preset.py      # def get_scale_preset(scale)
|   |   |-- get_smoke_preset.py      # def get_smoke_preset(variant)
|   |   `-- load_mix_config.py       # def load_mix_config(path)
|   |-- tokenizer/                   # 2 tokenizer & literal-bypass encode modules
|   |   |-- train_bpe_tokenizer.py   # def train_bpe_tokenizer(...)
|   |   `-- encode_plain_text.py     # def encode_plain_text(tokenizer, text)
|   |-- data/                        # 11 streaming, packing, FIM, SFT validation & encoding modules
|   |   |-- iter_parquet_source.py   # def iter_parquet_source(...)
|   |   |-- stream_mix_rows.py       # def stream_mix_rows(...)
|   |   |-- pack_bos_sequences.py    # def pack_bos_sequences(...)
|   |   |-- apply_fim_transform.py   # def apply_fim_transform(...)
|   |   |-- normalize_sft_record.py  # def normalize_sft_record(...)
|   |   |-- validate_tool_args.py    # def validate_tool_args(...)
|   |   |-- validate_tool_turn.py    # def validate_tool_turn(...)
|   |   |-- validate_sft_turns.py    # def validate_sft_turns(...)
|   |   |-- validate_sft_record.py   # def validate_sft_record(...)
|   |   |-- encode_sft_turn.py       # def encode_sft_turn(...)
|   |   `-- encode_sft_conversation.py # def encode_sft_conversation(...)
|   |-- model/                       # 8 fire.nn.Module classes & pure helpers
|   |   |-- build_rope_cache.py      # def build_rope_cache(...)
|   |   |-- compute_param_counts.py  # def compute_param_counts(cfg)
|   |   |-- gqa_attention.py         # class GQAAttention(fire.nn.Module)
|   |   |-- dense_swiglu.py          # class DenseSwiGLU(fire.nn.Module)
|   |   |-- fine_grained_moe.py      # class FineGrainedMoE(fire.nn.Module)
|   |   |-- transformer_block.py     # class TransformerBlock(fire.nn.Module)
|   |   |-- llm_model.py             # class FireLLM(fire.nn.Module)
|   |   `-- compute_token_loss.py    # def compute_token_loss(...)
|   |-- optim/                       # 5 pure functional Muon + AdamW helpers
|   |   |-- partition_params.py      # def partition_params(model, optimizer)
|   |   |-- newton_schulz5.py        # def newton_schulz5(g, steps=5, compute_dtype="f32")
|   |   |-- step_muon_group.py       # def step_muon_group(...)
|   |   |-- update_expert_bias.py    # def update_expert_bias(...)
|   |   `-- wsd_lr_schedule.py       # def wsd_lr_schedule(...)
|   |-- checkpoint/                  # 4 Safetensors export & atomic resume modules
|   |   |-- save_safetensors_model.py # def save_safetensors_model(...)
|   |   |-- load_safetensors_model.py # def load_safetensors_model(model, path, target_dtype)
|   |   |-- save_train_checkpoint.py # def save_train_checkpoint(...)
|   |   `-- load_train_checkpoint.py # def load_train_checkpoint(...)
|   |-- trainer/                     # 4 modular single-GPU training runners
|   |   |-- setup_train_runtime.py   # def setup_train_runtime(...)
|   |   |-- build_stage_batches.py   # def build_stage_batches(...)
|   |   |-- run_train_step.py        # def run_train_step(...)
|   |   `-- run_training_stage.py    # def run_training_stage(...)
|   |-- inference/                   # 8 linear KV-cache, 5-state FSM & tool-loop modules
|   |   |-- allocate_kv_cache.py     # def allocate_kv_cache(...)
|   |   |-- format_chat_prompt.py    # def format_chat_prompt(...)
|   |   |-- apply_allowlist_and_penalties.py # def apply_allowlist_and_penalties(...)
|   |   |-- sample_next_token.py     # def sample_next_token(...)
|   |   |-- decode_next_token.py     # def decode_next_token(...)
|   |   |-- parse_tool_calls.py      # def parse_tool_calls(...)
|   |   |-- generate_turn.py         # def generate_turn(...)
|   |   `-- run_tool_loop.py         # def run_tool_loop(...)
|   |-- sandbox/                     # 3 zero-RCE offline tool modules
|   |   |-- dispatch_tool_call.py    # def dispatch_tool_call(...)
|   |   |-- eval_calculator.py       # def eval_calculator(...)
|   |   `-- lookup_fixture.py        # def lookup_fixture(...)
|   `-- cli/                         # 4 CLI files (__main__.py + 3 dispatchers)
|       |-- __main__.py              # Invokes cli_main() (0 defs/classes)
|       |-- cli_main.py              # def cli_main(argv=None)
|       |-- cmd_train.py             # def cmd_train(args)
|       `-- cmd_infer.py             # def cmd_infer(args)
|-- scripts/                         # 9 script modules
|   |-- hygiene/check_ast_rules.py   # def check_ast_rules(path)
|   |-- hygiene/check_text_rules.py  # def check_text_rules(path)
|   |-- colab/check_cuda_dense.py    # def check_cuda_dense(...)
|   |-- colab/check_cuda_moe.py      # def check_cuda_moe(...)
|   |-- colab/check_cuda_checkpoint.py # def check_cuda_checkpoint(...)
|   |-- colab/check_cuda_infer.py    # def check_cuda_infer(...)
|   |-- check_hygiene.py             # def check_hygiene()
|   |-- colab_verify.py              # def colab_verify() (sole Colab entrypoint)
|   `-- train_tokenizer.py           # def train_tokenizer_cli()
`-- tests/                           # 9 single-invariant test modules
    |-- test_meta_scaling.py         # def test_meta_scaling()
    |-- test_dense_smoke.py          # def test_dense_smoke()
    |-- test_moe_smoke.py            # def test_moe_smoke()
    |-- test_sft_validator.py        # def test_sft_validator()
    |-- test_sft_masking.py          # def test_sft_masking()
    |-- test_checkpoint_roundtrip.py # def test_checkpoint_roundtrip()
    |-- test_kv_inference.py         # def test_kv_inference()
    |-- test_fsm_tool_loop.py        # def test_fsm_tool_loop()
    `-- test_tool_sandbox.py         # def test_tool_sandbox()
```

### 7.2 Constitution Compliance and Rule 5 Gate Summary

- **Zero `AGENTS.md` Changes**: Pure functional `Muon + AdamW` preserves Rule 2 verbatim with zero optimizer-class exemptions.
- **`.gitignore` Verified Clean**: `.gitignore` already root-anchors `/data/`, `/datasets/`, `/checkpoints/`, `/runs/`, `/outputs/`, and `/artifacts/`, keeping `ai_training/data/` and `ai_training/checkpoint/` tracked while excluding local runtime artifacts.
- **Packaging (`pyproject.toml`)**: Sets `requires-python = ">=3.10"` and `dependencies = ["fire-ai>=0.2.0b6", "tokenizers>=0.19.1,<1.0", "pyarrow", "huggingface_hub"]` (`0.2.0b6` is a PEP 440 pre-release on PyPI, so `>=0.2.0b6` enables out-of-the-box `pip install -e .` and `uv pip install -e .` resolution without `--pre`; capping `tokenizers` at `<1.0` locks onto the stable `0.23.x` line on both local machines and Google Colab because `tokenizers 1.0.x` removed `Tokenizer.encode`, removed the `encode_special_tokens` instance property, and omits Python `BpeTrainer`), installed locally and on Colab via `pip install -e .`.
- **Rule 5 Contracts Submitted for Approval** (verbatim match with Section 6.3):
  1. `train` CLI flags: `--stage pretrain|midtrain|sft`, `--scale <preset>`, `--mix-config <path>`, `--tokenizer <path>`, `--output-dir <dir>`, `--max-tokens <int>`, `--max-steps <int>`, `--seq-len <int>`, `--optimizer muon-adamw|adamw`, `--export-dtype bf16|f32`, `--init-from <dir>`, `--resume <dir>`, `--grad-checkpointing / --no-grad-checkpointing`.
  2. `infer` CLI flags: `--checkpoint <dir>`, `--tokenizer <path>`, `--prompt <str>`, `--no-think`, `--tools`, `--max-new-tokens <int>`; plus `scripts/train_tokenizer.py --input <path> --output artifacts/tokenizer.json [--vocab-size 65536]`.
  3. `0..63` special-token table, `tokenizer.encode_special_tokens = True` + `tokenizer.encode(text, add_special_tokens=False).ids` + `assert all(t >= 64)` literal-bypass guard, `mode: think`/`mode: no_think` header, `len(reply.strip()) > 0` final-reply guard, and fixed EBNF wire format (`turn ::= user_msg (assistant_tool_turn tool_output_block)* assistant_final_turn`).
  4. Atomic `model.safetensors` (`f32` `expert_bias`, zero derived caches, loaded via explicit `load_safetensors_model(model, path, target_dtype)`) + `checkpoint_step_NNNNNN.safetensors` (`DynamicScaler` state, written atomically first) + `dataloader_cursor_step_NNNNNN.json` (written atomically second, `cursor["step"] == ckpt["step"]`) schemas.
  5. Unified Dense+MoE `FireLLM` (strict `weight.dtype` vs `act_dtype` dispatch, zero-host-fallback `no_grad` `topk` + `F.embedding` permute/unpermute) + calibrated functional `Muon + AdamW` + `DynamicScaler` overflow-skip architecture.

### 7.3 Google Colab GPU Verification (`scripts/colab_verify.py`)

`scripts/colab_verify.py` is the sole Colab verification entrypoint. Single-block dense and MoE verification fits on a 16 GB T4 (full `1b` `16K` and `1b-moe` training require 24 GB L4+). After all local gates pass and commits are pushed:

```bash
git clone https://github.com/Mesosfer-AI/ai-training.git && cd ai-training
pip install -q -e .
python scripts/colab_verify.py
```

`scripts/colab_verify.py` invokes `scripts/colab/{check_cuda_dense,check_cuda_moe,check_cuda_checkpoint,check_cuda_infer}.py` and emits a JSON pass/fail report covering:
1. **Zero-PyTorch & Meta Parity**: Asserts `torch` is absent from `sys.modules`, CUDA device `0` resolves via `fire`, and all 8 `--scale` presets match Section 3.4 Total and Active counts on `device="meta"`.
2. **Dense CUDA, SWA Boundary & Telemetry (`scripts/colab/check_cuda_dense.py`)**: Calls `fire.reset_execution_stats()` immediately before running `tiny` (`head_dim=128`), a single-block `1b` forward/backward (`f32` `F.linear_cross_entropy`, `DynamicScaler`, `fire.nn.utils.clip_grad_norm_`, calibrated `Muon + AdamW` step), and an explicit SWA boundary check (`T=128, window_size=64`), asserting `cpu_fallback_ops == 0`, `0` NaN/Inf gradients, and reporting VRAM via `fire.memory_stats("cuda:0")`.
3. **MoE CUDA, Zero-Token Expert, Overflow-Skip & Grad-Checkpointing Parity (`scripts/colab/check_cuda_moe.py`)**: Calls `fire.reset_execution_stats()` immediately before running a single-block `1b-moe` (`E_r=32, E_s=2, K=4, d_moe=512`) forward/backward with `no_grad` `topk`, `(order.to(dtype="f32") / float(K)).floor().to(dtype="i32")`, `F.embedding` permute/unpermute, 3D `F.grouped_mm`, returned pad-masked `load_counts`, zero-centered `expert_bias` update, an explicit **zero-token expert case** (at least one expert routed `0` tokens), a CUDA SFT gradient check verifying sensitivity strictly to `mask == 1` positions, a **synthetic overflow-skip (`is_finite == False`) + clean next-step recovery check** explicitly constructing `DynamicScaler(..., enabled=True)`, and a **`grad_checkpointing=True` vs `False` parity check** (dtype-appropriate `allclose` on CUDA `bf16`/`f16` gradients + exact equality on single-counted `load_counts`), asserting **`cpu_fallback_ops == 0`** and `0` NaN/Inf gradients.
4. **Checkpoint Export/Reload Parity (`scripts/colab/check_cuda_checkpoint.py`)**: (a) Saves `--export-dtype f32` `model.safetensors` (confirming tied `lm_head.weight` omission, `f32` `expert_bias` persistence, and zero derived caches) and reloads via `load_safetensors_model(model, path, target_dtype="f32")` asserting `max_abs_diff == 0.0`; (b) saves `--export-dtype bf16`, verifies `bf16` weights + `f32` `expert_bias` on disk, and reloads to runtime `act_dtype` (`bf16` on SM80+, `f16` on SM75) with `f32` `expert_bias` executing via `F.linear`/`F.embedding`.
5. **KV-Cache, FSM & Tool-Loop Verification (`scripts/colab/check_cuda_infer.py`)**: Executes linear KV-cache prefill (`h_final[:, -1:, :]` -> `lm_head` -> `f32`) and decode with overflow guard, token `13` KV ingestion before `<|output_start|>`, mid-tag/`AFTER_TOOL_END` rollback, 5-state FSM allowlist masking, and a 2-tool (`"calculator"` + `"lookup_fixture"`) offline loop.

## 8. Deterministic Verification Gates (Rule 3)

Run `pip install -e .` locally so `ai_training` resolves without path hacks. No change may be declared complete or pushed until Gates 1-4 pass locally after the final edit; Gate 5 executes on Colab after `git pull`.

| Gate | Command | Deterministic Pass Criteria |
| :--- | :--- | :--- |
| **Gate 1: Hygiene & Modularity** | `python scripts/check_hygiene.py` | Exit `0`: every `.py` file passes `<= 120` lines, `<= 3` nesting depth, `<= 1` top-level `def` or approved `class` (`0` in `__init__.py`), `<= 1` 1-line comment, zero decorative ASCII banners, and zero banned framework imports. |
| **Gate 2: Meta-Device Scaling** | `python tests/test_meta_scaling.py` | Exit `0`: `device="meta"` 0-byte instantiation succeeds for all 8 `--scale` presets; Total and Active counts match Section 3.4 with `diff == 0`; remainder-safe meta `offs[-1] == N * K`; forward meta shapes match `[B, T, D]`. |
| **Gate 3: CPU Micro-Smoke** | `python tests/test_dense_smoke.py` `python tests/test_moe_smoke.py` `python tests/test_sft_validator.py` `python tests/test_sft_masking.py` `python tests/test_checkpoint_roundtrip.py` `python tests/test_kv_inference.py` `python tests/test_fsm_tool_loop.py` `python tests/test_tool_sandbox.py` | Exit `0` across `smoke-dense` and `smoke-moe` (`dim=64, layers=2, V=512`): (1) finite forward shapes and zero-token expert handling, (2) SFT normalization/validation (`len(reply.strip()) > 0`, flat args, `validate_tool_turn`, role DFA), `tokenizer.encode_special_tokens = True` + `encode(..., add_special_tokens=False).ids` injection tests, and pre-shifted `T % 32 == 0` `mask=0/1` invariants, (3) CPU-counted prefetch backward + synthetic overflow-skip (`is_finite == False`) & next-step recovery explicitly constructing `DynamicScaler(..., enabled=True)` + `grad_checkpointing=True` vs `False` parity (exact equality on CPU `f32` gradients and single-counted `load_counts`) + `fire.nn.utils.clip_grad_norm_` + calibrated `Muon + AdamW` + zero-centered `expert_bias` with `0` NaN/Inf, (4) atomic `model.safetensors` (`f32` `expert_bias`, `target_dtype` reload) + resume bundle + `dataloader_cursor_step_NNNNNN.json` (`step` parity) deterministic round-trip, and (5) CPU `f32` `F.flash_attn_with_kvcache` parity, overflow guard, token `13` ingestion, mid-tag/`AFTER_TOOL_END` rollback (`test_kv_inference.py`), 5-state FSM allowlist + 2-tool loop + injection defense (`test_fsm_tool_loop.py`), and hardened `"calculator"` & `"lookup_fixture"` dispatch (`test_tool_sandbox.py`). |
| **Gate 4: Feature-Map & Repo Hygiene** | `git status --short` | `FEATURE-MAP.md` matches all CLI entrypoints, stages, and `--scale` flags; zero secrets, `.env`, `.parquet`, `.jsonl`, or `.safetensors` files are staged or untracked in tracked trees. |
| **Gate 5: Live Colab GPU** | `python scripts/colab_verify.py` (Colab T4/L4/A100 after `git pull` and `pip install -q -e .`) | Exit `0`: `torch` absent, `cpu_fallback_ops == 0` after `fire.reset_execution_stats()` in both `check_cuda_dense.py` and `check_cuda_moe.py` (including zero-token expert, synthetic `DynamicScaler(..., enabled=True)` overflow-skip + recovery, and `grad_checkpointing=True` vs `False` parity using dtype-appropriate `allclose` on CUDA `bf16`/`f16` gradients plus exact equality on `load_counts`), SWA `T=128, window_size=64` passes, `fire.memory_stats("cuda:0")` reported, finite 3D MoE gradients, `check_cuda_checkpoint.py` passes `--export-dtype f32` (`target_dtype="f32"`, `max_abs_diff == 0.0`) + `--export-dtype bf16` (`bf16` disk + `act_dtype` reload with `f32` `expert_bias` via `F.linear`/`F.embedding`), and `check_cuda_infer.py` passes KV-cache + overflow guard + 5-state FSM + 2-tool loop. |

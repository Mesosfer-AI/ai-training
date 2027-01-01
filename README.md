# ai-training

Modular, deterministic 4-stage Python LLM training, stage evaluation, and lightweight test-inference framework built exclusively on [Fire](https://github.com/Mesosfer-AI/fire) (`fire-ai`, `import fire`).

Repository: `https://github.com/Mesosfer-AI/ai-training`

## Overview and Target Capabilities

`ai-training` runs one coherent model architecture (`FireLLM`), special-token protocol (`0..63`), and pickle-free `Safetensors` checkpoint contract across four pipeline stages:

```text
Pretrain -> Mid-Train (Annealing) -> SFT -> Lightweight Test Inference
```

Models trained with this framework target three capabilities under a single chat, reasoning, and tool-calling wire format:

1. **General QA and Controlled Reasoning**: Direct answers and explicit reasoning traces switched by a system header (`mode: think` emitting `<|think_start|>...<|think_end|>` before the visible reply, vs `mode: no_think` emitting the empty-think anchor `<|think_start|><|think_end|>`).
2. **Multi-Turn Tool Use and Function Calling (MCP)**: Structured JSON tool declarations (`<|tool_def_start|>...<|tool_def_end|>`), parallel multi-call turns (`<|tool_start|>...<|tool_end|>`), sandboxed tool-output ingestion (`<|output_start|>...<|output_end|>`), and tool-abstention calibration when no tool call is warranted.
3. **Software Engineering and Coding**: Prefix-Suffix-Middle (PSM) and Suffix-Prefix-Middle (SPM) Fill-in-the-Middle (`FIM`) code pretraining and annealing (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`) followed by verified multi-turn coding SFT trajectories.

## Built Exclusively on Fire (`fire-ai`, `import fire`)

[Fire](https://github.com/Mesosfer-AI/fire) (`fire-ai>=0.2.0b6` on PyPI, imported as `import fire`) is the sole deep learning framework in this repository.

Under the Fire-First Rule ([AGENTS.md](AGENTS.md), Rule 1), competing deep learning engines (`torch`, `jax`, `tensorflow`, `candle`, `mlx`, `onnxruntime`, `llama-cpp-python`) are strictly prohibited across source files, tests, scripts, and dependencies. `pyproject.toml` declares only four dependencies: `fire-ai>=0.2.0b6`, `tokenizers>=0.19.1,<1.0`, `pyarrow`, and `huggingface_hub`. Compliance is enforced statically by `scripts/check_hygiene.py` and verified at runtime on CUDA by `scripts/colab_verify.py` (`torch_absent == True` and `cpu_fallback_ops == 0`).

Concrete `fire-ai` execution primitives wired into `FireLLM` and the trainer:

- **Fused Core and MoE Ops (`fire.nn.functional` / `fire.F`)**: `F.embedding_cast` and `F.embedding` (also used for zero-host-fallback MoE token permute/unpermute), `F.rms_norm`, `F.qkv_linear_fp32_grad`, `F.linear_fp32_grad`, unweighted `F.qk_rope_rms_norm`, FlashAttention-2 `F.scaled_dot_product_attention` (training), Split-K `F.flash_attn_with_kvcache` (KV-cache decoding), 3D ragged MoE `F.grouped_mm`, and chunked `f32` `F.linear_cross_entropy` (`chunk_size=512`).
- **Optimization and Explicit Mixed Precision**: Hybrid functional quintic Newton-Schulz-5 `Muon` (2D hidden matrices: `w_q`, `w_k`, `w_v`, `w_o`, dense `w_gate_up`/`w_down`, and shared MoE `shared_w_gate_up`/`shared_w_down`) paired with `fire.optim.AdamW` (embeddings, untied `lm_head`, 1D norms, `w_gate`, `w_router`, and 3D MoE experts). Master weights remain in `f32`, activations run in `bf16` (SM80+) or `f16` + `fire.amp.DynamicScaler` (SM75) with explicit dtype dispatch (no `fire.autocast`), gradient clipping uses `fire.nn.utils.clip_grad_norm_`, and activation checkpointing uses `fire.utils.checkpoint.checkpoint(..., preserve_rng_state=False)`.
- **Serialization and Zero-VRAM Meta Scaling**: Atomic (`os.replace`), pickle-free serialization for both model exports (`fire.safetensors.save_file`/`load_file`) and rolling training resume checkpoints (`fire.save`/`fire.load` pickle-free Safetensors bundles, zero Python `pickle`), plus 0-byte `device="meta"` instantiation and forward shape checks across all 8 presets.

## Architecture (`FireLLM`) and 4-Stage Lifecycle

### `FireLLM` Backbone

Every `--scale` preset instantiates `FireLLM` (`ai_training/model/llm_model.py`), a unified Dense SwiGLU + 3D Fine-Grained MoE decoder:

- **Attention**: Grouped-Query Attention (`head_dim=128`) with unweighted `F.qk_rope_rms_norm` (pinning unit-RMS query/key norms so every pre-softmax attention logit is mathematically bounded by `<= sqrt(128) ~= 11.31`), Qwen3 G1 sigmoid attention output gating (`w_gate`), and `3:1` interleaving of local Sliding-Window Attention (`sliding_window=2048`, `rope_theta_local=10,000`) with global attention (`rope_theta_global=1,000,000`; the final layer is always global).
- **FFN (Dense vs Fine-Grained MoE)**: Dense presets and the first `first_k_dense_layers` warm-start blocks of MoE presets use `DenseSwiGLU`; MoE layers use `FineGrainedMoE` with `num_shared_experts=2`, `32` or `64` routed 3D experts (`F.grouped_mm`), and auxiliary-loss-free `f32` `expert_bias` load balancing (zero-centered after each step and frozen during the final 10% cooldown).
- **Tokenizer and Special Tokens**: `65,536`-vocab ByteLevel BPE (`Normalizer = None`) with fixed reserved special-token IDs `0..63` (`SpecialTokenTable`, `special_token_version=1`). Every untrusted text span passes through `ai_training/tokenizer/encode_plain_text.py`, which sets `encode_special_tokens = True` and asserts `tok_id >= 64` so literal `<|...|>` strings cannot inject control tokens.

### 4-Stage Pipeline and Evaluation

1. **Stage 1 (`pretrain`)**: Default `seq_len=4096` (`T % 32 == 0`), BOS-aligned best-fit sequence packing, stochastic 50/50 PSM/SPM `fim_prob=0.4`, WSD linear warmup (`warmup_ratio=0.02`) followed by constant LR (`muon_lr=1e-3`, `adamw_lr=3e-4`).
2. **Stage 2 (`midtrain`)**: Initialized from a Stage 1 export via `--init-from`, default `seq_len=8192` (auto-enables `--grad-checkpointing` whenever `seq_len >= 8192`), `fim_prob=0.15`, linear re-warmup (`warmup_ratio=0.02`) followed by `1 - sqrt` WSD decay to `0.0` (`muon_lr=1e-3`, `adamw_lr=3e-4`).
3. **Stage 3 (`sft`)**: Initialized from a Stage 2 export via `--init-from` (which runs in-place SFT special-token warm-init via `init_sft_special_tokens`, skipped on `--resume`), default `seq_len=8192`, per-scale `sft_global_batch_tokens`, `muon_lr=8e-5`, `adamw_lr=6e-5`, `warmup_ratio=0.05` followed by a `20%` post-warmup plateau and `1 - sqrt` WSD decay to `0.0`, `fim_prob=0.0`, single-conversation turn-boundary sequences right-padded to multiples of `32`, and strict token-level loss masking (`mask=0` on system, user, and tool-output tokens; `mask=1` on think, tool-call, assistant reply, and `<|assistant_end|>` tokens).
4. **Stage 4 (`infer`)**: Single-stream `B=1` linear KV-cache decoding (`f32` on CPU, `bf16`/`f16` on CUDA), 5-state FSM allowlist masking, mode-aware sampling defaults (`temperature=0.6`/`top_p=0.95` in `think` mode, `temperature=0.7`/`top_p=0.9` in `--no-think` mode, `top_k=20`; pass `--temperature 0.0` for deterministic greedy decoding), span-scoped anti-looping penalties (`repetition_penalty=1.1`, `frequency_penalty=0.25`, reset across `<|think_end|>`, `<|tool_start|>`, `<|tool_end|>` and disabled inside tool JSON states), auto-capped `--max-think-tokens` and per-call `max_tool_tokens` (forcing `<|tool_end|>` -> `<|assistant_end|>` on runaway tool spans), consecutive malformed-JSON `duplicate_tool_call` guarding, and a deterministic offline zero-RCE tool loop supporting `calculator` and `lookup_fixture`.
5. **Stage Evaluation (`cli eval` and Checkpoint-First `--val-mix-config`)**: Standalone `python -m ai_training.cli eval` and checkpoint-aligned `--val-mix-config` training validation compute `loss`, `weighted_loss`, `ppl`, ByteLevel BPE `bpb`, early/late long-context gain and PSM FIM completion metrics (`pretrain`/`midtrain`), and `token_acc` plus 4-span token metrics (`think`, `tool_call`, `reply`, `boundary` on `sft`). Checkpoint-aligned `--val-mix-config` validation appends JSON records to `eval_history.jsonl`, whereas standalone `python -m ai_training.cli eval` prints JSON to `stdout` and optionally writes it to `--output-json`.

## Scaling System (`--scale`)

The `--scale` flag (default: `1b`) controls both the frozen `ModelConfig` topology (`ai_training/configs/get_scale_preset.py`) and the `95% Train : 5% Validation` (`19 : 1`) Chinchilla+ (`pretrain_tokens >= 20 * total_params`) token budgets and global batch sizes (`ai_training/configs/get_scale_data_budget.py`).

All 8 production presets share `vocab_size=65,536`, `head_dim=128`, `swa_ratio=3`, `sliding_window=2048`, `rope_theta_local=10,000`, `rope_theta_global=1,000,000`, `attn_output_gate=True`, and unweighted `qk_norm=True`.

### Table 1: Model Topology Presets

| `--scale` | Type | Total Params | Active Params | Layers | `dim` | `n_heads / n_kv_heads` | FFN / MoE Config (`d_ff`, `first_k_dense_layers`, `E_routed + E_shared`, `top_k`, `d_moe`) | `tie_word_embeddings` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` | Dense | `19,927,296` (`19.93M`) | `19,927,296` (`19.93M`) | `4` | `256` | `2 / 1` | `d_ff=768` | `True` |
| `1b` (default) | Dense | `1,005,275,136` (`1.005B`) | `1,005,275,136` (`1.005B`) | `20` | `2048` | `16 / 4` | `d_ff=5376` | `True` |
| `3b` | Dense | `3,022,138,368` (`3.022B`) | `3,022,138,368` (`3.022B`) | `28` | `3072` | `24 / 8` | `d_ff=8192` | `True` |
| `7b` | Dense | `6,916,673,536` (`6.917B`) | `6,916,673,536` (`6.917B`) | `32` | `4096` | `32 / 8` | `d_ff=12800` | `False` |
| `14b` | Dense | `13,891,752,960` (`13.892B`) | `13,891,752,960` (`13.892B`) | `40` | `5120` | `40 / 8` | `d_ff=17408` | `False` |
| `1b-moe` | MoE | `1,156,359,168` (`1.156B`) | `319,595,520` (`319.60M`) | `20` | `1024` | `8 / 4` | `d_ff=3072`, `first_k_dense_layers=1`, `32 + 2`, `top_k=4`, `d_moe=512` | `True` |
| `3b-moe` | MoE | `3,039,634,944` (`3.040B`) | `760,555,008` (`760.56M`) | `24` | `1536` | `12 / 4` | `d_ff=4096`, `first_k_dense_layers=1`, `32 + 2`, `top_k=4`, `d_moe=768` | `True` |
| `8b-moe` | MoE | `8,178,878,464` (`8.179B`) | `1,610,598,400` (`1.611B`) | `28` | `2048` | `16 / 4` | `d_ff=5632`, `first_k_dense_layers=4`, `64 + 2`, `top_k=6`, `d_moe=768` | `False` |

### Table 2: 95:5 Stage Token Budgets and Global Batch Sizes

| `--scale` | `global_batch_tokens` | `sft_global_batch_tokens` | Pretrain (95% Train / 5% Val) | Mid-Train (95% Train / 5% Val) | SFT (95% Train / 5% Val) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` | `65,536` | `16,384` | `437M` / `23M` | `57M` / `3M` | `19M` / `1M` |
| `1b` | `524,288` | `32,768` | `24.7B` / `1.3B` | `2.85B` / `150M` | `57M` / `3M` |
| `3b` | `1,048,576` | `65,536` | `72.2B` / `3.8B` | `8.55B` / `450M` | `114M` / `6M` |
| `7b` | `2,097,152` | `131,072` | `171B` / `9B` | `19B` / `1B` | `190M` / `10M` |
| `14b` | `4,194,304` | `196,608` | `342B` / `18B` | `38B` / `2B` | `285M` / `15M` |
| `1b-moe` | `524,288` | `32,768` | `28.5B` / `1.5B` | `3.42B` / `180M` | `57M` / `3M` |
| `3b-moe` | `1,048,576` | `65,536` | `76B` / `4B` | `8.55B` / `450M` | `114M` / `6M` |
| `8b-moe` | `2,097,152` | `131,072` | `190B` / `10B` | `20.9B` / `1.1B` | `190M` / `10M` |

### Single-GPU VRAM Guidance and 0-Byte Meta Verification

v1 targets single-GPU training (multi-GPU `DDP`/`FSDP` is planned for v2):

- `tiny`: `< 4 GB` VRAM even at `--micro-batch-size 8` without gradient checkpointing.
- `1b`: `~12.6 GB` static `muon-adamw` memory (`f32` weights + `f32` grads + optimizer state); fits a 16 GB T4 at `4K-8K` context with `--micro-batch-size 1` and `--grad-checkpointing`, or a 24 GB L4 at `16K` context.
- `1b-moe`: `~18.0 GB` static memory (3D routed experts carry 2-moment AdamW state), requiring a 24 GB L4 or larger GPU for full-model training.
- `3b`, `7b`, `14b`, `3b-moe`, `8b-moe`: target high-VRAM GPUs in v1 while awaiting multi-GPU `DDP`/`FSDP` in v2.

Verify exact parameter counts, tensor shapes, and 95:5 token budgets across all 8 presets on any CPU machine with 0 bytes of GPU VRAM:

```bash
python tests/test_meta_scaling.py
python tests/test_scale_data_budget.py
```

## How to Run Training, Evaluation, and Test Inference

### Installation

Requires `Python >= 3.10`.

```bash
git clone https://github.com/Mesosfer-AI/ai-training.git
cd ai-training
pip install -e .
```

You can also install with `uv pip install -e .`. `fire-ai>=0.2.0b6` resolves directly from PyPI without needing `--pre`, and `tokenizers>=0.19.1,<1.0` stays on the pre-1.0 (`0.x`) API line (avoiding breaking `1.0.x` API removals).

### Step 0: Curate 95:5 Benchmark-Clean Dataset and Train Tokenizer

Stream, filter, deduplicate, split (`95%` train / `5%` val), write localized mix files to `data/mixes/*.json`, and train the Stage 1 `65,536`-vocab BPE tokenizer in one resumable command:

```bash
python scripts/prepare_dataset.py \
  --scale 1b \
  --lang en_id \
  --stages all \
  --data-dir data \
  --tokenizer-out artifacts/tokenizer.json
```

Useful options and guarantees:

- Use `--scale tiny` (optionally with `--budget-ratio 0.05`) for fast end-to-end smoke runs, or `--lang en_code` for the English + Code mixture profile.
- Curation is crash-resumable via atomic `_COMPLETE.json` + `.bin` state checkpoints, enforces cross-stage `pretrain -> midtrain` Bloom deduplication, excludes benchmark/non-train splits (`test`, `val`, `validation`, `dev`, `eval`, `bench`, `benchmark`, plus `mceval`, `mmlu`, `humaneval`, `mbpp`, `gsm8k_test`, `belebele`, `xcopa`, `xnli`, `flores`), samples BPE training text strictly from Stage 1 train shards, and writes localized mix JSONs to `data/mixes/*.json`.
- To train a standalone ByteLevel BPE tokenizer from local UTF-8 text files:

```bash
python scripts/train_tokenizer.py \
  --input path/to/corpus.txt \
  --output artifacts/tokenizer.json \
  --vocab-size 65536
```

### Step 1: Stage 1 Pretraining

```bash
python -m ai_training.cli train \
  --stage pretrain \
  --scale 1b \
  --mix-config data/mixes/pretrain_en_id.json \
  --val-mix-config data/mixes/val_pretrain_en_id.json \
  --tokenizer artifacts/tokenizer.json \
  --output-dir runs/s1_pretrain \
  --micro-batch-size 4 \
  --save-every-steps 100
```

- When both `--max-tokens` and `--max-steps` are omitted, `--max-tokens` defaults automatically from `get_scale_data_budget(scale)["pretrain_tokens"]` (`24.7B` for `1b`). Adjust `--micro-batch-size` for your GPU VRAM (for example `--micro-batch-size 1 --grad-checkpointing` on a 16 GB T4), keeping `micro_batch_size * seq_len <= global_batch_tokens`.
- Rolling checkpoints (`checkpoint_step_NNNNNN.safetensors` + `dataloader_cursor_step_NNNNNN.json`) allow exact intra-stage crash recovery via `--resume runs/s1_pretrain`.
- When `--val-mix-config` is set, Checkpoint-First validation runs immediately after each rolling checkpoint save and final step, logging `val_loss`, `val_bpb`, and `val_ppl` to `stderr` and appending structured records to `runs/s1_pretrain/eval_history.jsonl`.

### Step 2: Stage 2 Mid-Training (Annealing)

```bash
python -m ai_training.cli train \
  --stage midtrain \
  --scale 1b \
  --init-from runs/s1_pretrain \
  --mix-config data/mixes/midtrain_en_id.json \
  --val-mix-config data/mixes/val_midtrain_en_id.json \
  --tokenizer artifacts/tokenizer.json \
  --output-dir runs/s2_midtrain \
  --micro-batch-size 1 \
  --save-every-steps 100
```

Stage 2 defaults to `seq_len=8192` (auto-enabling `--grad-checkpointing`), `fim_prob=0.15`, `2%` linear re-warmup, `1 - sqrt` WSD decay to `0.0`, and `get_scale_data_budget(scale)["midtrain_tokens"]` when `--max-tokens` and `--max-steps` are omitted.

### Step 3: Stage 3 Supervised Fine-Tuning (SFT)

```bash
python -m ai_training.cli train \
  --stage sft \
  --scale 1b \
  --init-from runs/s2_midtrain \
  --mix-config data/mixes/sft_default.json \
  --val-mix-config data/mixes/val_sft_default.json \
  --tokenizer artifacts/tokenizer.json \
  --output-dir runs/s3_sft \
  --micro-batch-size 1 \
  --save-every-steps 100
```

Stage 3 defaults to `muon_lr=8e-5`, `adamw_lr=6e-5`, `5%` linear warmup followed by a `20%` post-warmup plateau and `1 - sqrt` WSD decay to `0.0`, and automatically warm-initializes the 14 SFT special-token rows in-place when starting from `--init-from` (not re-applied on `--resume`). It uses the smaller `sft_global_batch_tokens` from Table 2 (keep `--micro-batch-size * --seq-len <= sft_global_batch_tokens`; at default `seq_len=8192`, `--micro-batch-size` can be at most `2` on `tiny` and `4` on `1b`/`1b-moe`), applies strict token-level loss masking (`mask=0` on system, user, and tool-output spans; `mask=1` on think, tool-call, assistant reply, and `<|assistant_end|>` spans), and counts strictly non-pad (`tok != 0`) tokens against `get_scale_data_budget(scale)["sft_tokens"]`.

### Step 4: Stage Evaluation (`eval`) and Lightweight Test Inference (`infer`)

Run standalone evaluation on any exported Stage 1, 2, or 3 checkpoint:

```bash
python -m ai_training.cli eval \
  --stage sft \
  --checkpoint runs/s3_sft \
  --mix-config data/mixes/val_sft_default.json \
  --tokenizer artifacts/tokenizer.json \
  --eval-batches 4 \
  --output-json runs/s3_eval.json
```

Stage 4 `cli infer` uses mode-aware sampling defaults (`temperature=0.6`, `top_p=0.95` in `think` mode; `temperature=0.7`, `top_p=0.9` in `--no-think` mode; `top_k=20`; pass `--temperature 0.0` for deterministic greedy decoding), enables anti-looping defaults (`--repetition-penalty 1.1`, `--frequency-penalty 0.25`) with span-scoped penalty resets across `<|think_end|>`, `<|tool_start|>`, and `<|tool_end|>` (penalties are skipped inside tool JSON spans), auto-caps `--max-think-tokens` when omitted (`0` if `--max-new-tokens 0`, else `min(1024, max(max_new_tokens // (3 if --tools else 2), 1))`), auto-caps per-call `max_tool_tokens` in `run_tool_loop` (forcing `<|tool_end|>` -> `<|assistant_end|>` on runaway tool spans), and stops consecutive malformed-JSON turns via the `duplicate_tool_call` guard. Optional sampling and budget flags: `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`, `--frequency-penalty`, and `--max-think-tokens`.

Run Stage 4 KV-cache inference in reasoning mode (`mode: think`) with optional sampling overrides:

```bash
python -m ai_training.cli infer \
  --checkpoint runs/s3_sft \
  --tokenizer artifacts/tokenizer.json \
  --prompt "Explain why unweighted QK-RMSNorm bounds attention logits." \
  --max-new-tokens 128 \
  --temperature 0.7 \
  --top-p 0.9 \
  --repetition-penalty 1.1 \
  --frequency-penalty 0.25 \
  --max-think-tokens 64
```

Run Stage 4 KV-cache inference with the offline zero-RCE tool loop (`mode: no_think` + `calculator` and `lookup_fixture`):

```bash
python -m ai_training.cli infer \
  --checkpoint runs/s3_sft \
  --tokenizer artifacts/tokenizer.json \
  --prompt "Compute 6*7 and check Jakarta weather." \
  --no-think \
  --tools \
  --max-new-tokens 128
```

### Verification Gates (Local CPU and Google Colab CUDA)

Run Gates 1-4 locally before opening a PR or pushing commits for Colab GPU runs:

```bash
# Gate 1: AST modularity, line/nesting/comment caps, ASCII, and banned-import hygiene
python scripts/check_hygiene.py

# Gate 2: Zero-VRAM device="meta" parameter counts and shape checks across all 8 presets
python tests/test_meta_scaling.py

# Gate 3: All 14 CPU micro-smoke suites (dim=64, layers=2, V=512 + budgets + curation + anti-looping + tool-loop recovery)
python tests/test_dense_smoke.py
python tests/test_moe_smoke.py
python tests/test_sft_validator.py
python tests/test_sft_masking.py
python tests/test_checkpoint_roundtrip.py
python tests/test_kv_inference.py
python tests/test_fsm_tool_loop.py
python tests/test_tool_sandbox.py
python tests/test_stage_eval.py
python tests/test_checkpoint_eval.py
python tests/test_scale_data_budget.py
python tests/test_dataset_curation.py
python tests/test_anti_looping_fixes.py
python tests/test_tool_loop_recovery.py
```

- **Gate 4 (Feature-Map Sync)**: Keep [FEATURE-MAP.md](FEATURE-MAP.md) synchronized whenever CLI entrypoints, pipeline stages, or `--scale` flags change.
- **Gate 5 (Google Colab CUDA Verification)**: On a CUDA GPU (T4 16 GB, L4 24 GB, or A100) after `pip install -q -e .`, run:

```bash
python scripts/colab_verify.py
```

Expect exit `0` and a JSON report with top-level `"status": "PASS"` and `"torch_absent": true`, `"status": "PASS"` across all 5 checks (`dense`, `moe`, `checkpoint`, `infer`, `eval`), and `"cpu_fallback_ops": 0` under `checks.dense`, `checks.moe`, `checks.infer`, and `checks.eval` (while `checks.checkpoint` verifies `f32`/`bf16` parity and resume continuity).

## Repository Layout

```text
ai-training/
  ai_training/
    checkpoint/     Atomic Safetensors exports, rolling checkpoints, inference bundle loader
    cli/            Unified CLI entrypoint (train, eval, infer)
    configs/        Scale presets, 95:5 data budgets, CPU smoke presets, mix config loader
    data/           Parquet streaming, BOS packing, FIM, SFT encoding, benchmark-clean curation
    eval/           Stage 1-3 loss, ppl, bpb, PSM FIM, SFT 4-span metrics, atomic JSON/JSONL I/O
    inference/      B=1 linear KV cache, 5-state FSM allowlist, tool-call parser, tool loop
    model/          FireLLM, TransformerBlock, GQAAttention, DenseSwiGLU, FineGrainedMoE, RoPE
    optim/          Functional Newton-Schulz-5 Muon, param partitioning, WSD LR, expert_bias update
    sandbox/        Zero-RCE AST calculator and offline lookup_fixture dispatcher
    tokenizer/      ByteLevel BPE training and literal-bypass encode_plain_text
    trainer/        Stage runtime setup, prefetch-counted grad-accum step, progress telemetry
    types/          Frozen dataclass schemas (ModelConfig, TrainConfig, MixConfig, SpecialTokenTable)
  configs/
    mixes/          Canonical train and validation stage mix templates (en_id, en_code, sft_default)
    curation_sources.json  Upstream dataset pools and benchmark decontamination rules
  scripts/
    colab/                 Gate 5 CUDA check modules (dense, moe, checkpoint, infer, eval)
    hygiene/               Gate 1 AST and text rule checkers
    check_hygiene.py       Gate 1 static AST and text hygiene checker
    colab_verify.py        Gate 5 Google Colab CUDA verification suite
    prepare_dataset.py     95:5 dataset curation, Bloom dedup, and optional tokenizer CLI
    train_tokenizer.py     Standalone ByteLevel BPE tokenizer training CLI
  tests/                   Gate 2 meta-scaling test + 14 Gate 3 CPU micro-smoke test modules
  .github/
    PULL_REQUEST_TEMPLATE.md
  AGENTS.md                Repository engineering constitution
  CONTRIBUTING.md          Contributor workflow and checklist
  FEATURE-MAP.md           Authoritative CLI, stage, preset, and verification map
  SECURITY.md              Security boundaries and private reporting policy
  pyproject.toml           Package metadata and pinned dependencies
  LICENSE                  MIT License
  LICENSE-APACHE           Apache License, Version 2.0
```

## Contributing and Engineering Rules

See [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), and [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) before opening a pull request. Key repository rules:

- **Fire-First Engine**: All tensor, autograd, optimizer, serialization, and inference paths must run on `fire-ai`. Competing deep learning frameworks and unauthorized dependencies are prohibited.
- **Strict Modularity and Hygiene**: `__init__.py` and `__main__.py` define `0` top-level functions/classes; every other `.py` file defines at most `1` top-level `def` or `1` approved class (`fire.nn.Module`, `fire.autograd.Function`, or a frozen `@dataclass` in `types/` or `configs/` with `0` custom methods), stays `<= 120` lines, keeps nesting depth `<= 3`, contains at most `1` single-line comment or docstring, uses pure ASCII, and has zero decorative banners. Verified mechanically via `python scripts/check_hygiene.py`.
- **Mandatory Local Deterministic Gates**: Run and pass Gates 1-4 (`scripts/check_hygiene.py`, `tests/test_meta_scaling.py`, all 14 CPU micro-smoke tests, and `FEATURE-MAP.md` sync) before opening a PR or pushing commits for Colab GPU runs.
- **Pre-Change Design Alignment**: Align design changes before modifying public CLI flags (`--scale`, stage configs), special tokens (`0..63`), checkpoint schemas (`schema_version == 1`), or model/pipeline contracts.
- **Public-Repository Hygiene**: Never commit secrets, API tokens, `.env` files, raw dataset shards (`.parquet`, `.jsonl`), or model/checkpoint binaries (`.safetensors`, `.bin`, `.pt`, `.gguf`). Verify `git status` and `.gitignore` before every push.

### AI / LLM Contribution Policy (Mandatory Disclosure)

- **Disclose substantial AI usage:** In the Pull Request template, you must declare any code, tests, kernels, or documentation with substantial LLM / AI assistance.
- **Full human ownership:** You are 100% responsible for reading, understanding, and empirically verifying every line you submit. Do not submit AI-generated code that you cannot explain or defend during review.
- **Zero AI slop:** Drive-by or unverified LLM-generated PRs, hallucinated PyTorch behavior, superficial tests, or verbose boilerplate will be closed immediately.

## Security

- **Pickle-Free Serialization**: Model exports serialize via `fire.safetensors.save_file`/`load_file` and rolling training resume checkpoints serialize via `fire.save`/`fire.load` pickle-free Safetensors bundles, both written atomically via `os.replace` with zero Python `pickle` loaded or emitted.
- **Special-Token Injection Defense**: `ai_training/tokenizer/encode_plain_text.py` forces literal `<|...|>` strings in user prompts, datasets, and tool outputs through byte/BPE encoding and enforces `tok_id >= 64` at runtime.
- **Zero-RCE Offline Tool Sandbox**: The Stage 4 tool loop dispatches only `calculator` (AST-parsed arithmetic with strict length, node-count, exponent, and magnitude bounds; no `eval` or `exec`) and `lookup_fixture` (in-memory fixtures with zero shell, network, or filesystem access).
- **Public-Repository Exclusion**: `.gitignore` blocks `.env`, keys, secrets, datasets, and binary checkpoints from being staged in the public repository.
- **Vulnerability Disclosure**: Do not report security vulnerabilities in public issues. Submit reports privately via [GitHub Private Vulnerability Reporting](https://github.com/Mesosfer-AI/ai-training/security/advisories/new) and review [SECURITY.md](SECURITY.md).

## License

Dual-licensed under either the **MIT License** ([LICENSE](LICENSE)) or the **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option, matching `Mesosfer-AI/fire`.

Upstream third-party datasets referenced in `configs/curation_sources.json` remain subject to their respective upstream licenses.

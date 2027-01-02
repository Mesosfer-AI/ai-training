# Contributing to ai-training

This document defines the contributor workflow and repository standards for `ai-training` (`https://github.com/Mesosfer-AI/ai-training`). It aligns directly with [AGENTS.md](AGENTS.md), [FEATURE-MAP.md](FEATURE-MAP.md), [README.md](README.md), and [SECURITY.md](SECURITY.md). Every pull request must use [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md).

## Before Opening a Large PR

Open a GitHub issue or discussion before writing code if your change touches any public or architectural contract:

- Public CLI flags (`--scale` presets, subcommands, or stage configs)
- Special-token protocol IDs (`0..63`)
- Checkpoint schemas (`schema_version == 1`, `special_token_version == 1`, or Safetensors layout)
- Model architecture, MoE routing, KV-cache layout, or 4-stage pipeline boundaries

Gated architectural and contract changes require architecture review and explicit maintainer approval before implementation (see [AGENTS.md](AGENTS.md) Rule 5).

## Rule 1: Fire-First Engine (`import fire`)

All tensor operations, autograd, layers, fused kernels, optimizers (`Muon`, `AdamW`), mixed precision, FP8, distributed execution (`DDP`, `FSDP`), pickle-free checkpoints (`fire.safetensors`), and KV-cache inference paths must run directly on `fire-ai>=0.2.0b7` (`import fire`).

- **Prohibited competing engines:** `torch`, `jax`, `tensorflow`, `candle`, `mlx`, `onnxruntime`, `llama_cpp`, and `llama-cpp-python` are strictly forbidden in source, tests, scripts, and dependencies. Static and dynamic imports of banned engines fail Gate 1 (`scripts/check_hygiene.py`).
- **External dependencies:** Only import external utilities when neither `fire-ai` nor the Python standard library provides the capability (currently `tokenizers>=0.19.1,<1.0`, `pyarrow`, and `huggingface_hub` in [pyproject.toml](pyproject.toml)). Do not add new third-party dependencies to [pyproject.toml](pyproject.toml) without explicit maintainer approval.

## Rule 2: Strict Modularity & Code Hygiene

Every Python module under `ai_training/`, `scripts/`, and `tests/` must stay single-purpose, shallow, and mechanically checkable via [scripts/check_hygiene.py](scripts/check_hygiene.py):

- **Single top-level symbol:** Every non-`__init__.py` and non-`__main__.py` `.py` file defines at most `1` top-level `def`, OR at most `1` `class` strictly restricted to:
  - `fire.nn.Module` subclasses,
  - `fire.autograd.Function` subclasses, or
  - frozen `@dataclass(frozen=True)` config/schema types in `types/` or `configs/` (with `0` custom methods).
- **Minimal package exports:** `__init__.py` (and `__main__.py`) files define `0` top-level functions and `0` top-level classes.
- **File caps:** At most `120` lines per `.py` file and at most `3` levels of control-flow nesting.
- **Comments and encoding:** At most `1` single-line intent comment or `1`-line docstring per `.py` file (no multi-line docstrings or multi-line comments), 100% English, pure ASCII only, and zero decorative ASCII divider banners.

## Rule 3: Local Verification Gates & Colab GPU Workflow

Local development machines do not require a GPU. Install in editable mode on Python 3.10+ (`pip install -e .`) and pass every applicable verification gate locally before pushing to GitHub.

### Gate 1: Hygiene & Modularity

```bash
python scripts/check_hygiene.py
```

Must exit `0` with `0` violations across `ai_training/`, `scripts/`, and `tests/`.

### Gate 2: Meta-Device Scaling (`device="meta"`)

```bash
python tests/test_meta_scaling.py
```

Verifies exact 0-byte parameter counts and tensor shapes across all 8 Dense and MoE `--scale` presets (`tiny`, `1b`, `3b`, `7b`, `14b`, `1b-moe`, `3b-moe`, `8b-moe`) and exits `0` with `META_SCALING_OK`.

### Gate 3: CPU Micro-Smoke Suite (All 14 Test Files)

Run every CPU micro-smoke test file in `tests/` and verify exit code `0` on each:

```bash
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

### Gate 4: Feature-Map Sync

Update [FEATURE-MAP.md](FEATURE-MAP.md) in the same PR whenever CLI entrypoints, pipeline stages, `--scale` presets, or offline sandbox tools change.

### Gate 5: Google Colab CUDA Verification

When your change touches CUDA execution, mixed precision, MoE routing, or KV-cache paths, pull your verified branch on a Google Colab NVIDIA GPU runtime (`T4`, `L4`, or `A100`), run `pip install -q -e .`, and run [scripts/colab_verify.py](scripts/colab_verify.py):

```bash
python scripts/colab_verify.py
```

Confirm exit code `0` and JSON output reporting `status == "PASS"`, `torch_absent == true`, `cpu_fallback_ops == 0`, and `0` NaN/Inf values.

## Review & Debugging Discipline

Keep pull requests focused on a single cohesive scope (aligning with [AGENTS.md](AGENTS.md) Rules 4 and 5). For bug fixes, isolate and document the root cause before applying the minimal fix, and add or update a deterministic check in `tests/` so regressions fail fast.

## Public-Repository Hygiene

Because `https://github.com/Mesosfer-AI/ai-training` is a public repository, never commit:

- Secrets, API tokens, credentials, `.env` files, or private keys (`*.pem`, `*.key`, `*.p12`)
- Raw dataset shards or dumps (`*.parquet`, `*.arrow`, `*.jsonl`, `/data/`, `/datasets/`)
- Model weights or checkpoints (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `*.gguf`, `/checkpoints/`)

Verify `git status` against [.gitignore](.gitignore) before every commit and push.

## AI / LLM Contribution Policy (Mandatory Disclosure)

- **Disclose substantial AI usage:** In the Pull Request template, you must declare any code, tests, kernels, or documentation with substantial LLM / AI assistance.
- **Full human ownership:** You are 100% responsible for reading, understanding, and empirically verifying every line you submit. Do not submit AI-generated code that you cannot explain or defend during review.
- **Zero AI slop:** Drive-by or unverified LLM-generated PRs, hallucinated PyTorch behavior, superficial tests, or verbose boilerplate will be closed immediately.

## Licensing of Contributions

This repository is dual-licensed under `MIT OR Apache-2.0`. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository is dual-licensed under both the MIT License ([LICENSE](LICENSE)) and the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)), without any additional terms or conditions.

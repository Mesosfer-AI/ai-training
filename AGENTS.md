# AGENTS.md

Repository constitution for this AI training framework. Every orchestrator, implementer, debugger, and reviewer agent must satisfy all five rules and their completion criteria before declaring work done.

## Project Overview & Lifecycle

This repository implements a modular LLM training and verification framework targeting General QA/Reasoning, Tool Use/Function Calling, and Coding.

- **4-Stage Pipeline**: Maintain one coherent lifecycle across `Pretrain -> Mid-Train (Annealing) -> SFT -> Lightweight Test Inference`:
  - `Pretrain`: Base next-token pretraining over streaming text and code corpora.
  - `Mid-Train (Annealing)`: High-quality reasoning, coding, and long-context annealing.
  - `SFT`: Multi-turn reasoning, tool-use, and coding fine-tuning with token-level loss masking.
  - `Lightweight Test Inference`: Local CPU KV-cache decoding and tool-loop verification.
- **Scale Presets (`--scale`)**: Expose `--scale` as a first-class CLI and configuration parameter. Use `1b` as the initial default baseline and scale cleanly across larger Dense and MoE tiers through typed preset configs.
- **Context Pointers**:
  - Read `FEATURE-MAP.md` before changing CLI entrypoints, pipeline stages, or `--scale` flags, and update it in the same change.
  - Run `python scripts/check_hygiene.py` before handing off any Python change for review.
  - Verify `git status` and `.gitignore` before pushing commits to `https://github.com/Mesosfer-AI/ai-training` for Colab GPU runs.

## Rule 1: Fire-First Python Engine (`import fire`)

Build all tensor, model, optimization, serialization, and inference paths directly on `fire-ai` (`import fire`).

- **Core Compute & Layers**: Use `fire` as the mandatory primary engine for tensors, autograd, layers, and fused kernels (`fire.nn.functional` / `fire.F`).
- **Optimization & Precision**: Use `fire` for optimizers (`Muon`, `AdamW`), mixed precision, and FP8 execution.
- **Distributed & Serving**: Use `fire` for distributed execution (`DDP`, `FSDP`), pickle-free `Safetensors` checkpoints, and KV-cache inference.
- **Permitted External Utilities**: Import external Python utilities (BPE tokenization, Parquet/Arrow streaming, HuggingFace Hub dataset streaming, YAML/TOML config parsing) only when neither `fire-ai` nor the Python standard library provides the capability.
- **Prohibited Competing Engines**: Implement all tensor and DL behavior on `fire`; competing frameworks (`torch`, `jax`, `tensorflow`, `candle`, `mlx`, `onnxruntime`, `llama-cpp-python`) are strictly prohibited in source, tests, scripts, and dependencies.
- **Completion Criterion**: Zero prohibited engine imports exist anywhere in the repository, and every tensor, autograd, optimizer, checkpoint, and inference path executes on `fire`.

## Rule 2: Strict Modularity (`1 File = 1 Function / 1 Module Class`) & Hygiene

Keep every Python module single-purpose, shallow, and mechanically checkable.

- **Single Top-Level Symbol**: Every non-`__init__.py` `.py` file (operational, test, and script modules) defines at most `1` top-level `def`, OR at most `1` `class` strictly reserved for:
  - `fire.nn.Module` subclasses,
  - `fire.autograd.Function` subclasses, or
  - frozen `@dataclass` config/schema types in `types/` or `configs/`.
- **Minimal Package Exports**: Keep `__init__.py` files to minimal re-exports only, with `0` functions and `0` classes.
- **Line Cap & Shallow Nesting**: Keep every `.py` file to at most `120` lines and shallow control-flow nesting (`<= 3` levels).
- **100% English**: Write all identifiers, comments, docstrings, docs, logs, and commit messages in English.
- **Single-Line Comment Cap**: Keep comments to at most `1` single-line intent comment or `1`-line docstring per `.py` file; omit multi-line comments and decorative ASCII divider banners (zero allowed).
- **Mechanical Enforcement**: `scripts/check_hygiene.py` mechanically enforces AST modularity, `<= 120` line cap, `<= 3` nesting depth, `1`-line comment cap, zero decorative ASCII banners, and zero banned imports.
- **Completion Criterion**: Every added or modified `.py` file complies with all modularity and hygiene caps, and `python scripts/check_hygiene.py` exits `0`.

## Rule 3: Zero-Training Deterministic Verification & Colab GPU Workflow

Development machines do not run full GPU training. Verify every change locally through four deterministic gates before pushing to GitHub for Colab GPU execution:

1. **Hygiene Gate**: Run `python scripts/check_hygiene.py` (AST modularity, `<= 120` line cap, `<= 3` nesting depth, `1`-line comment cap, zero decorative ASCII banners, and zero banned imports).
2. **Meta-Device Scaling Gate**: Run `device="meta"` 0-byte parameter-count and tensor-shape tests across all `--scale` presets covering both Dense and MoE tiers.
3. **CPU Micro-Smoke Gate**: Run CPU micro-smoke tests (`dim=64, layers=2`) verifying all five runtime invariants:
   - Forward pass executes with expected tensor shapes and finite outputs.
   - Token-level SFT loss masking enforces `mask=0` on system, user, and tool-output tokens and `mask=1` on think, tool-call, and assistant tokens.
   - Backward gradient flow completes with `0` NaN and `0` Inf values.
   - Pickle-free `Safetensors` checkpoint save and load round-trips deterministically.
   - KV-cache decoding and tool-loop inference complete end to end.
4. **Feature-Map Sync Gate**: Synchronize `FEATURE-MAP.md` whenever CLI entrypoints, pipeline stages, or `--scale` flags change.

- **GitHub -> Google Colab GPU Verification Workflow**:
  - Run and pass all local deterministic gates (`scripts/check_hygiene.py`, `device="meta"` scaling checks, CPU micro-smoke `dim=64, layers=2`, and `FEATURE-MAP.md` sync) *before* pushing commits to `https://github.com/Mesosfer-AI/ai-training`.
  - Execute live GPU training, CUDA kernel, and KV-cache inference tests on Google Colab by pulling directly from that public GitHub repository (`git pull` + `fire-ai` CUDA runtime).
- **Public-Repository Hygiene**:
  - Because `Mesosfer-AI/ai-training` is public, never commit secrets, API tokens, credentials, `.env` files, raw dataset shards/Parquet/JSONL dumps, or `.safetensors`/checkpoint binaries to Git.
  - Verify `git status` and `.gitignore` before every push so no sensitive files or large binary artifacts are staged.

- **Completion Criterion**: All four local gates run and pass after the final edit with zero skipped invariants, exact command output recorded, and `git status` plus `.gitignore` verified clean before any push for Colab GPU verification.

## Rule 4: Subagent-Only Implementation & 1-to-1 Paired Fresh-Memory Review

Maintain strict separation between orchestration, isolated editing, and independent review.

- **Orchestrator Boundary**: The main agent acts strictly as Orchestrator (planning, dispatching, verifying, and synchronizing) and delegates all implementation edits to subagents (never editing implementation files directly).
- **Disjoint Single-Scope Implementers**: Assign each Implementer Subagent strictly `1` isolated domain or module scope with disjoint file ownership so sibling subagents never touch overlapping files.
- **1-to-1 Fresh-Memory Review**: Immediately pair every completed Implementer or Fix Subagent 1-to-1 with a brand-new Fresh-Memory Reviewer Subagent in a clean session (never reusing an implementer or prior reviewer session).
- **Audit Scope**: Each Fresh-Memory Reviewer audits functional correctness, numerical stability, and full `AGENTS.md` compliance, classifying findings as `CRITICAL`, `HIGH`, `MEDIUM`, or `LOW`.
- **Remediation Loop**: Whenever a reviewer reports any `CRITICAL`, `HIGH`, or `MEDIUM` finding, dispatch an isolated Fix Subagent and pair it with a brand-new Fresh-Memory Reviewer until `0` `CRITICAL`, `HIGH`, or `MEDIUM` findings remain (`VERDICT: PASS`).
- **Completion Criterion**: Every completed Implementer or Fix task holds a Fresh-Memory Reviewer `VERDICT: PASS` with `0` open `CRITICAL`, `HIGH`, or `MEDIUM` findings.

## Rule 5: Mandatory Debugger Subagent & EGM Architecture Gate

Confirm root causes before patching and clear architectural contracts before coding.

- **Mandatory Debugger Subagent**: Delegate any test, hygiene, shape, or numerical failure to a dedicated single-scope Debugger Subagent for root-cause isolation before dispatching a Fix Subagent.
- **EGM Architecture Gate**: Route changes to public CLI flags (`--scale`, stage configs), special-token protocols, checkpoint schemas, or model/pipeline architecture through multi-lens Goldfish (`egm-*`) review and obtain explicit user approval before implementation.
- **Completion Criterion**: Every failure has a Debugger root-cause report before fix dispatch, and every gated architecture or contract change has completed `egm-*` review plus explicit user approval.

## Subagent Handoff Protocol

Every subagent report must include exact, checkable state for the Orchestrator:

- **Implementer / Fix Subagent**: Assigned domain scope, exact files created or edited, and pass outputs for all Rule 3 gates within scope.
- **Debugger Subagent**: Failing command or invariant, isolated root cause, affected symbols/files, and minimal fix recommendation without editing files.
- **Fresh-Memory Reviewer Subagent**: Severity-tagged findings list (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) across correctness, numerical stability, and `AGENTS.md` compliance, ending with `VERDICT: PASS` or `VERDICT: FAIL`.
- **Orchestrator**: Records `egm-*` approval status when gated, verifies disjoint file ownership across dispatches, and closes a task only after `VERDICT: PASS` and green Rule 3 gates.

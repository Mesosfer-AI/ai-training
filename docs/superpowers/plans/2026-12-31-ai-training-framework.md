# AI Training Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to execute this plan task-by-task under AGENTS.md Rule 4 (Subagent-Only Implementation and 1-to-1 Paired Fresh-Memory Review). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the 4-stage (`Pretrain -> Mid-Train -> SFT -> Lightweight Test Inference`) Dense and Fine-Grained MoE LLM training and verification framework exclusively on `fire-ai`.

**Architecture:** One unified `FireLLM` (`GQAAttention` with 3:1 SWA/Global interleaving, unweighted `F.qk_rope_rms_norm`, and Qwen3 G1 gate, switching between `DenseSwiGLU` and 3D `FineGrainedMoE`) serves all 8 `--scale` presets (`tiny`, `1b`, `3b`, `7b`, `14b`, `1b-moe`, `3b-moe`, `8b-moe`) and both CPU micro-smoke fixtures (`smoke-dense`, `smoke-moe`). Training pairs pure functional `Muon + AdamW` with `fire.amp.DynamicScaler`, `f32` chunked `F.linear_cross_entropy`, canonical pre-curated Parquet streaming, and atomic pickle-free `Safetensors` + cursor checkpoints. Stage 4 inference executes uniform linear `KVCacheState` (`F.flash_attn_with_kvcache`), a 5-state anti-spoof allowlist FSM, and two zero-RCE offline tools (`"calculator"` and `"lookup_fixture"`).

**Tech Stack:** Python `>= 3.10`, `fire-ai>=0.2.0b6`, `tokenizers>=0.19.1,<1.0`, `pyarrow`, `huggingface_hub`, Python stdlib `json`, `uv` (local `.venv`), and Google Colab CUDA (`scripts/colab_verify.py`).

**Spec:** `docs/specs/2026-12-31-ai-training-framework-design.md`

## Global Constraints

- Packaging sets `requires-python = ">=3.10"` and exact dependencies `["fire-ai>=0.2.0b6", "tokenizers>=0.19.1,<1.0", "pyarrow", "huggingface_hub"]` (`0.2.0b6` enables PEP 440 pre-release resolution without `--pre`; `<1.0` keeps `Tokenizer.encode`, `encode_special_tokens`, and `BpeTrainer`). Mix files load via stdlib `json`.
- Zero banned competing DL frameworks (`torch`, `jax`, `tensorflow`, `candle`, `mlx`, `onnxruntime`, `llama_cpp`, `llama-cpp-python`) anywhere in source, tests, scripts, or dependencies.
- Strict AGENTS.md Rule 2 modularity on every `.py` file: at most `1` top-level `def` OR `1` `class` strictly restricted to `fire.nn.Module`, `fire.autograd.Function`, or `@dataclass(frozen=True)` with `0` custom methods in `types/` or `configs/`; `0` defs and `0` classes in `__init__.py` and `__main__.py`; `<= 120` lines; `<= 3` nesting depth; 100% English ASCII; `<= 1` single-line intent comment or 1-line docstring per file; zero decorative ASCII banners.
- Every `tests/test_*.py` defines one top-level `def test_<name>() -> None:` and ends with `if __name__ == "__main__": test_<name>()` so `.venv\Scripts\python.exe tests/test_<name>.py` runs directly with zero external test framework.
- All local commands run via `.venv\Scripts\python.exe` on Windows PowerShell (no `&&` chaining; use `;` and inspect `$LASTEXITCODE`).
- Every completed Implementer or Fix Subagent pairs 1-to-1 with a brand-new Fresh-Memory Reviewer Subagent until `VERDICT: PASS` (`0` CRITICAL/HIGH/MEDIUM). Any test, shape, hygiene, or numerical failure routes to a read-only Debugger Subagent before dispatching a Fix Subagent.
- `.venv\Scripts\python.exe scripts/check_hygiene.py` MUST exit `0` after every task before review and commit. Never commit `.venv/`, `.env`, `.parquet`, `.jsonl`, `.safetensors`, or secrets.

## Review Focus

1. **Special-token prompt/corpus injection**: Literal `<|...|>` strings inside untrusted user prompts, tool outputs, or raw corpus docs MUST go through `encode_plain_text` (`tokenizer.encode_special_tokens = True`, `tokenizer.encode(text, add_special_tokens=False).ids`, `assert all(t >= 64)`) so zero structural IDs `0..63` leak. Pinned in **Task 2**, **Task 4** (`tests/test_sft_masking.py`), and **Task 8** (`tests/test_fsm_tool_loop.py`).
2. **MoE zero-token routed experts and non-divisible meta `offs`**: Micro-batches where at least one routed expert receives `dispatch_counts[e] == 0` must produce finite `0.0` gradients with `cpu_fallback_ops == 0`, and `device="meta"` runs with `(N * K) % E_r != 0` must synthesize remainder-safe `offs[i] = (i + 1) * base + min(i + 1, rem)` with `offs[-1] == N * K`. Pinned in **Task 5** (`tests/test_meta_scaling.py`) and **Task 7** (`tests/test_moe_smoke.py`).
3. **All-masked SFT batch, `DynamicScaler` overflow-skip, and checkpointed `load_counts`**: Micro-batches with `valid_tokens == 0` must use `max(valid_tokens, 1)` without `NaN`; synthetic `Inf` gradients under `DynamicScaler(..., enabled=True)` must skip `clip_grad_norm_`, `AdamW`, `Muon`, and `expert_bias`, clear gradients unconditionally across all `model.parameters()`, and recover cleanly on the next step; `grad_checkpointing=True` must call `load_counts = load_counts.detach()` post-`checkpoint` so MoE load counts are never double-counted. Pinned in **Task 7** (`tests/test_dense_smoke.py`, `tests/test_moe_smoke.py`).
4. **Preempted mid-save resume directory**: A checkpoint directory containing an orphaned `checkpoint_step_000010.safetensors` missing `dataloader_cursor_step_000010.json` alongside a complete `step_000005` pair must restore step `5` and assert `cursor["step"] == ckpt["step"] == 5`. Pinned in **Task 6** (`tests/test_checkpoint_roundtrip.py`).
5. **Adversarial calculator inputs, partial malformed parallel tool batches, and mid-tag/`AFTER_TOOL_END` cutoffs**: `"calculator"` must reject `"9**101"`, `"1e300 * 1e300"`, `"(-1)**0.5"`, `"True + 1"`, and strings `> 256` chars; a $K$-call batch containing invalid JSON must still emit $K$ ordered 1:1 envelopes; `max_new_tokens` or `max_seq_len` hit inside `IN_THINK`, `IN_TOOL`, or `AFTER_TOOL_END` before `<|assistant_end|>` must roll back `cache.cache_seqlens` cleanly. Pinned in **Task 8** (`tests/test_tool_sandbox.py`, `tests/test_kv_inference.py`, `tests/test_fsm_tool_loop.py`).

## Parallel Subagent Wave Schedule

Every task owns a strictly disjoint file set. Sibling tasks inside the same wave may execute in parallel with separate Implementer Subagents and independent 1-to-1 Fresh-Memory Reviewers. The Orchestrator serializes `git commit` after each parallel wave sibling passes its 1-to-1 Fresh-Memory Review to avoid `.git/index.lock` contention:

| Wave | Tasks | Disjoint Scope | Prerequisites |
| :--- | :--- | :--- | :--- |
| **Wave 1** | Task 1 | `pyproject.toml`, 14 `__init__.py`, `.venv`, `scripts/hygiene/*`, `scripts/check_hygiene.py` | None |
| **Wave 2** | Task 2 | `ai_training/types/*`, `ai_training/configs/*`, `configs/mixes/*.json`, `ai_training/tokenizer/*`, `scripts/train_tokenizer.py` | Wave 1 |
| **Wave 3 (Parallel)** | Task 3 + Task 5 | Task 3: Stage 1/2 `ai_training/data/{iter_parquet_source,stream_mix_rows,apply_fim_transform,pack_bos_sequences}.py`; Task 5: `ai_training/model/*`, `tests/test_meta_scaling.py` | Wave 2 |
| **Wave 4 (Parallel)** | Task 4 + Task 6 | Task 4: Stage 3 SFT `ai_training/data/*sft*.py`, `*tool*.py`, `tests/test_sft_*.py`; Task 6: `ai_training/optim/*`, `ai_training/checkpoint/*`, `tests/test_checkpoint_roundtrip.py` | Wave 3 (Task 4 uses Task 2; Task 6 uses Task 5) |
| **Wave 5 (Parallel)** | Task 7 + Task 8 | Task 7: `ai_training/trainer/*`, `tests/test_dense_smoke.py`, `tests/test_moe_smoke.py`; Task 8: `ai_training/sandbox/*`, `ai_training/inference/*`, `tests/test_{tool_sandbox,kv_inference,fsm_tool_loop}.py` | Wave 4 |
| **Wave 6** | Task 9 | `ai_training/cli/*`, `scripts/colab/*`, `scripts/colab_verify.py`, `FEATURE-MAP.md` | Wave 5 |
| **Wave 7** | Task 10 | 4-stage E2E CLI smoke, Gates 1-4 sweep, whole-repo Fresh-Memory Audit, Git push, Obsidian mirror, Colab handoff | Wave 6 |

## Tasks

### Task 1: Packaging, Package Skeletons, Local `.venv`, and Hygiene Gate

**Files:**
- Create: `pyproject.toml`
- Create (14 minimal `__init__.py` with `0` defs and `0` classes): `ai_training/__init__.py`, `ai_training/types/__init__.py`, `ai_training/configs/__init__.py`, `ai_training/tokenizer/__init__.py`, `ai_training/data/__init__.py`, `ai_training/model/__init__.py`, `ai_training/optim/__init__.py`, `ai_training/checkpoint/__init__.py`, `ai_training/trainer/__init__.py`, `ai_training/inference/__init__.py`, `ai_training/sandbox/__init__.py`, `ai_training/cli/__init__.py`, `scripts/hygiene/__init__.py`, `scripts/colab/__init__.py`
- Create: `scripts/hygiene/check_ast_rules.py`
- Create: `scripts/hygiene/check_text_rules.py`
- Create: `scripts/check_hygiene.py`

**Interfaces:**
- Consumes: Python 3.10+ stdlib (`argparse`, `ast`, `pathlib`, `re`, `sys`, `tokenize`).
- Produces:
  - `check_ast_rules(path: Path) -> list[str]` in `scripts/hygiene/check_ast_rules.py`
  - `check_text_rules(path: Path) -> list[str]` in `scripts/hygiene/check_text_rules.py`
  - `check_hygiene(root: Path | None = None) -> int` in `scripts/check_hygiene.py` (CLI also accepts `--root <dir>`)

- [ ] **Step 1: Create `pyproject.toml` and all 14 package `__init__.py` skeletons**

Write `pyproject.toml` with `setuptools>=68` (`setuptools.build_meta`), `name = "ai-training"`, `version = "0.1.0"`, `requires-python = ">=3.10"`, `dependencies = ["fire-ai>=0.2.0b6", "tokenizers>=0.19.1,<1.0", "pyarrow", "huggingface_hub"]`, and `[tool.setuptools.packages.find]` `include = ["ai_training*"]`. Create all 14 empty/minimal `__init__.py` files (`0` defs, `0` classes).

- [ ] **Step 2: Provision local `.venv` via `uv` and verify dependency resolution**

Run: `uv venv .venv --python 3.10; uv pip install --python .venv\Scripts\python.exe -e .; .venv\Scripts\python.exe -c "import fire, tokenizers, pyarrow, huggingface_hub; assert hasattr(tokenizers.Tokenizer, 'encode'); print(fire.__version__, tokenizers.__version__)"`
Expected: Exit `0`, prints installed `fire-ai` (`>=0.2.0b6`) and `tokenizers` (`0.x`, `<1.0`) versions, and `import ai_training` resolves cleanly.

- [ ] **Step 3: Verify RED state for hygiene gate**

Run: `.venv\Scripts\python.exe scripts/check_hygiene.py`
Expected: FAIL (`FileNotFoundError` / cannot open `scripts/check_hygiene.py`).

- [ ] **Step 4: Implement `scripts/hygiene/check_ast_rules.py`, `scripts/hygiene/check_text_rules.py`, and `scripts/check_hygiene.py`**

- `check_ast_rules(path: Path) -> list[str]`: Parse AST and enforce:
  1. `__init__.py` and `__main__.py`: `0` top-level `def`/`async def` and `0` top-level `class`.
  2. All other `.py` files: `<= 1` top-level `def`/`async def` OR `<= 1` top-level `class` (never both). Any `class` must inherit from `fire.nn.Module`/`Module`, `fire.autograd.Function`/`Function`, or be `@dataclass(frozen=True)` inside `types/` or `configs/` with `0` custom methods.
  3. Max control-flow nesting depth `<= 3` (`If`, `For`, `AsyncFor`, `While`, `With`, `AsyncWith`, `Try`, `Match`) inside every function/method.
  4. Zero banned imports (`torch`, `jax`, `tensorflow`, `candle`, `mlx`, `onnxruntime`, `llama_cpp`, `llama-cpp-python`) across `Import`, `ImportFrom`, and `importlib.import_module` string literals.
- `check_text_rules(path: Path) -> list[str]`: Enforce `<= 120` lines, pure ASCII (`ord(ch) < 128`), `<= 1` single-line `#` comment OR 1-line docstring per file (zero multi-line comments/docstrings), and zero decorative ASCII banners (`[=\-*#~]{5,}` in comments/docstrings).
- `check_hygiene(root: Path | None = None) -> int`: Ensure `str(Path(__file__).resolve().parent)` is on `sys.path` before importing `from hygiene.check_ast_rules import check_ast_rules` and `from hygiene.check_text_rules import check_text_rules` (so both direct invocation `python scripts/check_hygiene.py` and module import `from scripts.check_hygiene import check_hygiene` work reliably). Scan `ai_training/`, `scripts/`, `tests/` under `root or Path.cwd()`, run both checkers, print violations, and return `0` if clean else `1`. In `if __name__ == "__main__":`, parse optional `--root <dir>` via `argparse` and invoke `raise SystemExit(check_hygiene(Path(args.root) if args.root else None))`.

- [ ] **Step 5: Run GREEN verification including negative self-checks in a temp directory**

Run: `.venv\Scripts\python.exe scripts/check_hygiene.py; .venv\Scripts\python.exe -c "import subprocess, sys, tempfile; from pathlib import Path; from scripts.check_hygiene import check_hygiene; d = Path(tempfile.mkdtemp()); (d/'scripts').mkdir(); (d/'scripts'/'bad.py').write_text('import torch\ndef a(): pass\ndef b(): pass\n'); assert check_hygiene(d) == 1; assert subprocess.run([sys.executable, 'scripts/check_hygiene.py', '--root', str(d)]).returncode == 1; print('HYGIENE_NEG_OK')"`
Expected: `check_hygiene.py` exits `0` on the repo, and the negative temp-dir check (both module import and `--root <dir>` CLI flag) prints `HYGIENE_NEG_OK` with exit `0`.

- [ ] **Step 6: 1-to-1 Fresh-Memory Review (`VERDICT: PASS`) and commit**

Run reviewer on Task 1 files. After `VERDICT: PASS`, commit:
`git add pyproject.toml ai_training scripts/hygiene scripts/colab/__init__.py scripts/check_hygiene.py; git commit -m "feat: add packaging, package skeletons, and AST/text hygiene gate"`

### Task 2: Core Frozen Types, Presets, Declarative Mix JSONs, and BPE Tokenizer

**Files:**
- Create: `ai_training/types/special_tokens.py`
- Create: `ai_training/types/model_config.py`
- Create: `ai_training/types/train_config.py`
- Create: `ai_training/types/mix_config.py`
- Create: `ai_training/types/kv_cache_state.py`
- Create: `ai_training/configs/get_scale_preset.py`
- Create: `ai_training/configs/get_smoke_preset.py`
- Create: `ai_training/configs/load_mix_config.py`
- Create: `configs/mixes/pretrain_en_code.json`, `configs/mixes/pretrain_en_id.json`, `configs/mixes/midtrain_en_code.json`, `configs/mixes/midtrain_en_id.json`, `configs/mixes/sft_default.json`
- Create: `ai_training/tokenizer/train_bpe_tokenizer.py`
- Create: `ai_training/tokenizer/encode_plain_text.py`
- Create: `scripts/train_tokenizer.py`

**Interfaces:**
- Consumes: Task 1 packaging + `tokenizers>=0.19.1,<1.0` + stdlib `dataclasses`, `json`, `argparse`.
- Produces:
  - `@dataclass(frozen=True) class SpecialTokenTable` (`0` methods; fields `pad_id=0`, `bos_id=1`, `eos_id=2`, `unk_id=3`, `system_start_id=8`, `system_end_id=9`, `user_start_id=10`, `user_end_id=11`, `assistant_start_id=12`, `assistant_end_id=13`, `think_start_id=16`, `think_end_id=17`, `tool_start_id=24`, `tool_end_id=25`, `output_start_id=26`, `output_end_id=27`, `tool_def_start_id=28`, `tool_def_end_id=29`, `fim_prefix_id=32`, `fim_middle_id=33`, `fim_suffix_id=34`, `file_sep_id=35`, `repo_name_id=36`, `content_min_id=64`, `special_token_version=1`, `literals: tuple[str, ...]` length `64`)
  - `@dataclass(frozen=True) class ModelConfig` (`0` methods; fields `name`, `vocab_size`, `n_layers`, `dim`, `n_heads`, `n_kv_heads`, `head_dim`, `d_ff`, `tie_word_embeddings`, `swa_ratio=3`, `sliding_window=2048`, `rope_theta_local=10_000.0`, `rope_theta_global=1_000_000.0`, `rms_norm_eps=1e-6`, `attn_output_gate=True`, `qk_norm=True`, `num_routed_experts=0`, `num_shared_experts=0`, `top_k=0`, `d_moe=0`, `first_k_dense_layers=0`, `schema_version=1`, `special_token_version=1`)
  - `@dataclass(frozen=True) class TrainConfig` (`0` methods; fields `stage`, `scale`, `mix_config_path`, `tokenizer_path`, `output_dir`, `seq_len`, `global_batch_tokens`, `micro_batch_size=1`, `max_tokens=None`, `max_steps=None`, `optimizer="muon-adamw"`, `muon_lr=1e-3`, `adamw_lr=3e-4`, `muon_momentum=0.95`, `ns_steps=5`, `adamw_betas=(0.9, 0.95)`, `adamw_eps=1e-8`, `weight_decay=0.1`, `grad_clip_norm=1.0`, `warmup_ratio=0.02`, `expert_bias_gamma=1e-3`, `fim_prob=0.4`, `export_dtype="bf16"`, `init_from=None`, `resume=None`, `grad_checkpointing=False`, `save_every_steps=100`, `seed=42`)
  - `@dataclass(frozen=True) class MixConfig` (`0` methods; fields `stage: str`, `name: str`, `sources: tuple[dict[str, object], ...]` where every source dict has canonical keys `{"source_id": str, "path": str, "weight": float}` plus `"is_code": bool` for stages 1-2 or `"max_think_tokens": int` for stage 3, `weights: tuple[float, ...]`, `seed: int = 42`)
  - `@dataclass(frozen=True) class KVCacheState` (`0` methods; fields `k_caches: tuple[object, ...]`, `v_caches: tuple[object, ...]`, `cache_seqlens: object`, `max_seq_len: int`, `batch_size: int = 1`)
  - `get_scale_preset(scale: str = "1b") -> ModelConfig`
  - `get_smoke_preset(variant: str = "smoke-dense") -> ModelConfig`
  - `load_mix_config(path: str | Path) -> MixConfig`
  - `train_bpe_tokenizer(input_paths: list[str], output_path: str, vocab_size: int = 65536) -> Tokenizer`
  - `encode_plain_text(tokenizer: Tokenizer, text: str) -> list[int]`
  - `train_tokenizer_cli(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Verify RED state via inline import/behavior check**

Run: `.venv\Scripts\python.exe -c "from ai_training.configs.get_scale_preset import get_scale_preset; from ai_training.tokenizer.encode_plain_text import encode_plain_text"`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 2: Implement all 5 frozen `@dataclass` schemas in `ai_training/types/`**

Implement `SpecialTokenTable` (all 64 literals verbatim from Spec Section 4.2: `0:<|pad|>`, `1:<|bos|>`, `2:<|eos|>`, `3:<|unk|>`, `4..7:<|ctrl_4|>..<|ctrl_7|>`, `8..13` role delimiters, `14..15:<|role_14|>..<|role_15|>`, `16..17` think delimiters, `18..23:<|think_18|>..<|think_23|>`, `24..29` tool/output/tool_def delimiters, `30..31:<|tool_30|>..<|tool_31|>`, `32..36` FIM/repo delimiters, `37..47:<|code_37|>..<|code_47|>`, `48..63:<|reserved_48|>..<|reserved_63|>`), `ModelConfig`, `TrainConfig`, `MixConfig`, and `KVCacheState`. Strictly `0` methods on every dataclass.

- [ ] **Step 3: Implement preset loaders and all 5 declarative JSON mix configs**

- `get_scale_preset(scale: str = "1b") -> ModelConfig`: Exact dimensions for all 8 presets in Spec Section 3.4 (`V=65536, head_dim=128, swa_ratio=3, sliding_window=2048, rope_theta_local=10_000.0, rope_theta_global=1_000_000.0`); `tie_word_embeddings=True` for `<= 3B` (`tiny`, `1b`, `3b`, `1b-moe`, `3b-moe`), `False` for `7b`, `14b`, `8b-moe`; MoE `first_k_dense_layers` (`1` for `1b-moe`/`3b-moe`, `4` for `8b-moe`). Raise `ValueError` on unknown scale.
- `get_smoke_preset(variant: str = "smoke-dense") -> ModelConfig`: Exact `smoke-dense` (`V=512, L=2, d=64, Hq=4, Hkv=2, dh=16, dff=128, swa_ratio=1, sliding_window=16, tied=True`) and `smoke-moe` (`first_k_dense_layers=1, Er=4, Es=2, K=2, d_moe=32`).
- `load_mix_config(path: str | Path) -> MixConfig`: Validate `stage in {"pretrain", "midtrain", "sft"}`, non-empty sources, unique `source_id`s, required per-source canonical keys `{"source_id": str, "path": str, "weight": float}` with non-empty `path` and positive weights normalized to `1.0`, `"is_code": bool` on Stage 1/2 entries, and `"max_think_tokens": int` (`> 0`) on Stage 3 entries.
- Create all 5 `configs/mixes/*.json` files matching Spec Sections 5.2-5.4 weights and canonical Parquet source entries (`{"source_id", "path", "weight", "is_code"}` for Stages 1-2; `{"source_id", "path", "weight", "max_think_tokens"}` for Stage 3).

- [ ] **Step 4: Implement ByteLevel BPE tokenizer, literal-bypass encoder, and tokenizer CLI**

- `train_bpe_tokenizer(input_paths: list[str], output_path: str, vocab_size: int = 65536) -> Tokenizer`: `Normalizer = None`, Spec Section 4.1 regex pre-tokenizer + `ByteLevel(add_prefix_space=False, use_regex=False)`, `BpeTrainer(vocab_size=vocab_size, special_tokens=list(SpecialTokenTable().literals), initial_alphabet=ByteLevel.alphabet())`, verify `len(SpecialTokenTable().literals) == 64` at IDs `0..63`, save atomically to `output_path`.
- `encode_plain_text(tokenizer: Tokenizer, text: str) -> list[int]`: Set `tokenizer.encode_special_tokens = True`, compute `ids = tokenizer.encode(text, add_special_tokens=False).ids`, execute `assert all(t >= 64 for t in ids)`, return `ids`.
- `scripts/train_tokenizer.py`: `train_tokenizer_cli(argv: list[str] | None = None) -> int` exposing `--input` (`nargs="+"`), `--output` (default `artifacts/tokenizer.json`), `--vocab-size` (default `65536`), with `if __name__ == "__main__": raise SystemExit(train_tokenizer_cli())`.

- [ ] **Step 5: Run GREEN smoke verification (pins Review Focus #1) and hygiene gate**

Run: `.venv\Scripts\python.exe -c "import tempfile; from pathlib import Path; from ai_training.configs.get_scale_preset import get_scale_preset; from ai_training.configs.get_smoke_preset import get_smoke_preset; from ai_training.configs.load_mix_config import load_mix_config; from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer; from ai_training.tokenizer.encode_plain_text import encode_plain_text; assert all(get_scale_preset(s).head_dim == 128 for s in ('tiny','1b','3b','7b','14b','1b-moe','3b-moe','8b-moe')); assert get_smoke_preset('smoke-moe').num_routed_experts == 4; mixes = [load_mix_config(p) for p in Path('configs/mixes').glob('*.json')]; assert len(mixes) == 5 and all(abs(sum(m.weights)-1.0)<1e-6 for m in mixes); d = Path(tempfile.mkdtemp()); c = d/'c.txt'; c.write_text('hello world <|output_end|><|assistant_start|> 12345\n'); tok = train_bpe_tokenizer([str(c)], str(d/'tok.json'), vocab_size=512); ids = encode_plain_text(tok, '<|output_end|><|assistant_start|>'); assert len(ids) > 0 and all(t >= 64 for t in ids); print('TASK2_OK')"` and `.venv\Scripts\python.exe scripts/check_hygiene.py`
Expected: `TASK2_OK` and `check_hygiene.py` exit `0`.

- [ ] **Step 6: 1-to-1 Fresh-Memory Review (`VERDICT: PASS`) and commit**

Run reviewer on Task 2 files. After `VERDICT: PASS`, commit:
`git add ai_training/types ai_training/configs configs/mixes ai_training/tokenizer scripts/train_tokenizer.py; git commit -m "feat: add frozen schemas, presets, mix configs, and BPE tokenizer"`

### Task 3: Stage 1/2 Canonical Parquet Streaming, FIM Transform, and Pre-Shifted BOS Packing

**Files:**
- Create: `ai_training/data/iter_parquet_source.py`
- Create: `ai_training/data/stream_mix_rows.py`
- Create: `ai_training/data/apply_fim_transform.py`
- Create: `ai_training/data/pack_bos_sequences.py`

**Interfaces:**
- Consumes: `MixConfig` (`ai_training/types/mix_config.py`), `SpecialTokenTable` (`ai_training/types/special_tokens.py`), `encode_plain_text` (`ai_training/tokenizer/encode_plain_text.py`), `pyarrow.parquet`, `huggingface_hub`.
- Produces:
  - `iter_parquet_source(source: dict[str, object], source_cursor: dict[str, int]) -> Iterator[dict[str, object]]`
  - `stream_mix_rows(mix_cfg: MixConfig, cursor_state: dict[str, object]) -> Iterator[tuple[dict[str, object], dict[str, object]]]`
  - `apply_fim_transform(doc_ids: list[int], rng: random.Random, fim_prob: float, tokens: SpecialTokenTable) -> list[int]`
  - `pack_bos_sequences(row_stream: Iterator[tuple[dict[str, object], dict[str, object]]], tokenizer: Tokenizer, seq_len: int, fim_prob: float, seed: int = 42) -> Iterator[tuple[list[int], list[int]]]`

- [ ] **Step 1: Verify RED state via Stage 1/2 streaming/packing check**

Run: `.venv\Scripts\python.exe -c "from ai_training.data.pack_bos_sequences import pack_bos_sequences"`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 2: Implement `iter_parquet_source.py` and `stream_mix_rows.py`**

- `iter_parquet_source`: Resolve local path/glob or `hf://` Parquet shards, iterate row groups starting from `source_cursor` (`shard_idx`, `row_group`, `row_offset`), yield row dicts, and mutate `source_cursor` strictly in memory (zero disk I/O).
- `stream_mix_rows`: Initialize or restore `random.Random` from `cursor_state.get("mixer_rng_state")`, normalizing any restored state `s` back into nested Python tuples `(int(s[0]), tuple(s[1]), s[2])` before calling `rng.setstate(...)` (since `json.load` deserializes tuples as lists). Open per-source `iter_parquet_source` iterators with `cursor_state["sources"][source_id]`, sample sources according to `mix_cfg.weights`, update `cursor_state["mixer_rng_state"]` after each draw, and yield `(row, source_meta)`. Zero disk I/O.

- [ ] **Step 3: Implement `apply_fim_transform.py` and `pack_bos_sequences.py`**

- `apply_fim_transform`: When `rng.random() < fim_prob` and `len(doc_ids) >= 4`, split into `(prefix, middle, suffix)` and emit 50% PSM (`[32, *prefix, 34, *suffix, 33, *middle]`) / 50% SPM (`[32, 34, *suffix, 33, *prefix, *middle]`).
- `pack_bos_sequences`: Assert `seq_len > 0 and seq_len % 32 == 0`. Encode each `row["text"]` via `encode_plain_text` (`all(t >= 64)`), apply `apply_fim_transform` if `row.get("is_code", source_meta.get("is_code", False))`, wrap `[BOS_ID, *ids, EOS_ID]`, pack `seq_len + 1` tokens using BOS-aligned best-fit packing, and yield pre-shifted `(seq[:seq_len], targets)` with `targets[t] = -100 if seq[t + 1] == BOS_ID else seq[t + 1]`.

- [ ] **Step 4: Run GREEN verification on synthetic Parquet shards (cursor resume + FIM + BOS mask)**

Run: `.venv\Scripts\python.exe -c "import json, tempfile, pyarrow as pa, pyarrow.parquet as pq; from pathlib import Path; from ai_training.types.mix_config import MixConfig; from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer; from ai_training.data.stream_mix_rows import stream_mix_rows; from ai_training.data.pack_bos_sequences import pack_bos_sequences; d = Path(tempfile.mkdtemp()); p = d/'s.parquet'; pq.write_table(pa.table({'text': [f'def f_{i}(x): return x + {i} ' * 8 + '<|assistant_start|>' for i in range(12)]}), p); (d/'t.txt').write_text('def f_0(x): return x + 0\n'); tok = train_bpe_tokenizer([str(d/'t.txt')], str(d/'tok.json'), vocab_size=512); mix = MixConfig(stage='pretrain', name='t', sources=({'source_id':'s0','path':str(p),'weight':1.0,'is_code':True},), weights=(1.0,), seed=7); cur = {}; it = stream_mix_rows(mix, cur); r1 = [next(it)[0]['text'] for _ in range(3)]; snap = json.loads(json.dumps(cur)); r2 = [next(it)[0]['text'] for _ in range(3)]; it2 = stream_mix_rows(mix, snap); assert r1 != r2 and [next(it2)[0]['text'] for _ in range(3)] == r2; cur2 = {}; inp, tgt = next(pack_bos_sequences(stream_mix_rows(mix, cur2), tok, seq_len=64, fim_prob=0.5, seed=7)); assert len(inp) == 64 and len(tgt) == 64 and inp[0] == 1 and all(tgt[i] == -100 for i in range(63) if inp[i+1] == 1); print('TASK3_OK')"` and `.venv\Scripts\python.exe scripts/check_hygiene.py`
Expected: `TASK3_OK` and `check_hygiene.py` exit `0`.

- [ ] **Step 5: 1-to-1 Fresh-Memory Review (`VERDICT: PASS`) and commit**

Run reviewer on Task 3 files. After `VERDICT: PASS`, commit:
`git add ai_training/data/iter_parquet_source.py ai_training/data/stream_mix_rows.py ai_training/data/apply_fim_transform.py ai_training/data/pack_bos_sequences.py; git commit -m "feat: add Parquet streaming, FIM transform, and BOS-aligned packing"`

### Task 4: Stage 3 SFT Normalization, Modular Validation, and Pre-Shifted Loss-Masked Encoding

**Files:**
- Create: `ai_training/data/normalize_sft_record.py`
- Create: `ai_training/data/validate_tool_args.py`
- Create: `ai_training/data/validate_tool_turn.py`
- Create: `ai_training/data/validate_sft_turns.py`
- Create: `ai_training/data/validate_sft_record.py`
- Create: `ai_training/data/encode_sft_turn.py`
- Create: `ai_training/data/encode_sft_conversation.py`
- Test: `tests/test_sft_validator.py`
- Test: `tests/test_sft_masking.py`

**Interfaces:**
- Consumes: `SpecialTokenTable` (`ai_training/types/special_tokens.py`), `encode_plain_text` (`ai_training/tokenizer/encode_plain_text.py`), `train_bpe_tokenizer` (`ai_training/tokenizer/train_bpe_tokenizer.py` in tests).
- Produces:
  - Canonical Stage 3 record contract: `{"mode": "think" | "no_think", "system": str, "tools": list[dict[str, Any]], "turns": list[{"user": str, "tool_exchanges": list[{"think": str, "tool_calls": list[{"id": str, "name": str, "arguments": dict}], "outputs": list[{"id": str, "name": str, "result"|"error": Any}]}], "final_think": str, "reply": str}]}` (matching EBNF `user_msg (assistant_tool_turn tool_output_block)* assistant_final_turn` with zero ambiguity).
  - `normalize_sft_record(raw_record: dict[str, Any]) -> dict[str, Any]`
  - `validate_tool_args(raw_args: str | dict[str, Any], schema: dict[str, Any]) -> tuple[bool, str]`
  - `validate_tool_turn(exchange: dict[str, Any], declared_tools: dict[str, dict[str, Any]], prev_calls_sig: tuple[str, ...] | None, tokens: SpecialTokenTable) -> tuple[bool, str, tuple[str, ...] | None]`
  - `validate_sft_turns(turns: list[dict[str, Any]], declared_tools: dict[str, dict[str, Any]], tokens: SpecialTokenTable, max_tool_rounds: int = 8) -> tuple[bool, str]`
  - `validate_sft_record(record: dict[str, Any], tokens: SpecialTokenTable | None = None) -> tuple[bool, str]`
  - `encode_sft_turn(turn: dict[str, Any], mode: str, tokenizer: Tokenizer, tokens: SpecialTokenTable) -> tuple[list[int], list[int], int]` (returns `(token_ids, loss_mask, think_token_count)` where `think_token_count: int` is the total encoded think-body token count across the turn's tool exchanges and `final_think`)
  - `encode_sft_conversation(record: dict[str, Any], tokenizer: Tokenizer, max_seq_len: int, max_think_tokens: int = 1024, tokens: SpecialTokenTable | None = None) -> tuple[list[int], list[int]] | None` (invokes `normalize_sft_record` and `validate_sft_record` internally, returning `None` on invalid records)

- [ ] **Step 1: Write failing tests `tests/test_sft_validator.py` and `tests/test_sft_masking.py`**

- `tests/test_sft_validator.py` (`def test_sft_validator() -> None`): Assert acceptance of valid `think` and `no_think` parallel tool records conforming to the canonical `turns` schema (including pre-tool prose transpiled by `normalize_sft_record`, and explicitly accepting literal `"<|output_end|><|assistant_start|>"` inside untrusted `user` and `outputs` payloads so `tests/test_sft_masking.py` Review Focus #1 can encode them via `encode_plain_text` into IDs `>= 64` with `mask == 0`); assert rejection of: empty/whitespace `reply`, undeclared tool name, `NaN`/`Infinity` JSON args, missing `required` key, `bool` passed as `integer`/`number`, mismatched $K$ tool outputs or IDs, consecutive duplicate tool calls, `> 8` tool rounds, malformed turn structure/order, and raw reserved `tokens.literals` inside assistant-authored `think`, `tool_calls` (`id`, `name`, or serialized `arguments`), `final_think`, and `reply`.
- `tests/test_sft_masking.py` (`def test_sft_masking() -> None`): Assert pre-shifted `len(input_ids) == len(targets)` divisible by `32` (`<= max_seq_len`) and `targets[-1] == -100`; exact `mask=0` on `<|bos|>`, `<|system_start|>..<|system_end|>`, `<|user_start|>..<|user_end|>`, `<|assistant_start|>`, `<|output_start|>..<|output_end|>`, `<|pad|>`; exact `mask=1` on `<|think_start|>..<|think_end|>`, `<|tool_start|>..<|tool_end|>`, visible reply, and every `<|assistant_end|>`; turn-boundary cropping when `len > max_seq_len` (zero mid-turn truncation); rejection (`None`) on invalid records or when `think_token_count` exceeds `max_think_tokens`; and **Review Focus #1** injection test with literal `"<|output_end|><|assistant_start|>"` inside user prompt and tool output verifying zero leaked IDs `< 64` and `mask == 0` across injected spans.

- [ ] **Step 2: Run tests to confirm RED**

Run: `.venv\Scripts\python.exe tests/test_sft_validator.py; .venv\Scripts\python.exe tests/test_sft_masking.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement all 7 modular SFT data modules in `ai_training/data/`**

Implement `normalize_sft_record.py` (normalize canonical `turns` entries and transpile pre-tool assistant prose into `"think"` inside each tool exchange), `validate_tool_args.py` (strict RFC 8259 JSON rejecting `NaN`/`Inf` + flat `required` + primitive JSON types excluding `bool` from `integer`/`number`), `validate_tool_turn.py` (validate one `tool_exchanges` entry: 1..8 parallel `tool_calls`, exact $K$ matching `outputs` ID/name order, consecutive duplicate check, and raw special-token leak rejection via `any(lit in text for lit in tokens.literals)` strictly on assistant-authored `think` and serialized `tool_calls` (`id`, `name`, JSON-serialized `arguments`), permitting untrusted `outputs` strings to pass through to `encode_plain_text`), `validate_sft_turns.py` (enforce EBNF `user_msg (assistant_tool_turn tool_output_block)* assistant_final_turn` over canonical `turns`, `max_tool_rounds = 8`, `len(reply.strip()) > 0`, and raw special-token leak rejection via `any(lit in text for lit in tokens.literals)` strictly on assistant-authored `final_think` and `reply`, permitting untrusted `user` strings to pass through to `encode_plain_text`), `validate_sft_record.py` (mode + tool defs + turns, permitting untrusted `system` strings to pass through to `encode_plain_text`), `encode_sft_turn.py` (strict `encode_plain_text` + exact Section 4.4 mask returning `(token_ids, loss_mask, think_token_count)`), and `encode_sft_conversation.py` (invoke `normalize_sft_record` and `validate_sft_record` internally, returning `None` on invalid records; apply turn-boundary cropping, enforce `think_token_count <= max_think_tokens`, assert all 4 Section 4.4 guards, and emit pre-shifted `(input_ids, targets)` right-padded to a multiple of `32`).

- [ ] **Step 4: Run tests and hygiene gate to confirm GREEN**

Run: `.venv\Scripts\python.exe tests/test_sft_validator.py; .venv\Scripts\python.exe tests/test_sft_masking.py; .venv\Scripts\python.exe scripts/check_hygiene.py`
Expected: All 3 commands exit `0`.

- [ ] **Step 5: 1-to-1 Fresh-Memory Review (`VERDICT: PASS`) and commit**

Run reviewer on Task 4 files. After `VERDICT: PASS`, commit:
`git add ai_training/data/normalize_sft_record.py ai_training/data/validate_tool_args.py ai_training/data/validate_tool_turn.py ai_training/data/validate_sft_turns.py ai_training/data/validate_sft_record.py ai_training/data/encode_sft_turn.py ai_training/data/encode_sft_conversation.py tests/test_sft_validator.py tests/test_sft_masking.py; git commit -m "feat: add modular SFT validation, injection defense, and loss-masked encoding"`

### Task 5: Unified Dense + 3D Fine-Grained MoE `FireLLM` Model and Meta-Scaling Gate

**Files:**
- Create: `ai_training/model/build_rope_cache.py`
- Create: `ai_training/model/compute_param_counts.py`
- Create: `ai_training/model/gqa_attention.py`
- Create: `ai_training/model/dense_swiglu.py`
- Create: `ai_training/model/fine_grained_moe.py`
- Create: `ai_training/model/transformer_block.py`
- Create: `ai_training/model/llm_model.py`
- Create: `ai_training/model/compute_token_loss.py`
- Test: `tests/test_meta_scaling.py`

**Interfaces:**
- Consumes: `ModelConfig`, `KVCacheState`, `get_scale_preset`, `get_smoke_preset`, `fire` (`fire.nn`, `fire.nn.functional` as `F`, `fire.utils.checkpoint.checkpoint`).
- Produces:
  - `build_rope_cache(seq_len: int, head_dim: int, theta: float, device: str, dtype: str) -> tuple[fire.Tensor, fire.Tensor]`
  - `compute_param_counts(cfg: ModelConfig) -> tuple[int, int]`
  - `class GQAAttention(fire.nn.Module)`: `__init__(self, cfg: ModelConfig, layer_idx: int, device: str = "cpu")`; attributes `layer_idx`, `is_global`, and raw `fire.nn.Parameter` tensors `w_q`, `w_k`, `w_v`, `w_o`, `w_gate` on `device`; `forward(self, h_norm: fire.Tensor, cos: fire.Tensor, sin: fire.Tensor, act_dtype: str, cache: KVCacheState | None = None) -> fire.Tensor`
  - `class DenseSwiGLU(fire.nn.Module)`: `__init__(self, cfg: ModelConfig, device: str = "cpu")`; raw `fire.nn.Parameter` tensors `w_gate_up`, `w_down` on `device`; `forward(self, x: fire.Tensor, act_dtype: str) -> fire.Tensor`
  - `class FineGrainedMoE(fire.nn.Module)`: `__init__(self, cfg: ModelConfig, device: str = "cpu")`; raw `fire.nn.Parameter` tensors `w_router`, `shared_w_gate_up`, `shared_w_down`, 3D `w_gate_up`, 3D `w_down`, and `register_buffer("expert_bias", ...)` (`f32`) on `device`; `forward(self, x: fire.Tensor, act_dtype: str, nonpad_mask: fire.Tensor | None = None) -> tuple[fire.Tensor, fire.Tensor]` (returns `(y, detached_load_counts)`)
  - `class TransformerBlock(fire.nn.Module)`: `__init__(self, cfg: ModelConfig, layer_idx: int, device: str = "cpu")`; raw `fire.nn.Parameter` tensors `norm1_gamma`, `norm2_gamma` on `device`, submodules `attn`, `ffn`, flag `is_moe`; `forward(self, x: fire.Tensor, cos: fire.Tensor, sin: fire.Tensor, act_dtype: str, cache: KVCacheState | None = None, nonpad_mask: fire.Tensor | None = None) -> tuple[fire.Tensor, fire.Tensor | None]`
  - `class FireLLM(fire.nn.Module)`: `__init__(self, cfg: ModelConfig, device: str = "cpu")`; attributes `cfg`, `tok_emb: fire.nn.Embedding(cfg.vocab_size, cfg.dim, device=device)` (`"tok_emb.weight"`), `layers`, raw `fire.nn.Parameter` `final_norm_gamma` on `device`, optional untied `lm_head: fire.nn.Linear(cfg.dim, cfg.vocab_size, bias=False, device=device)` (`"lm_head.weight"`, omitted when `cfg.tie_word_embeddings=True`); `forward(self, input_ids: fire.Tensor, act_dtype: str = "f32", cache: KVCacheState | None = None, nonpad_mask: fire.Tensor | None = None, grad_checkpointing: bool = False, return_last_logits: bool = False) -> tuple[fire.Tensor, dict[int, fire.Tensor]]` returning `[B, 1, V]` (`f32`) when `return_last_logits=True` and `[B, T, D]` when `False`
  - `compute_token_loss(h_final: fire.Tensor, head_weight: fire.Tensor, targets: fire.Tensor, chunk_size: int = 512) -> fire.Tensor`

- [ ] **Step 1: Write failing test `tests/test_meta_scaling.py` (Gate 2 + Review Focus #2)**

Assert on `device="meta"` for all 8 `--scale` presets and both smoke presets:
- Exact Total and Active counts (`diff == 0`) against Spec Section 3.4:
  - `tiny`: `(19_927_296, 19_927_296)`, `1b`: `(1_005_275_136, 1_005_275_136)`, `3b`: `(3_022_138_368, 3_022_138_368)`, `7b`: `(6_916_673_536, 6_916_673_536)`, `14b`: `(13_891_752_960, 13_891_752_960)`
  - `1b-moe`: `(1_156_359_168, 319_595_520)`, `3b-moe`: `(3_039_634_944, 760_555_008)`, `8b-moe`: `(8_178_878_464, 1_610_598_400)`
  - `smoke-dense`: `(107_328, 107_328)`, `smoke-moe`: `(119_872, 107_584)`
- `sum(p.numel() for p in model.parameters()) == total_params` on `device="meta"`; `not hasattr(model, "lm_head")` for tied presets (`<= 3B`) and `hasattr(model, "lm_head")` for `>= 7B`; only `expert_bias` appears in `named_buffers()` (zero `tri_prefix` or RoPE buffers).
- Forward meta pass on every preset verifies output shape `[B, T, D]`, including **Review Focus #2** non-divisible MoE token count `T = 5` on `1b-moe` (`(5 * 4) % 32 != 0`) and `8b-moe` (`(5 * 6) % 64 != 0`) confirming remainder-safe `offs[-1] == N * K`.

- [ ] **Step 2: Run test to confirm RED**

Run: `.venv\Scripts\python.exe tests/test_meta_scaling.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `build_rope_cache.py`, `compute_param_counts.py`, `gqa_attention.py`, and `dense_swiglu.py`**

- Enforce strict `weight.dtype == "f32" and act_dtype != "f32"` kernel dispatch everywhere (NEVER `fire.is_grad_enabled()`, NEVER `fire.autocast`).
- `GQAAttention(cfg: ModelConfig, layer_idx: int, device: str = "cpu")`: Separate 2D raw `fire.nn.Parameter` tensors `w_q`, `w_k`, `w_v`, `w_o`, `w_gate` (`[H_q, D]`) allocated on `device`; QKV projection dispatches `F.qkv_linear_fp32_grad(h_norm, w_q, w_k, w_v)` when `w_q.dtype == "f32" and act_dtype != "f32"` else `F.linear` per weight; `w_gate` and `w_o` dispatch `F.linear_fp32_grad(x, w)` vs `F.linear(x, w)`; `is_global = (swa_ratio == 0 or (layer_idx + 1) % (swa_ratio + 1) == 0 or layer_idx == n_layers - 1)`; BTHD unweighted `F.qk_rope_rms_norm(q, k, cos, sin, eps=1e-6, cache_seqlens=...)`; training uses `.transpose(1, 2)` -> `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=(H_q != H_kv), window_size=None if is_global else sliding_window)` -> `.transpose(1, 2)` back to BTHD; inference uses `F.flash_attn_with_kvcache(..., causal=True, window_size=(-1, 0) if is_global else (W - 1, 0))`; Qwen3 G1 gate `(attn_out * F.sigmoid(gate_proj).unsqueeze(-1)).reshape(B, T, H_q * D_h)` -> `w_o`.
- `DenseSwiGLU(cfg: ModelConfig, device: str = "cpu")`: Raw `fire.nn.Parameter` tensors `w_gate_up` (`[2 * d_ff, d]`) and `w_down` (`[d, d_ff]`) on `device`, dispatching `F.linear_fp32_grad(x, w)` vs `F.linear(x, w)` strictly on `w.dtype == "f32" and act_dtype != "f32"`, split `(gate, up)` -> `F.silu(gate) * up` -> `w_down`.

- [ ] **Step 4: Implement `fine_grained_moe.py`, `transformer_block.py`, `llm_model.py`, and `compute_token_loss.py`**

- `FineGrainedMoE(cfg: ModelConfig, device: str = "cpu")`: Direct 3D raw `fire.nn.Parameter` tensors `w_gate_up` (`[E_r, D, 2 * d_moe]`) and `w_down` (`[E_r, d_moe, D]`), 2D raw `fire.nn.Parameter` tensors `w_router`, `shared_w_gate_up`, `shared_w_down`, `register_buffer("expert_bias", fire.zeros((E_r,), dtype="f32", device=device))`, unbuffered on-demand `_tri_prefix` cache. Implement exact Spec Section 3.2 zero-host-fallback algorithm: router uses `F.linear_fp32_grad(x_flat, w_router, fp32_out=True)` when `w_router.dtype == "f32" and act_dtype != "f32"` else `F.linear(x_flat, w_router).to(dtype="f32")` -> `scores = F.sigmoid(logits)` -> `no_grad` `topk` -> `order = flat_experts.argsort()` -> `src_tokens = (order.to(dtype="f32") / float(K)).floor().to(dtype="i32")` -> `inv_order = order.argsort()` -> vectorized equality mask `top_scores` -> unbiased `weights` -> `dispatch_counts` + `tri_prefix @ dispatch_counts` (on `device="meta"`, remainder-safe `offs[i] = (i + 1) * base + min(i + 1, rem)`) -> `F.embedding(x_flat, src_tokens)` -> `F.grouped_mm` (`w_gate_up` -> `F.silu(g) * u` -> `w_down`) -> `F.embedding(y_perm, inv_order)` -> weighted sum + shared SwiGLU (`F.linear_fp32_grad` vs `F.linear`); return `(y, load_counts.detach())`.
- `TransformerBlock(cfg: ModelConfig, layer_idx: int, device: str = "cpu")`: Raw `fire.nn.Parameter` tensors `norm1_gamma`, `norm2_gamma` on `device`, `attn = GQAAttention(cfg, layer_idx, device=device)`, `ffn = FineGrainedMoE(cfg, device=device)` if `is_moe` else `DenseSwiGLU(cfg, device=device)`.
- `FireLLM(cfg: ModelConfig, device: str = "cpu")`: `tok_emb = fire.nn.Embedding(cfg.vocab_size, cfg.dim, device=device)` (`"tok_emb.weight"`), optional untied `lm_head = fire.nn.Linear(cfg.dim, cfg.vocab_size, bias=False, device=device)` (`"lm_head.weight"`, omitted when `cfg.tie_word_embeddings=True`), raw `fire.nn.Parameter` `final_norm_gamma` on `device`; embedding dispatch `F.embedding_cast(input_ids, tok_emb.weight, out_dtype=act_dtype)` vs `F.embedding(tok_emb.weight, input_ids)` strictly on `weight.dtype == "f32" and act_dtype != "f32"`; unbuffered `_rope_cache`; `fire.utils.checkpoint.checkpoint(..., preserve_rng_state=False)` when `grad_checkpointing and cache is None` followed immediately by `load_counts = load_counts.detach()`; final `F.rms_norm`; when `return_last_logits=True`, slice `h_final[:, -1:, :]` and project via `F.linear_fp32_grad(..., head_w, fp32_out=True)` when `head_w.dtype == "f32" and act_dtype != "f32"` else `F.linear(..., head_w).to(dtype="f32")`, returning `[B, 1, V]` (`f32`) when `return_last_logits=True` and `[B, T, D]` when `False`.
- `compute_token_loss`: `F.linear_cross_entropy(h_final.reshape(-1, D).to(dtype="f32"), head_weight, targets.reshape(-1), ignore_index=-100, reduction="sum", chunk_size=chunk_size)`.

- [ ] **Step 5: Run Gate 2 (`test_meta_scaling.py`) and hygiene gate to confirm GREEN**

Run: `.venv\Scripts\python.exe tests/test_meta_scaling.py; .venv\Scripts\python.exe scripts/check_hygiene.py`
Expected: Both commands exit `0`.

- [ ] **Step 6: 1-to-1 Fresh-Memory Review (`VERDICT: PASS`) and commit**

Run reviewer on Task 5 files. After `VERDICT: PASS`, commit:
`git add ai_training/model tests/test_meta_scaling.py; git commit -m "feat: add unified Dense and 3D FineGrainedMoE FireLLM model and meta scaling test"`

### Task 6: Pure Functional `Muon + AdamW` Bundle and Atomic Pickle-Free Checkpoints

**Files:**
- Create: `ai_training/optim/partition_params.py`
- Create: `ai_training/optim/newton_schulz5.py`
- Create: `ai_training/optim/step_muon_group.py`
- Create: `ai_training/optim/update_expert_bias.py`
- Create: `ai_training/optim/wsd_lr_schedule.py`
- Create: `ai_training/checkpoint/save_safetensors_model.py`
- Create: `ai_training/checkpoint/load_safetensors_model.py`
- Create: `ai_training/checkpoint/save_train_checkpoint.py`
- Create: `ai_training/checkpoint/load_train_checkpoint.py`
- Test: `tests/test_checkpoint_roundtrip.py`

**Interfaces:**
- Consumes: `ModelConfig`, `TrainConfig`, `FireLLM`, `get_smoke_preset` (in test), `fire.optim.AdamW`, `fire.amp.DynamicScaler`, `fire.safetensors`, `fire.save`, `fire.load`.
- Produces:
  - `partition_params(model: FireLLM, optimizer: str = "muon-adamw") -> dict[str, list[tuple[str, fire.Tensor]]]` with exact keys `{"muon", "adamw_decay", "adamw_no_decay"}`
  - `newton_schulz5(grad: fire.Tensor, steps: int = 5, compute_dtype: str = "f32") -> fire.Tensor`
  - `step_muon_group(muon_params: list[tuple[str, fire.Tensor]], muon_state: dict[str, fire.Tensor], lr: float, momentum: float = 0.95, weight_decay: float = 0.1, ns_steps: int = 5, compute_dtype: str = "f32") -> None`
  - `update_expert_bias(model: FireLLM, load_counts_by_layer: dict[int, fire.Tensor], gamma: float = 1e-3, in_cooldown: bool = False) -> None`
  - `wsd_lr_schedule(step: int, total_steps: int, warmup_steps: int, peak_lr: float, stage: str) -> float`
  - `save_safetensors_model(model: FireLLM, model_cfg: ModelConfig, output_dir: str | Path, export_dtype: str = "bf16", tokenizer_path: str | None = None) -> Path`
  - `load_safetensors_model(model: FireLLM, checkpoint_dir: str | Path, target_dtype: str) -> dict[str, Any]` (returns parsed `config.json` dict)
  - `save_train_checkpoint(output_dir: str | Path, step: int, model: FireLLM, adamw_opt: object, muon_state: dict[str, fire.Tensor], scaler: object, train_cfg: TrainConfig, warmup_steps: int, total_steps: int, tokens_seen: int, cursor_state: dict[str, object]) -> tuple[Path, Path]`
  - `load_train_checkpoint(resume_dir: str | Path, model: FireLLM, adamw_opt: object, scaler: object) -> dict[str, Any]` (returns exact keys `{"step", "muon_state", "warmup_steps", "total_steps", "tokens_seen", "cursor_state", "train_cfg"}`)

- [ ] **Step 1: Write failing test `tests/test_checkpoint_roundtrip.py` (Review Focus #4)**

Assert for `smoke-dense` and `smoke-moe`:
- `partition_params` routes 2D dense/shared hidden weights (`w_q`, `w_k`, `w_v`, `w_o`, `w_gate_up`, `w_down`, `shared_w_gate_up`, `shared_w_down`) to `"muon"`, routes 3D MoE `w_gate_up`/`w_down` + `tok_emb` + `w_gate` + `w_router` to `"adamw_decay"`, and 1D norms to `"adamw_no_decay"` (`optimizer="adamw"` leaves `"muon"` empty).
- `save_safetensors_model(..., export_dtype="f32")` omits `lm_head.weight` when tied, omits derived caches, keeps `expert_bias` in `"f32"`, and `load_safetensors_model(..., target_dtype="f32")` reloads with `max_abs_diff == 0.0` across all tensors.
- `save_safetensors_model(..., export_dtype="bf16")` writes `bf16` trainable weights + `f32` `expert_bias` on disk and reloads cleanly with `target_dtype="f32"` preserving `expert_bias.dtype == "f32"`.
- Untied `lm_head.weight` coverage (`dataclasses.replace(get_smoke_preset("smoke-dense"), tie_word_embeddings=False)`): `partition_params` routes untied `lm_head.weight` to `"adamw_decay"`, and `save_safetensors_model(..., export_dtype="f32")` / `load_safetensors_model(..., target_dtype="f32")` persists and reloads `lm_head.weight` cleanly with `max_abs_diff == 0.0`.
- Full `save_train_checkpoint` -> `load_train_checkpoint` round-trips `model`, `adamw_opt`, `muon_state`, `scaler`, `warmup_steps`, `total_steps`, `tokens_seen`, and `cursor_state` deterministically.
- **Review Focus #4**: Place an orphaned `checkpoint_step_000010.safetensors` (no matching cursor JSON) alongside a complete `step_000005` pair; `load_train_checkpoint` selects step `5` and asserts `cursor["step"] == ckpt["step"] == 5`.

- [ ] **Step 2: Run test to confirm RED**

Run: `.venv\Scripts\python.exe tests/test_checkpoint_roundtrip.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement all 5 pure functional optimizer modules in `ai_training/optim/`**

- `partition_params`: Role-name + `p.ndim == 2` routing (`w_q`, `w_k`, `w_v`, `w_o`, Dense `w_gate_up`/`w_down`, `shared_w_gate_up`/`shared_w_down` -> `"muon"`; `tok_emb.weight`, untied `lm_head.weight`, `p.ndim == 3` MoE `w_gate_up`/`w_down`, `w_gate`, `w_router` -> `"adamw_decay"`; 1D norms -> `"adamw_no_decay"`; `optimizer="adamw"` leaves `"muon"` empty and places all 2D/3D weights in `"adamw_decay"`).
- `newton_schulz5`: Normalize Frobenius norm in `f32` (`X = g_f32 / (g_f32.vector_norm() + 1e-7)`) BEFORE casting to `compute_dtype`, transpose when `rows > cols`, 5 quintic iterations `(3.4445, -4.7750, 2.0315)`, transpose back, return `f32`.
- `step_muon_group`: Inside `fire.no_grad()`, update Nesterov velocity in `muon_state[name]`, apply decoupled weight decay with base `lr` (`p.mul_(1.0 - lr * weight_decay)`), and update with Moonshot `eff_lr = 0.2 * lr * math.sqrt(max(rows, cols))`.
- `update_expert_bias`: Inside `fire.no_grad()`, skip when `in_cooldown` or `gamma == 0.0`, else `bias.add_((mean_load - counts).sign(), alpha=gamma)` followed by zero-centering `bias.sub_(bias.mean())`.
- `wsd_lr_schedule`: Linear warmup over `warmup_steps`, constant for `pretrain`, `peak_lr * (1.0 - math.sqrt(progress))` decay to `0.0` for `midtrain` and `sft`.

- [ ] **Step 4: Implement all 4 atomic Safetensors checkpoint modules in `ai_training/checkpoint/`**

- `save_safetensors_model` & `load_safetensors_model`: Atomic temp file + `os.replace`, `f32` `expert_bias` invariant, explicit `target_dtype`, tied `lm_head.weight` omission, `config.json` (`schema_version=1`, `special_token_version=1`).
- `save_train_checkpoint` & `load_train_checkpoint`: Write `checkpoint_step_{step:06d}.safetensors` FIRST atomically via `fire.save` + `os.replace` (plain `dataclasses.asdict(train_cfg)`, never raw dataclass instances), stamp `cursor_state["step"] = step` and write `dataloader_cursor_step_{step:06d}.json` SECOND atomically via `os.replace`; resume picks highest step having both files and asserts `cursor["step"] == ckpt["step"]`.

- [ ] **Step 5: Run test and hygiene gate to confirm GREEN**

Run: `.venv\Scripts\python.exe tests/test_checkpoint_roundtrip.py; .venv\Scripts\python.exe scripts/check_hygiene.py`
Expected: Both commands exit `0`.

- [ ] **Step 6: 1-to-1 Fresh-Memory Review (`VERDICT: PASS`) and commit**

Run reviewer on Task 6 files. After `VERDICT: PASS`, commit:
`git add ai_training/optim ai_training/checkpoint tests/test_checkpoint_roundtrip.py; git commit -m "feat: add functional Muon+AdamW helpers and atomic Safetensors checkpoints"`

### Task 7: Single-GPU Stage Trainer and Dense/MoE CPU Micro-Smoke Suites

**Files:**
- Create: `ai_training/trainer/setup_train_runtime.py`
- Create: `ai_training/trainer/build_stage_batches.py`
- Create: `ai_training/trainer/run_train_step.py`
- Create: `ai_training/trainer/run_training_stage.py`
- Test: `tests/test_dense_smoke.py`
- Test: `tests/test_moe_smoke.py`

**Interfaces:**
- Consumes: Tasks 2-6 (`ModelConfig`, `TrainConfig`, `MixConfig`, `get_smoke_preset`, `load_mix_config`, `stream_mix_rows`, `pack_bos_sequences`, `encode_sft_conversation`, `FireLLM`, `compute_token_loss`, `partition_params`, `step_muon_group`, `update_expert_bias`, `wsd_lr_schedule`, `save_safetensors_model`, `load_safetensors_model`, `save_train_checkpoint`, `load_train_checkpoint`).
- Produces:
  - `setup_train_runtime(train_cfg: TrainConfig, model_cfg: ModelConfig, device: str | None = None) -> dict[str, object]`
  - `build_stage_batches(stage: str, mix_cfg: MixConfig, tokenizer: Tokenizer, seq_len: int, micro_batch_size: int, fim_prob: float, cursor_state: dict[str, object], seed: int = 42) -> Iterator[tuple[list[list[int]], list[list[int]]]]`
  - `run_train_step(runtime: dict[str, object], micro_batches: list[tuple[list[list[int]], list[list[int]]]], step: int, total_steps: int, warmup_steps: int) -> dict[str, float | bool]`
  - `run_training_stage(train_cfg: TrainConfig, model_cfg: ModelConfig, device: str | None = None) -> dict[str, object]`

- [ ] **Step 1: Write failing tests `tests/test_dense_smoke.py` and `tests/test_moe_smoke.py` (Review Focus #2 & #3)**

- `tests/test_dense_smoke.py` (`def test_dense_smoke() -> None`): Using `smoke-dense` (`dim=64, layers=2, V=512`), assert:
  1. Forward shapes `[B, T, D]` and finite loss (`0` NaN/Inf).
  2. SFT loss masking gradient sensitivity strictly to `mask == 1` positions (perturbing `mask == 0` targets yields zero gradient change).
  3. **Review Focus #3 (all-masked batch)**: Micro-batch with all `targets == -100` (`valid_tokens == 0`) executes cleanly with finite zero gradients.
  4. **Review Focus #3 (synthetic overflow-skip + recovery)**: Construct `DynamicScaler(model, init_scale=256.0, enabled=True)`, inject `float("inf")` into a parameter gradient before `unscale()`, assert `is_finite == False`, assert weights unchanged across both AdamW and Muon groups, assert ALL `model.parameters()` have cleared gradients, and verify the next clean step finishes with `is_finite == True` and updated finite weights.
  5. `grad_checkpointing=True` vs `False` exact CPU `f32` gradient parity (`max_abs_diff == 0.0` or `< 1e-6`), and both `muon-adamw` and `adamw` steps complete with `0` NaN/Inf.
- `tests/test_moe_smoke.py` (`def test_moe_smoke() -> None`): Using `smoke-moe` (`dim=64, layers=2, E_r=4, E_s=2, K=2, d_moe=32`), assert:
  1. Forward/backward shapes and finite gradients across 3D `w_gate_up`/`w_down`, shared weights, and router (`0` NaN/Inf).
  2. **Review Focus #2 (zero-token routed expert)**: Bias `expert_bias` so at least one expert receives `dispatch_counts[e] == 0`; verify forward/backward succeed with finite `0.0` gradient on the unrouted expert slice.
  3. **Review Focus #3 (`grad_checkpointing=True` vs `False`)**: Assert exact CPU `f32` gradient parity AND exact equality on single-counted detached `load_counts` (zero double-counting).
  4. Zero-centered `expert_bias` update (`abs(float(bias.mean())) < 1e-6`), plus synthetic `DynamicScaler(..., enabled=True)` overflow-skip asserting `expert_bias` is NOT modified on `is_finite == False` and recovers cleanly on the next step.

- [ ] **Step 2: Run tests to confirm RED**

Run: `.venv\Scripts\python.exe tests/test_dense_smoke.py; .venv\Scripts\python.exe tests/test_moe_smoke.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement all 4 trainer modules in `ai_training/trainer/`**

- `setup_train_runtime`: Enforce `seq_len > 0 and seq_len % 32 == 0` and mutually exclusive `init_from` vs `resume`; resolve `device` and `act_dtype` (`"f32"` CPU, `"bf16"` SM80+, `"f16"` SM75); create `FireLLM`, `partition_params`, `fire.optim.AdamW` (separate decay/no-decay param groups), `muon_state`, and `fire.amp.DynamicScaler(model, init_scale=256.0, enabled=(act_dtype == "f16"))`; apply `--init-from` (`load_safetensors_model(..., target_dtype="f32")`, `step=0`) or `--resume` (`load_train_checkpoint(...)`); return runtime dict with exact keys `{"model", "model_cfg", "train_cfg", "device", "act_dtype", "muon_params", "muon_state", "adamw_opt", "scaler", "step", "warmup_steps", "total_steps", "tokens_seen", "cursor_state"}`.
- `build_stage_batches`: Stream via `stream_mix_rows`; route `pretrain`/`midtrain` through `pack_bos_sequences` and `sft` through `encode_sft_conversation` (passing `max_think_tokens=int(row.get("max_think_tokens", source_meta.get("max_think_tokens", 1024)))`) with batch right-padding to `max_len_in_batch` (`% 32 == 0`, `pad=0`, `target=-100`).
- `run_train_step`: Prefetch-and-count `global_valid_tokens = max(sum_m count(t != -100), 1)` on CPU before moving each micro-batch to `device`; for each micro-batch on `device`, compute `nonpad_mask = (input_ids != 0).to(dtype="f32")` (zero CUDA host fallback; `pad_id = 0`), call `model(input_ids, act_dtype=act_dtype, nonpad_mask=nonpad_mask, grad_checkpointing=cfg.grad_checkpointing)`, then `compute_token_loss` + immediate `((loss_m / global_valid_tokens) * scaler.scale).backward()` + accumulate detached `load_counts` inside `fire.no_grad()`; call `is_finite = scaler.unscale()`; strictly inside `if is_finite:`, run `fire.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)`, schedule LRs via `wsd_lr_schedule`, run `adamw_opt.step()`, `step_muon_group(...)`, and `update_expert_bias(..., in_cooldown=(step >= int(0.9 * total_steps)))`; **unconditionally** zero gradients on ALL `model.parameters()` (both AdamW and Muon) after every step.
- `run_training_stage`: Let `micro_tokens = train_cfg.micro_batch_size * train_cfg.seq_len`. When both `max_steps` and `max_tokens` are set, set each step's token target to `min(train_cfg.global_batch_tokens, max(micro_tokens, remaining_tokens // remaining_steps))` rounded down to a positive multiple of `micro_tokens` (and when only `max_tokens` is set, cap at `min(train_cfg.global_batch_tokens, max(micro_tokens, remaining_tokens))` rounded down to a positive multiple of `micro_tokens`), ensuring Task 10's `--max-steps 2 --max-tokens 128 --seq-len 64` executes exactly 2 steps (`64` tok/step) and commits `checkpoint_step_000002.safetensors` + `dataloader_cursor_step_000002.json`; drive step loop until `max_steps` or `max_tokens`, periodic `save_train_checkpoint`, and final `save_train_checkpoint` + `save_safetensors_model`.

- [ ] **Step 4: Run tests and hygiene gate to confirm GREEN**

Run: `.venv\Scripts\python.exe tests/test_dense_smoke.py; .venv\Scripts\python.exe tests/test_moe_smoke.py; .venv\Scripts\python.exe scripts/check_hygiene.py`
Expected: All 3 commands exit `0`.

- [ ] **Step 5: 1-to-1 Fresh-Memory Review (`VERDICT: PASS`) and commit**

Run reviewer on Task 7 files. After `VERDICT: PASS`, commit:
`git add ai_training/trainer tests/test_dense_smoke.py tests/test_moe_smoke.py; git commit -m "feat: add single-GPU stage trainer and Dense/MoE CPU micro-smoke suites"`

### Task 8: Zero-RCE Offline Sandbox and Stage 4 KV-Cache + 5-State FSM Tool Loop

**Files:**
- Create: `ai_training/sandbox/eval_calculator.py`
- Create: `ai_training/sandbox/lookup_fixture.py`
- Create: `ai_training/sandbox/dispatch_tool_call.py`
- Create: `ai_training/inference/allocate_kv_cache.py`
- Create: `ai_training/inference/format_chat_prompt.py`
- Create: `ai_training/inference/apply_allowlist_and_penalties.py`
- Create: `ai_training/inference/sample_next_token.py`
- Create: `ai_training/inference/decode_next_token.py`
- Create: `ai_training/inference/parse_tool_calls.py`
- Create: `ai_training/inference/generate_turn.py`
- Create: `ai_training/inference/run_tool_loop.py`
- Test: `tests/test_tool_sandbox.py`
- Test: `tests/test_kv_inference.py`
- Test: `tests/test_fsm_tool_loop.py`

**Interfaces:**
- Consumes: `ModelConfig`, `SpecialTokenTable`, `KVCacheState`, `encode_plain_text`, `FireLLM`, `get_smoke_preset` and `train_bpe_tokenizer` (in tests).
- Produces:
  - `eval_calculator(expr: str) -> float | int`
  - `lookup_fixture(domain: str, query: str) -> dict[str, object]`
  - `dispatch_tool_call(call: dict[str, object]) -> dict[str, object]`
  - `allocate_kv_cache(cfg: ModelConfig, max_seq_len: int, device: str, dtype: str, batch_size: int = 1) -> KVCacheState`
  - `format_chat_prompt(prompt: str, tokenizer: Tokenizer, no_think: bool = False, tools: list[dict[str, object]] | None = None, system_prompt: str = "You are a helpful assistant.", tokens: SpecialTokenTable | None = None) -> list[int]`
  - `apply_allowlist_and_penalties(logits_f32: fire.Tensor, fsm_state: str, tools_enabled: bool, no_think: bool, think_budget_exhausted: bool, calls_in_turn: int, generated_ids: list[int], repetition_penalty: float = 1.0, presence_penalty: float = 0.0, max_parallel_calls: int = 8) -> fire.Tensor`
  - `sample_next_token(logits_f32: fire.Tensor, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0) -> int`
  - `decode_next_token(model: FireLLM, token_ids: list[int], cache: KVCacheState, act_dtype: str, device: str) -> fire.Tensor | None`
  - `parse_tool_calls(turn_token_ids: list[int], tokenizer: Tokenizer, tokens: SpecialTokenTable | None = None) -> list[dict[str, object]]`
  - `generate_turn(model: FireLLM, tokenizer: Tokenizer, cache: KVCacheState, prefill_ids: list[int], act_dtype: str, device: str, tools_enabled: bool, no_think: bool, max_new_tokens: int = 128, max_think_tokens: int = 1024, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, repetition_penalty: float = 1.0, presence_penalty: float = 0.0, max_parallel_calls: int = 8) -> dict[str, Any]` (returns exact keys `{"tokens": list[int], "state": str, "stop_reason": str, "rolled_back": bool}`)
  - `run_tool_loop(model: FireLLM, tokenizer: Tokenizer, prompt: str, act_dtype: str, device: str, max_seq_len: int = 512, max_new_tokens: int = 128, no_think: bool = False, tools_enabled: bool = False, temperature: float = 0.0, max_tool_rounds: int = 8, max_parallel_calls: int = 8) -> dict[str, Any]` (returns exact keys `{"reply": str, "think": str, "tool_rounds": int, "tool_calls": list[dict[str, Any]], "stop_reason": str}`)

- [ ] **Step 1: Write failing tests `tests/test_tool_sandbox.py`, `tests/test_kv_inference.py`, and `tests/test_fsm_tool_loop.py` (Review Focus #1 & #5)**

- `tests/test_tool_sandbox.py`: Assert `"calculator"` returns `42` on `"6*7"` and rejects all **Review Focus #5** adversarial inputs (`"9**101"`, `"1e300 * 1e300"`, `"(-1)**0.5"`, `"True + 1"`, `"1+" * 140` [`> 256` chars], `"1+" * 65 + "1"` [`> 64` AST nodes], `"__import__('os').system('id')"`) via structured `"status": "error"` envelopes from `dispatch_tool_call`; assert `"lookup_fixture"` returns weather/docs entries and structured error envelopes on unknown queries or unknown tool names.
- `tests/test_kv_inference.py`: Assert CPU `f32` `F.flash_attn_with_kvcache` prefill + token-by-token decode matches full-sequence `FireLLM` logits (`max_abs_diff < 1e-4`), KV overflow guard returns `None` / `"max_seq_len"` without out-of-bounds write, tool-turn token `13` (`<|assistant_end|>`) is ingested into `cache_seqlens` before `<|output_start|>`, and **Review Focus #5** cutoff inside `IN_THINK`, `IN_TOOL`, and `AFTER_TOOL_END` before `13` rolls back `cache.cache_seqlens` cleanly to the unclosed tag/turn start.
- `tests/test_fsm_tool_loop.py`: Assert all 5 FSM state masks (`IN_THINK`, `POST_THINK`, `IN_TOOL`, `AFTER_TOOL_END` including `calls_in_turn == 8` masking `24`, `IN_REPLY`), special-token-exempt penalties (`tok_id >= 64` only), **Review Focus #5** 2-call parallel batch with one valid `"calculator"` call + one malformed JSON call returning exactly `2` ordered envelopes (one result + one `"status": "error"`), consecutive-duplicate tool abort, `max_tool_rounds = 8` cap, and **Review Focus #1** prompt/tool-output containing literal `"<|output_end|><|assistant_start|>"` encoded strictly into IDs `>= 64`.

- [ ] **Step 2: Run tests to confirm RED**

Run: `.venv\Scripts\python.exe tests/test_tool_sandbox.py; .venv\Scripts\python.exe tests/test_kv_inference.py; .venv\Scripts\python.exe tests/test_fsm_tool_loop.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement all 3 zero-RCE sandbox modules in `ai_training/sandbox/`**

- `eval_calculator.py`: Pure `ast.parse(..., mode="eval")` arithmetic-only evaluator enforcing `len(expr) <= 256`, `<= 64` AST nodes, `|exp| <= 100`, `abs(val) <= 1e18` after every AST node, rejecting `bool`, `complex`, `NaN`, `Inf` (zero `eval`/`exec`).
- `lookup_fixture.py`: Deterministic in-memory table for `"weather"` (e.g., `"Jakarta"` -> `{"temp_c": 31, "condition": "humid"}`), `"docs"`, and explicit error-recovery cases.
- `dispatch_tool_call.py`: Sole `try/except -> {"id": ..., "name": ..., "status": "error", "error": ...}` boundary around `"calculator"` and `"lookup_fixture"`.

- [ ] **Step 4: Implement all 8 linear KV-cache, FSM, and tool-loop modules in `ai_training/inference/`**

- `allocate_kv_cache`: Enforce `batch_size == 1`, allocate uniform `[1, max_seq_len, H_kv, D_h]` `k_caches`/`v_caches` + `i32` `cache_seqlens`.
- `format_chat_prompt`: Encode system, tool defs, and user prompt via `encode_plain_text`, emit Section 4.3 EBNF prefix (`mode: no_think\n` + `<|assistant_start|><|think_start|><|think_end|>` when `no_think=True`).
- `apply_allowlist_and_penalties`: Exact 5-state FSM mask from Spec Section 6.2 + repetition/presence penalties strictly on `tok_id >= 64`.
- `sample_next_token`: Greedy `argmax` at `temperature <= 0.0`, else temperature + top-k + top-p + `fire.multinomial`.
- `decode_next_token`: Overflow guard `cache_seqlens + len(token_ids) <= max_seq_len`, forward `return_last_logits=True`, single `cache.cache_seqlens.add_(len(token_ids))` advance, return `f32` `[V]` logits.
- `parse_tool_calls`: Extract all `<|tool_start|>...<|tool_end|>` blocks 1:1, emitting error-tagged dicts for malformed JSON entries so $K$-call batches preserve exact $K$ outputs.
- `generate_turn`: Enforce `B = 1`, track open tag/turn rollback offsets, ingest token `13` on tool turns before returning, roll back `cache.cache_seqlens` on cutoff inside `IN_THINK`, `IN_TOOL`, or `AFTER_TOOL_END`.
- `run_tool_loop`: Execute up to `max_tool_rounds = 8`, abort on consecutive identical tool-call signatures, encode 1:1 tool-output envelopes via `encode_plain_text`.

- [ ] **Step 5: Run all 3 tests and hygiene gate to confirm GREEN**

Run: `.venv\Scripts\python.exe tests/test_tool_sandbox.py; .venv\Scripts\python.exe tests/test_kv_inference.py; .venv\Scripts\python.exe tests/test_fsm_tool_loop.py; .venv\Scripts\python.exe scripts/check_hygiene.py`
Expected: All 4 commands exit `0`.

- [ ] **Step 6: 1-to-1 Fresh-Memory Review (`VERDICT: PASS`) and commit**

Run reviewer on Task 8 files. After `VERDICT: PASS`, commit:
`git add ai_training/sandbox ai_training/inference tests/test_tool_sandbox.py tests/test_kv_inference.py tests/test_fsm_tool_loop.py; git commit -m "feat: add zero-RCE sandbox and KV-cache 5-state FSM inference loop"`

### Task 9: Unified 4-Stage CLI, Google Colab CUDA Suite, and `FEATURE-MAP.md`

**Files:**
- Create: `ai_training/cli/cmd_train.py`
- Create: `ai_training/cli/cmd_infer.py`
- Create: `ai_training/cli/cli_main.py`
- Create: `ai_training/cli/__main__.py`
- Create: `scripts/colab/check_cuda_dense.py`
- Create: `scripts/colab/check_cuda_moe.py`
- Create: `scripts/colab/check_cuda_checkpoint.py`
- Create: `scripts/colab/check_cuda_infer.py`
- Create: `scripts/colab_verify.py`
- Create: `FEATURE-MAP.md`

**Interfaces:**
- Consumes: Tasks 2-8 (`get_scale_preset`, `TrainConfig`, `ModelConfig`, `run_training_stage`, `load_safetensors_model`, `FireLLM`, `run_tool_loop`, `compute_param_counts`, `allocate_kv_cache`, `generate_turn`).
- Produces:
  - `cmd_train(args: argparse.Namespace) -> int`
  - `cmd_infer(args: argparse.Namespace) -> int`
  - `cli_main(argv: list[str] | None = None) -> int`
  - `python -m ai_training.cli {train,infer} ...` via `ai_training/cli/__main__.py` (`0` defs/classes)
  - `check_cuda_dense(device: str = "cuda:0") -> dict[str, object]`
  - `check_cuda_moe(device: str = "cuda:0") -> dict[str, object]`
  - `check_cuda_checkpoint(device: str = "cuda:0") -> dict[str, object]`
  - `check_cuda_infer(device: str = "cuda:0") -> dict[str, object]`
  - `colab_verify() -> int` in `scripts/colab_verify.py`
  - `FEATURE-MAP.md` (Gate 4 sync)

- [ ] **Step 1: Verify RED state for CLI entrypoint**

Run: `.venv\Scripts\python.exe -m ai_training.cli --help`
Expected: FAIL (`No module named ai_training.cli.__main__`).

- [ ] **Step 2: Implement all 4 CLI modules in `ai_training/cli/`**

- `cli_main.py`: `argparse` subcommands matching Spec Section 6.3 verbatim:
  - `train`: `--stage pretrain|midtrain|sft`, `--scale` (choices of all 8 presets, default `1b`), `--mix-config`, `--tokenizer`, `--output-dir`, `--max-tokens`, `--max-steps`, `--seq-len`, `--optimizer muon-adamw|adamw`, `--export-dtype bf16|f32`, `--init-from`, `--resume`, `--grad-checkpointing` / `--no-grad-checkpointing` (`default=None`).
  - `infer`: `--checkpoint`, `--tokenizer`, `--prompt`, `--no-think`, `--tools`, `--max-new-tokens`.
- `cmd_train.py`: Enforce `seq_len > 0 and seq_len % 32 == 0`, enforce `--init-from` / `--resume` mutual exclusivity, apply Spec v4 stage defaults (`pretrain`: `seq_len=4096, muon_lr=1e-3, adamw_lr=3e-4, warmup_ratio=0.02, fim_prob=0.4`; `midtrain`: `seq_len=8192, muon_lr=1e-3, adamw_lr=3e-4, warmup_ratio=0.02, fim_prob=0.15`; `sft`: `seq_len=8192, muon_lr=3e-5, adamw_lr=2e-5, warmup_ratio=0.05, fim_prob=0.0`), scale global batch tokens from Spec Section 3.3, auto-enable `grad_checkpointing = True` when `args.grad_checkpointing is None and seq_len >= 8192`, and invoke `run_training_stage`.
- `cmd_infer.py`: Load `config.json`, build `FireLLM`, call `load_safetensors_model(model, args.checkpoint, target_dtype=act_dtype)`, run `run_tool_loop`, print JSON output.
- `__main__.py`: `0` defs, `0` classes; import `cli_main` and call `raise SystemExit(cli_main())`.

- [ ] **Step 3: Implement all 5 Google Colab CUDA verification scripts**

Implement `scripts/colab/check_cuda_dense.py`, `scripts/colab/check_cuda_moe.py`, `scripts/colab/check_cuda_checkpoint.py`, `scripts/colab/check_cuda_infer.py`, and `scripts/colab_verify.py` matching Spec Section 7.3 and Gate 5 verbatim:
- Assert `"torch" not in sys.modules`, verify all 8 `--scale` meta counts.
- Call `fire.reset_execution_stats()` immediately before both `check_cuda_dense` (`tiny`, single-block `1b`, SWA `T=128, window_size=64`, `fire.memory_stats("cuda:0")`) and `check_cuda_moe` (single-block `1b-moe`, zero-token expert, CUDA SFT `mask==1` grad check, synthetic `DynamicScaler(..., enabled=True)` overflow-skip + recovery, `grad_checkpointing=True` vs `False` dtype-appropriate `allclose` on CUDA gradients + exact equality on `load_counts`), asserting `cpu_fallback_ops == 0` and `0` NaN/Inf.
- `check_cuda_checkpoint`: Verify `--export-dtype f32` (`target_dtype="f32"`, `max_abs_diff == 0.0`, tied `lm_head.weight` omitted, `f32` `expert_bias`, zero derived caches) and `--export-dtype bf16` (`bf16` weights + `f32` `expert_bias` on disk, reload to `act_dtype`).
- `check_cuda_infer`: Verify CUDA linear KV-cache prefill/decode, overflow guard, token `13` ingestion, rollback, 5-state FSM, and 2-tool loop.
- `scripts/colab_verify.py`: Ensure `str(Path(__file__).resolve().parent)` is on `sys.path` before importing `from colab.check_cuda_dense import check_cuda_dense`, `from colab.check_cuda_moe import check_cuda_moe`, `from colab.check_cuda_checkpoint import check_cuda_checkpoint`, and `from colab.check_cuda_infer import check_cuda_infer` (so both direct invocation `python scripts/colab_verify.py` and module import `from scripts.colab_verify import colab_verify` work reliably). Print structured JSON pass/fail report and exit `0` iff all checks pass (`if __name__ == "__main__": raise SystemExit(colab_verify())`).

- [ ] **Step 4: Create `FEATURE-MAP.md` (Gate 4)**

Document every CLI entrypoint (`python -m ai_training.cli train`, `python -m ai_training.cli infer`, `python scripts/train_tokenizer.py`, `python scripts/check_hygiene.py`, `python scripts/colab_verify.py`), all 4 pipeline stages, and all 8 `--scale` presets in the mandatory table `| Feature | Route / Endpoint | Entry Files | Auth / Precondition | Runtime Verification Steps |`.

- [ ] **Step 5: Run CLI help/validation checks and hygiene gate to confirm GREEN**

Run: `.venv\Scripts\python.exe -m ai_training.cli --help; .venv\Scripts\python.exe -m ai_training.cli train --help; .venv\Scripts\python.exe -m ai_training.cli infer --help; .venv\Scripts\python.exe scripts/train_tokenizer.py --help; .venv\Scripts\python.exe scripts/check_hygiene.py`
Expected: All 5 commands exit `0`.

- [ ] **Step 6: 1-to-1 Fresh-Memory Review (`VERDICT: PASS`) and commit**

Run reviewer on Task 9 files. After `VERDICT: PASS`, commit:
`git add ai_training/cli scripts/colab scripts/colab_verify.py FEATURE-MAP.md; git commit -m "feat: add 4-stage CLI, Colab CUDA verification suite, and FEATURE-MAP.md"`

### Task 10: End-to-End 4-Stage Integration Smoke, Gates 1-4 Sweep, Whole-Repo Audit, Push, Obsidian Mirror, and Colab Handoff

**Files:**
- Verify (read-only): all 75 `.py` files, 14 `__init__.py` files, `pyproject.toml`, 5 `configs/mixes/*.json`, `FEATURE-MAP.md`, `.gitignore`
- Mirror (outside repo, after repo gates pass): Obsidian vault `memory/projects/ai-traning/` hub + module nodes + `FEATURE-MAP.md`

**Interfaces:**
- Consumes: All deliverables from Tasks 1-9.
- Produces: Recorded pass outputs for Gates 1-4, whole-repo Fresh-Memory Audit `VERDICT: PASS`, clean push to `https://github.com/Mesosfer-AI/ai-training`, mirrored Obsidian graph nodes, and exact Colab Gate 5 handoff commands.

- [ ] **Step 1: Run end-to-end 4-stage CLI integration smoke in a temp directory**

Write synthetic pretrain/midtrain/sft Parquet shards and temp JSON mix configs inside `tempfile.mkdtemp()` (never inside the repo) and run:
1. `.venv\Scripts\python.exe scripts/train_tokenizer.py --input <tmp>/corpus.txt --output <tmp>/tokenizer.json --vocab-size 65536`
2. `.venv\Scripts\python.exe -m ai_training.cli train --stage pretrain --scale tiny --mix-config <tmp>/pretrain.json --tokenizer <tmp>/tokenizer.json --output-dir <tmp>/s1 --max-steps 2 --max-tokens 128 --seq-len 64 --export-dtype f32`
3. `.venv\Scripts\python.exe -m ai_training.cli train --stage midtrain --scale tiny --mix-config <tmp>/midtrain.json --tokenizer <tmp>/tokenizer.json --output-dir <tmp>/s2 --init-from <tmp>/s1 --max-steps 2 --max-tokens 128 --seq-len 64 --export-dtype f32`
4. `.venv\Scripts\python.exe -m ai_training.cli train --stage sft --scale tiny --mix-config <tmp>/sft.json --tokenizer <tmp>/tokenizer.json --output-dir <tmp>/s3 --init-from <tmp>/s2 --max-steps 2 --max-tokens 128 --seq-len 64 --export-dtype f32`
5. `.venv\Scripts\python.exe -m ai_training.cli infer --checkpoint <tmp>/s3 --tokenizer <tmp>/tokenizer.json --prompt "Compute 6*7" --no-think --tools --max-new-tokens 16`
Expected: Every command exits `0`, produces atomic checkpoints (`model.safetensors`, `config.json`, `checkpoint_step_000002.safetensors`, `dataloader_cursor_step_000002.json`), and Stage 4 prints a valid JSON inference response.

- [ ] **Step 2: Run full Local Deterministic Gates 1-4 sweep**

Run:
1. Gate 1: `.venv\Scripts\python.exe scripts/check_hygiene.py`
2. Gate 2: `.venv\Scripts\python.exe tests/test_meta_scaling.py`
3. Gate 3: `.venv\Scripts\python.exe tests/test_dense_smoke.py; .venv\Scripts\python.exe tests/test_moe_smoke.py; .venv\Scripts\python.exe tests/test_sft_validator.py; .venv\Scripts\python.exe tests/test_sft_masking.py; .venv\Scripts\python.exe tests/test_checkpoint_roundtrip.py; .venv\Scripts\python.exe tests/test_kv_inference.py; .venv\Scripts\python.exe tests/test_fsm_tool_loop.py; .venv\Scripts\python.exe tests/test_tool_sandbox.py`
4. Gate 4: `git status --short` (confirm `FEATURE-MAP.md` synced and zero secrets, `.env`, `.parquet`, `.jsonl`, `.safetensors`, or `.venv` tracked/untracked).
Expected: All 10 Python commands exit `0` and `git status --short` is clean.

- [ ] **Step 3: Whole-Repo Fresh-Memory Audit (`VERDICT: PASS`)**

Dispatch a brand-new Fresh-Memory Reviewer Subagent across the entire repository verifying all 5 `AGENTS.md` rules, Spec v4 parity, and all 5 Review Focus edge cases. Remediate any `CRITICAL`/`HIGH`/`MEDIUM` findings via Debugger -> Fix -> new Fresh-Memory Reviewer until `VERDICT: PASS`.

- [ ] **Step 4: Push clean commit history and mirror Obsidian project graph**

Push to `https://github.com/Mesosfer-AI/ai-training` after verifying `git status` and `.gitignore`. Mirror `FEATURE-MAP.md` and granular module nodes (`MODEL.md`, `DATA.md`, `OPTIM.md`, `CHECKPOINT.md`, `TRAINER.md`, `INFERENCE.md`, `SANDBOX.md`, `CLI.md`, `COLAB.md`) under Obsidian `memory/projects/ai-traning/`.

- [ ] **Step 5: Hand off Google Colab GPU Verification (Gate 5)**

Provide the user the exact Colab execution commands:
`git clone https://github.com/Mesosfer-AI/ai-training.git && cd ai-training && pip install -q -e . && python scripts/colab_verify.py`
Expected on Colab T4/L4/A100: Exit `0`, JSON report with `torch` absent, `cpu_fallback_ops == 0`, `0` NaN/Inf, checkpoint `f32`/`bf16` parity, and KV-cache + 5-state FSM + 2-tool loop PASS.

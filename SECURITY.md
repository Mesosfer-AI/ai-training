# Security Policy

## Supported Versions

Security updates are provided for the current development series on `https://github.com/Mesosfer-AI/ai-training`:

| Version / Branch | Supported |
| :--- | :--- |
| `0.1.x` / `main` | Yes |
| Older commits or unofficial forks | No |

## Reporting a Vulnerability

Report security vulnerabilities privately using GitHub Private Vulnerability Reporting:

https://github.com/Mesosfer-AI/ai-training/security/advisories/new

Do **not** open public GitHub issues, discussions, or pull requests for exploitable security vulnerabilities.

Include the following details in your report so maintainers can reproduce and triage quickly:

- Affected file path(s) and commit SHA (or release version)
- Minimal reproduction steps or proof-of-concept input
- Impact assessment (for example: arbitrary code execution, special-token injection, data leakage, or denial of service)
- Any suggested mitigation or patch, if available

## Security Architecture & Threat Boundaries

`ai-training` enforces four explicit runtime and supply-chain security boundaries across training, evaluation, and Stage 4 inference:

### Pickle-Free Serialization

All exported model checkpoints and rolling training resume checkpoints use pickle-free Safetensors serialization with zero Python `pickle` deserialization, eliminating arbitrary code execution risks when loading checkpoint files:

- **Exported checkpoints**: Loaded via `fire.safetensors` in [ai_training/checkpoint/load_safetensors_model.py](ai_training/checkpoint/load_safetensors_model.py) and [ai_training/checkpoint/load_inference_bundle.py](ai_training/checkpoint/load_inference_bundle.py), validating `schema_version == 1`, `special_token_version == 1`, and exact parameter/buffer names and tensor shapes.
- **Rolling training resume checkpoints**: Saved and loaded via `fire.save` / `fire.load` Safetensors manifest bundles in [ai_training/checkpoint/save_train_checkpoint.py](ai_training/checkpoint/save_train_checkpoint.py) and [ai_training/checkpoint/load_train_checkpoint.py](ai_training/checkpoint/load_train_checkpoint.py), validating step metadata, `f32` parameter dtypes, and exact parameter/buffer names and tensor shapes.

### Special-Token Injection Prevention

Token IDs `0..63` are reserved for structural protocol tokens (see [ai_training/types/special_tokens.py](ai_training/types/special_tokens.py)). All untrusted text (pretraining corpora, mid-train text, SFT fields, user prompts, and tool outputs) is encoded through [ai_training/tokenizer/encode_plain_text.py](ai_training/tokenizer/encode_plain_text.py), which enables `encode_special_tokens = True` and enforces that every emitted token ID is `>= 64`. Literal `<|...|>` strings in user prompts, tool outputs, or dataset records cannot forge structural control tokens `0..63`.

### Zero-RCE Offline Tool Sandbox

Stage 4 inference exposes only two deterministic offline tools declared in `DEFAULT_TOOLS` ([ai_training/sandbox/dispatch_tool_call.py](ai_training/sandbox/dispatch_tool_call.py)), with zero shell execution, zero filesystem writes, and zero network access:

- **`calculator`** ([ai_training/sandbox/eval_calculator.py](ai_training/sandbox/eval_calculator.py)): Evaluates arithmetic via strict `ast.parse(..., mode="eval")` without Python `eval` or `exec`. Input and evaluation are bounded to `len(expr) <= 256` characters, `<= 64` AST nodes, `abs(exp) <= 100`, and `abs(val) <= 1e18`, and reject `bool`, `complex`, `NaN`, `Inf`, and all non-arithmetic AST nodes.
- **`lookup_fixture`** ([ai_training/sandbox/lookup_fixture.py](ai_training/sandbox/lookup_fixture.py)): Reads exclusively from static in-memory fixtures (`weather` and `docs`), raising `ValueError` or `KeyError` for unknown domains or queries so `dispatch_tool_call` ([ai_training/sandbox/dispatch_tool_call.py](ai_training/sandbox/dispatch_tool_call.py)) returns structured error envelopes.

### Dataset Provenance & Public-Repository Hygiene

- Curated dataset pools in [configs/curation_sources.json](configs/curation_sources.json) pin upstream HuggingFace commit SHAs for reproducible provenance.
- Curation planning ([ai_training/data/build_curation_plan.py](ai_training/data/build_curation_plan.py), `check_shard_clean`) rejects test, validation, dev, eval, and benchmark shards before ingestion, paired with row-level non-train split and excluded benchmark dataset filtering in [ai_training/data/adapt_sft_row.py](ai_training/data/adapt_sft_row.py).
- [.gitignore](.gitignore) excludes `.env` files, private keys (`*.pem`, `*.key`, `*.p12`, `secrets/`), dataset shards (`*.parquet`, `*.arrow`, `*.jsonl`), and weight binaries (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `*.gguf`) from public commits. See [CONTRIBUTING.md](CONTRIBUTING.md) for pre-push hygiene checks.

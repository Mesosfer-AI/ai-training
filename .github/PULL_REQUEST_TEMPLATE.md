## Summary

Describe the change, its motivation, and the exact scope touched.

- Related issue / discussion (required for architecture or contract changes): #

## Contract & Architecture Impact

Check all that apply. Any change to public CLI flags, special-token IDs, checkpoint schemas, or model/pipeline architecture requires an issue or discussion and explicit maintainer architecture approval before implementation (see `AGENTS.md` Rule 5).

- [ ] CLI flags, `--scale` presets, or stage configs
- [ ] Special-token protocol (`0..63`)
- [ ] Checkpoint `schema_version` or Safetensors layout
- [ ] Model or pipeline architecture
- [ ] `FEATURE-MAP.md` updated in the same PR

## AI / LLM Assistance Disclosure (Mandatory)

Per the mandatory policy in `CONTRIBUTING.md`:

- [ ] No substantial AI / LLM assistance was used in this PR.
- [ ] Substantial AI / LLM assistance was used in this PR (declared below).

If substantial AI / LLM assistance was used, declare the details below:

- **Tools / models used:**
- **Exact files / scope assisted (code, tests, kernels, or documentation):**

Human ownership attestation (required for all PRs):

- [ ] I have personally read, understood, and empirically verified every line in this PR, can explain and defend it during review, and confirm it contains zero hallucinated PyTorch APIs, superficial tests, or verbose boilerplate.

## Deterministic Verification Checklist

Run and confirm every applicable gate locally before opening or updating this PR:

- [ ] Gate 1: `python scripts/check_hygiene.py` passes with exit code 0
- [ ] Gate 2: `python tests/test_meta_scaling.py` passes (`META_SCALING_OK`)
- [ ] Gate 3: All 14 CPU micro-smoke test files in `tests/` pass with exit code 0
- [ ] Gate 4: `FEATURE-MAP.md` updated (if CLI, stage, preset, or sandbox surface changed)
- [ ] Gate 5 (if touching CUDA, mixed precision, MoE, or KV-cache paths): `python scripts/colab_verify.py` passes on Colab GPU (`status == "PASS"`, `torch_absent == true`, `cpu_fallback_ops == 0`)
- [ ] Public-repo hygiene: `git status` verified clean of secrets, `.env` files, `.parquet`/`.jsonl` dataset dumps, and `.safetensors` checkpoints

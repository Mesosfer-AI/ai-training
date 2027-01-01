"""Load, validate, or reset per-stage curation Bloom state and completed domains."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

VALID_STAGES = ("pretrain", "midtrain", "sft")


def load_curation_state(state_dir: Path, stage: str, *, expected_n_bytes: int, expected_k: int, fingerprint: dict[str, object], domain_dirs: dict[str, tuple[Path, Path]], overwrite: bool = False, planned_pretrain_domains: set[str] | None = None) -> tuple[bytearray | None, set[str]]:
    if stage not in VALID_STAGES or not isinstance(fingerprint, dict):
        raise ValueError(f"stage must be one of {VALID_STAGES} and fingerprint must be a dict")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (expected_n_bytes, expected_k)):
        raise ValueError("expected_n_bytes and expected_k must be ints >= 1")
    state_root = Path(state_dir)

    def is_finite_num(val: object) -> bool:
        return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)

    def exact_match(actual: object, expected: object) -> bool:
        return not isinstance(actual, bool) and not isinstance(expected, bool) and type(actual) is type(expected) and actual == expected

    def matches_fp(meta: dict[str, object], expected_stage: str) -> bool:
        if not exact_match(meta.get("stage"), expected_stage):
            return False
        keys = ("scale", "lang", "catalog_sha256") if expected_stage == stage else ("scale", "lang")
        if any(key not in fingerprint or not exact_match(meta.get(key), fingerprint[key]) for key in keys):
            return False
        actual_br, expected_br = meta.get("budget_ratio"), fingerprint.get("budget_ratio")
        return is_finite_num(actual_br) and is_finite_num(expected_br) and math.isclose(float(actual_br), float(expected_br))

    def safe_unlink(path: Path, ignore_err: bool) -> None:
        if not (path.is_file() or path.is_symlink()):
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            if not ignore_err:
                raise

    def sweep_patterns(directory: Path, patterns: tuple[str, ...], ignore_err: bool) -> None:
        if not directory.is_dir():
            return
        for pattern in patterns:
            for path in directory.glob(pattern):
                safe_unlink(path, ignore_err)

    def read_bin_checked(bin_path: Path, expected_hash: str) -> bytearray:
        try:
            with open(bin_path, "rb") as handle:
                if os.fstat(handle.fileno()).st_size != expected_n_bytes:
                    raise ValueError("Corrupt curation state; rerun with --overwrite")
                buf = bytearray(expected_n_bytes)
                if handle.readinto(buf) != expected_n_bytes or handle.read(1) != b"":
                    raise ValueError("Corrupt curation state; rerun with --overwrite")
        except OSError as exc:
            raise ValueError("Corrupt curation state; rerun with --overwrite") from exc
        if hashlib.blake2b(buf, digest_size=16).hexdigest() != expected_hash:
            raise ValueError("Corrupt curation state; rerun with --overwrite")
        return buf

    def load_validated_bin(meta_path: Path, bin_path: Path, expected_stage: str, req_domains: set[str] | None = None) -> tuple[bytearray | None, set[str]]:
        if meta_path.exists() != bin_path.exists():
            raise ValueError("Corrupt curation state; rerun with --overwrite")
        if not meta_path.exists():
            return None, set()
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
            raise ValueError("Corrupt curation state; rerun with --overwrite") from exc
        bin_hash = meta.get("bin_blake2b") if isinstance(meta, dict) else None
        done_raw = meta.get("completed_domains") if isinstance(meta, dict) else None
        if not (isinstance(meta, dict) and matches_fp(meta, expected_stage) and isinstance(bin_hash, str) and bin_hash and isinstance(done_raw, list) and all(isinstance(d, str) for d in done_raw)):
            raise ValueError("Curation state metadata mismatch; rerun with --overwrite")
        if not (exact_match(meta.get("n_bytes"), expected_n_bytes) and exact_match(meta.get("k"), expected_k)):
            raise ValueError("Curation filter geometry mismatch; rerun with --overwrite")
        done_set = set(done_raw)
        if req_domains is not None and not (req_domains <= done_set):
            raise ValueError("Incomplete pretrain curation state; rerun with --overwrite")
        return read_bin_checked(bin_path, bin_hash), done_set

    def verify_domain(dom: str) -> None:
        if dom not in domain_dirs:
            raise ValueError(f"Unknown completed domain {dom!r}; rerun with --overwrite")
        train_dir, val_dir = Path(domain_dirs[dom][0]), Path(domain_dirs[dom][1])
        try:
            comp = json.loads((train_dir / "_COMPLETE.json").read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
            raise ValueError(f"Corrupt or missing _COMPLETE.json for {dom!r}; rerun with --overwrite") from exc
        if not isinstance(comp, dict) or not matches_fp(comp, stage) or not exact_match(comp.get("domain"), dom):
            raise ValueError(f"Mismatched _COMPLETE.json for {dom!r}; rerun with --overwrite")
        has_train = train_dir.is_dir() and any(p.is_file() for p in train_dir.glob("*.parquet"))
        has_val = val_dir.is_dir() and any(p.is_file() for p in val_dir.glob("*.parquet"))
        if not (has_train and has_val):
            raise ValueError(f"Missing Parquet shards for {dom!r}; rerun with --overwrite")

    sweep_patterns(state_root, (f"{stage}_dedup*.tmp", ".tmp_*.tmp"), True)
    if overwrite:
        safe_unlink(state_root / f"{stage}_dedup_meta.json", False)
        safe_unlink(state_root / f"{stage}_dedup.bin", False)
        for train_dir, val_dir in domain_dirs.values():
            safe_unlink(Path(train_dir) / "_COMPLETE.json", False)
            sweep_patterns(Path(train_dir), ("*.parquet", "*.tmp"), False)
            sweep_patterns(Path(val_dir), ("*.parquet", "*.tmp"), False)
        buf, completed_domains = None, set()
    else:
        buf, completed_domains = load_validated_bin(state_root / f"{stage}_dedup_meta.json", state_root / f"{stage}_dedup.bin", stage)
    if buf is None and stage == "midtrain":
        seeded_buf, _ = load_validated_bin(state_root / "pretrain_dedup_meta.json", state_root / "pretrain_dedup.bin", "pretrain", req_domains=planned_pretrain_domains)
        return seeded_buf, set()
    for dom in sorted(completed_domains):
        verify_domain(dom)
    return buf, completed_domains

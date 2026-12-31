"""Atomically commit a completed curation domain marker and Bloom filter state."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ai_training.eval.atomic_write_text import atomic_write_text

VALID_STAGES = ("pretrain", "midtrain", "sft")


def commit_curation_state(
    state_dir: Path,
    stage: str,
    domain: str,
    train_dir: Path,
    domain_stats: dict[str, object],
    dedup_buf: bytearray,
    completed_domains: set[str],
    *,
    n_bytes: int,
    k: int,
    fingerprint: dict[str, object],
) -> None:
    if stage not in VALID_STAGES:
        raise ValueError(f"stage must be one of {VALID_STAGES}")
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("domain must be a non-empty string")
    if isinstance(n_bytes, bool) or not isinstance(n_bytes, int) or n_bytes < 1:
        raise ValueError("n_bytes must be an int >= 1")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be an int >= 1")
    if not isinstance(dedup_buf, bytearray) or len(dedup_buf) != n_bytes:
        raise ValueError(f"dedup_buf must be a bytearray of length {n_bytes}")
    if not isinstance(fingerprint, dict) or not isinstance(domain_stats, dict):
        raise ValueError("fingerprint and domain_stats must be dicts")

    complete_payload = {**fingerprint, "stage": stage, "domain": domain, "stats": domain_stats}
    atomic_write_text(Path(train_dir) / "_COMPLETE.json", json.dumps(complete_payload, indent=2, sort_keys=True) + "\n")

    state_root = Path(state_dir)
    state_root.mkdir(parents=True, exist_ok=True)
    tmp_bin = state_root / f"{stage}_dedup.bin.tmp"
    final_bin = state_root / f"{stage}_dedup.bin"
    try:
        with open(tmp_bin, "wb") as handle:
            handle.write(dedup_buf)
        os.replace(tmp_bin, final_bin)
    except BaseException:
        try:
            tmp_bin.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    bin_blake2b = hashlib.blake2b(dedup_buf, digest_size=16).hexdigest()
    next_done = sorted(completed_domains | {domain})
    meta_payload = {
        **fingerprint,
        "stage": stage,
        "n_bytes": n_bytes,
        "k": k,
        "bin_blake2b": bin_blake2b,
        "completed_domains": next_done,
    }
    atomic_write_text(state_root / f"{stage}_dedup_meta.json", json.dumps(meta_payload, indent=2, sort_keys=True) + "\n")

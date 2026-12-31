"""Rewrite canonical stage train/val mix JSONs to point at a local curated data directory."""

from __future__ import annotations

import json
from pathlib import Path

from ai_training.configs.load_mix_config import load_mix_config
from ai_training.eval.atomic_write_text import atomic_write_text

VALID_LANGS = ("en_id", "en_code")


def write_localized_mixes(data_dir: Path, lang: str = "en_id") -> dict[str, str]:
    if lang not in VALID_LANGS:
        raise ValueError(f"Invalid lang {lang!r}; expected one of {VALID_LANGS}")

    repo_root = Path(__file__).resolve().parents[2]
    src_dir = repo_root / "configs" / "mixes"
    base_dir = Path(data_dir).resolve()
    out_dir = base_dir / "mixes"
    prefix = base_dir.as_posix().rstrip("/") + "/"
    mix_names = (
        f"pretrain_{lang}",
        f"val_pretrain_{lang}",
        f"midtrain_{lang}",
        f"val_midtrain_{lang}",
        "sft_default",
        "val_sft_default",
    )

    written: dict[str, str] = {}
    for name in mix_names:
        raw = json.loads((src_dir / f"{name}.json").read_text(encoding="utf-8"))
        sources = raw.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"Canonical mix {name!r} has invalid sources list")
        rewritten_sources: list[dict[str, object]] = []
        for entry in sources:
            src_path = str(entry.get("path", ""))
            if not src_path.startswith("data/"):
                raise ValueError(f"Canonical mix {name!r} source path must start with 'data/': {src_path!r}")
            rewritten_sources.append({**entry, "path": prefix + src_path[5:]})
        payload = {**raw, "sources": rewritten_sources}
        out_path = out_dir / f"{name}.json"
        atomic_write_text(out_path, json.dumps(payload, indent=2) + "\n")
        load_mix_config(out_path)
        written[name] = str(out_path)
    return written

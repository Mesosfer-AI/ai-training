"""Stream cleaned, hashed prose or code candidate records from Parquet shards."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterator

from ai_training.data.filter_clean_text import filter_clean_text
from ai_training.data.iter_once_parquet_rows import iter_once_parquet_rows

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def iter_prose_candidates(
    shards: list[str],
    *,
    text_col: str = "text",
    messages_col: str | None = None,
    min_chars: int = 200,
    is_code: bool = False,
    exclude_url: str | None = None,
    min_int_score: int | None = None,
    max_int_score: int | None = None,
    epoch: int = 0,
    fs: object | None = None,
) -> Iterator[dict[str, object]]:
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("epoch must be a non-negative int")
    if isinstance(min_int_score, bool) or isinstance(max_int_score, bool):
        raise ValueError("int_score bounds must not be bool")

    need_score = min_int_score is not None or max_int_score is not None
    req_list = [messages_col if messages_col else text_col]
    if exclude_url:
        req_list.append("url")
    if need_score:
        req_list.append("int_score")
    required_cols = tuple(req_list)
    ep_prefix = b"" if epoch == 0 else f"ep{epoch}\x00".encode("ascii")

    def passes_score(row: dict[str, object]) -> bool:
        if not need_score:
            return True
        val = row.get("int_score")
        if val is None or isinstance(val, bool):
            return False
        try:
            score = int(val)
        except (ValueError, TypeError, OverflowError):
            return False
        if min_int_score is not None and score < min_int_score:
            return False
        return max_int_score is None or score <= max_int_score

    def extract_text(row: dict[str, object]) -> object:
        if not messages_col:
            return row.get(text_col)
        msgs = row.get(messages_col)
        if not isinstance(msgs, list):
            return None
        parts: list[str] = []
        has_assistant = False
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip().lower()
            if role == "system":
                continue
            content = msg.get("content")
            if not isinstance(content, str):
                continue
            cleaned = THINK_BLOCK_RE.sub("", content)
            low = cleaned.lower()
            if "<think" in low or "</think" in low:
                return None
            cleaned = cleaned.strip()
            if cleaned:
                has_assistant = has_assistant or (role == "assistant")
                parts.append(cleaned)
        return "\n\n".join(parts) if (parts and has_assistant) else None

    def stream() -> Iterator[dict[str, object]]:
        for row in iter_once_parquet_rows(shards, required_cols=required_cols, fs=fs):
            if not passes_score(row):
                continue
            cleaned = filter_clean_text(
                extract_text(row),
                min_chars=min_chars,
                is_code=is_code,
                url=row.get("url"),
                exclude_url=exclude_url,
            )
            if cleaned is None:
                continue
            norm_bytes = unicodedata.normalize("NFKC", cleaned).encode("utf-8")
            yield {
                "row": {"text": cleaned},
                "chars": len(cleaned),
                "dedup_digest": hashlib.blake2b(ep_prefix + norm_bytes, digest_size=16).digest(),
                "route_digest": hashlib.blake2b(b"prose_route_v1\x00" + norm_bytes, digest_size=16).digest(),
            }

    return stream()

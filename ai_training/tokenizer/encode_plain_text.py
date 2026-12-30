"""Encode untrusted plain text while forcing literal special-token strings to IDs >= 64."""

from __future__ import annotations

from tokenizers import Tokenizer


def encode_plain_text(tokenizer: Tokenizer, text: str) -> list[int]:
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    prev_flag = tokenizer.encode_special_tokens
    tokenizer.encode_special_tokens = True
    try:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
    finally:
        tokenizer.encode_special_tokens = prev_flag
    assert all(t >= 64 for t in ids), "Special-token ID (< 64) leaked during plain-text encoding"
    if not all(t >= 64 for t in ids):
        raise ValueError("Special-token ID (< 64) leaked during plain-text encoding")
    return ids

"""Construct a power-of-two Bloom filter backed by a caller-visible bytearray."""

from __future__ import annotations

import math
from collections.abc import Callable


def make_dedup_filter(
    expected_docs: int,
    init_buf: bytearray | None = None,
    max_bytes: int = 1 << 30,
) -> tuple[Callable[[bytes], bool], bytearray, float, int]:
    if isinstance(expected_docs, bool) or not isinstance(expected_docs, int) or expected_docs < 1:
        raise ValueError("expected_docs must be an int >= 1")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 8192:
        raise ValueError("max_bytes must be an int >= 8192")

    cap_bytes = 1 << (max_bytes.bit_length() - 1)
    target_bits = max(expected_docs * 10, 65_536)
    n_bits = 1 << (target_bits - 1).bit_length()
    n_bytes = min(n_bits >> 3, cap_bytes)

    if init_buf is None:
        buf = bytearray(n_bytes)
    else:
        if not isinstance(init_buf, bytearray) or len(init_buf) != n_bytes:
            raise ValueError(f"init_buf must be a bytearray of length {n_bytes}")
        buf = init_buf

    total_bits = n_bytes << 3
    bit_mask = total_bits - 1
    k = max(2, min(7, int(round(0.693147 * total_bits / max(expected_docs, 1)))))

    def seen_or_add(digest16: bytes) -> bool:
        if not isinstance(digest16, (bytes, bytearray)) or len(digest16) != 16:
            raise ValueError("digest16 must be 16 bytes")
        h1 = int.from_bytes(digest16[:8], "little")
        h2 = int.from_bytes(digest16[8:16], "little") | 1
        seen = True
        for i in range(k):
            pos = (h1 + i * h2) & bit_mask
            byte_idx = pos >> 3
            mask = 1 << (pos & 7)
            if not (buf[byte_idx] & mask):
                seen = False
                buf[byte_idx] |= mask
        return seen

    est_fpr = (1.0 - math.exp(-k * expected_docs / total_bits)) ** k
    return seen_or_add, buf, est_fpr, k

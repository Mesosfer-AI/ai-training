"""Clean and quality-filter raw prose or code text records."""

from __future__ import annotations


def filter_clean_text(
    text: object,
    *,
    min_chars: int = 200,
    is_code: bool = False,
    url: object = None,
    exclude_url: str | None = None,
) -> str | None:
    if isinstance(min_chars, bool) or not isinstance(min_chars, int) or min_chars < 0:
        raise ValueError("min_chars must be a non-negative int")
    if isinstance(exclude_url, str) and exclude_url and isinstance(url, str):
        if exclude_url.lower() in url.lower():
            return None
    if not isinstance(text, str) or "\x00" in text:
        return None
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(cleaned) < min_chars:
        return None
    lines = cleaned.split("\n")
    for line in lines:
        if len(line) >= 1000 and sum(ch.isspace() for ch in line) / len(line) < 0.04:
            return None
    words = cleaned.split()
    if len(cleaned) >= 128 and len(words) < 8:
        return None
    sample_words = [w.lower() for w in words[:2000]]
    if len(sample_words) >= 8:
        total_4grams = len(sample_words) - 3
        unique_4grams = len(set(zip(sample_words, sample_words[1:], sample_words[2:], sample_words[3:])))
        rep_frac = 1.0 - (unique_4grams / total_4grams)
        if rep_frac > (0.35 if is_code else 0.20):
            return None
    if not is_code:
        sub = [" ".join(ln.split()).lower() for ln in lines if len(ln.strip()) > 4]
        if len(sub) >= 6:
            total_sub_chars = sum(len(s) for s in sub)
            unique_first_chars = sum(len(s) for s in set(sub))
            if (total_sub_chars - unique_first_chars) / max(total_sub_chars, 1) > 0.40:
                return None
    return cleaned

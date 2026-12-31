"""Build a per-token UTF-8 byte-length lookup table excluding special tokens."""

from __future__ import annotations

from tokenizers import Tokenizer

from ai_training.types.special_tokens import SpecialTokenTable


def build_token_byte_table(tokenizer: Tokenizer, vocab_size: int) -> list[int]:
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 0:
        raise ValueError(f"vocab_size must be a non-negative int, got {vocab_size!r}")
    tok_vocab = int(tokenizer.get_vocab_size())
    size = max(tok_vocab, int(vocab_size))
    c_min = SpecialTokenTable().content_min_id
    table = [0] * size
    for tid in range(c_min, tok_vocab):
        tok = tokenizer.id_to_token(tid)
        table[tid] = 0 if tok is None else len(tok)
    return table

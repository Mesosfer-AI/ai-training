"""Train a lossless ByteLevel BPE tokenizer with fixed 0..63 special tokens."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from ai_training.types.special_tokens import SpecialTokenTable

PRETOKENIZER_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def train_bpe_tokenizer(
    input_paths: list[str],
    output_path: str,
    vocab_size: int = 65536,
) -> Tokenizer:
    if not input_paths:
        raise ValueError("input_paths must contain at least one corpus file path")
    if not isinstance(output_path, (str, os.PathLike)):
        raise ValueError("output_path must be a non-empty file path")
    output_str = os.fspath(output_path)
    if not isinstance(output_str, str) or not output_str.strip():
        raise ValueError("output_path must be a non-empty file path")
    out_file = Path(output_str)
    if not out_file.name or out_file.is_dir() or output_str.endswith(("/", "\\")):
        raise ValueError(f"output_path must be a file path, not a directory: {output_path!r}")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 320:
        raise ValueError("vocab_size must be an int >= 320 (64 special + 256 byte tokens)")

    resolved_inputs: list[str] = []
    for raw_path in input_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer corpus file not found: {raw_path}")
        resolved_inputs.append(str(path))

    tokens = SpecialTokenTable()
    if len(tokens.literals) != tokens.content_min_id:
        raise RuntimeError(f"Expected {tokens.content_min_id} special tokens, got {len(tokens.literals)}")

    tokenizer = Tokenizer(models.BPE(unk_token=tokens.literals[tokens.unk_id]))
    tokenizer.normalizer = None
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKENIZER_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(tokens.literals),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train(resolved_inputs, trainer=trainer)

    for idx, literal in enumerate(tokens.literals):
        actual_id = tokenizer.token_to_id(literal)
        if actual_id != idx:
            raise RuntimeError(f"Special token {literal!r} mapped to {actual_id}, expected {idx}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_file.parent), prefix=f".{out_file.name}.", suffix=".tmp")
    os.close(fd)
    try:
        tokenizer.save(tmp_name)
        os.replace(tmp_name, out_file)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return tokenizer

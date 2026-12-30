"""CLI entrypoint for training a portable ByteLevel BPE tokenizer.json artifact."""

from __future__ import annotations

import argparse

from ai_training.tokenizer.train_bpe_tokenizer import train_bpe_tokenizer


def train_tokenizer_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a ByteLevel BPE tokenizer with fixed 0..63 special tokens.")
    parser.add_argument("--input", nargs="+", required=True, help="Input text file paths for BPE training.")
    parser.add_argument("--output", type=str, default="artifacts/tokenizer.json", help="Output tokenizer.json path.")
    parser.add_argument("--vocab-size", type=int, default=65536, help="Target vocabulary size (default: 65536).")
    args = parser.parse_args(argv)

    tokenizer = train_bpe_tokenizer(
        input_paths=args.input,
        output_path=args.output,
        vocab_size=args.vocab_size,
    )
    print(f"Saved tokenizer ({tokenizer.get_vocab_size()} tokens) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(train_tokenizer_cli())

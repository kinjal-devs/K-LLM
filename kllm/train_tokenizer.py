"""Train and save a standalone BPE tokenizer for a corpus."""
import argparse
import json
from pathlib import Path
from .data import read_text, split_text
from .tokenizer import BPETokenizer


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="UTF-8 text corpus")
    p.add_argument("--out", required=True, help="Directory for tokenizer.json")
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--min-frequency", type=int, default=2)
    return p


def train(args):
    if args.vocab_size < 259:
        raise ValueError("vocab-size must be at least 259.")
    if args.min_frequency < 1:
        raise ValueError("min-frequency must be at least 1.")
    text = read_text(args.input)
    if not text.strip():
        raise ValueError("Tokenizer input corpus is empty.")
    train_text, _ = split_text(text)
    tokenizer = BPETokenizer.train(train_text, args.vocab_size, args.min_frequency)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save(out / "tokenizer.json")
    metadata = {
        "input": str(args.input),
        "training_characters": len(train_text),
        "requested_vocab_size": args.vocab_size,
        "actual_vocab_size": tokenizer.vocab_size,
        "merge_count": len(tokenizer.merges),
        "min_frequency": args.min_frequency,
        "split": "90% training text; validation text excluded",
    }
    (out / "tokenizer_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    probe = "A language model learns"
    trailing = probe + " "
    assert tokenizer.decode(tokenizer.encode(probe)) == probe
    assert tokenizer.decode(tokenizer.encode(trailing)) == trailing
    print("TOKENIZER TRAINING PASS")
    print(json.dumps(metadata, indent=2))
    print("Round-trip and trailing-space checks: PASS")


if __name__ == "__main__":
    train(parser().parse_args())

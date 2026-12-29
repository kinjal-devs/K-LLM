import json
from pathlib import Path
import pytest
from kllm.train import parser as train_parser, load_training_tokenizer
from kllm.train_tokenizer import parser as tokenizer_parser, train as train_tokenizer


def test_tokenizer_training_cli_writes_isolated_tokenizer_and_metadata(tmp_path):
    source = tmp_path / "corpus.txt"
    source.write_text(("A language model learns from examples.  " * 100) + "\n\n" +
                      ("Validation material stays separate.  " * 20), encoding="utf-8")
    out = tmp_path / "v2"
    args = tokenizer_parser().parse_args(["--input", str(source), "--out", str(out), "--vocab-size", "270"])
    train_tokenizer(args)
    tokenizer = load_training_tokenizer(out)
    assert tokenizer.decode(tokenizer.encode("A language model learns")) == "A language model learns"
    assert tokenizer.decode(tokenizer.encode("A language model learns ")) == "A language model learns "
    metadata = json.loads((out / "tokenizer_metadata.json").read_text(encoding="utf-8"))
    assert metadata["actual_vocab_size"] == tokenizer.vocab_size


def test_training_cli_accepts_data_alias_and_external_tokenizer():
    args = train_parser().parse_args(["--data", "corpus.txt", "--tokenizer", "checkpoints/v2-163k"])
    assert args.text == "corpus.txt"
    assert args.tokenizer == "checkpoints/v2-163k"


def test_external_tokenizer_loader_rejects_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_training_tokenizer(tmp_path / "missing")

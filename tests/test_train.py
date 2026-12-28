import pytest
from kllm.train import encode_splits, validate_args, parser
from kllm.tokenizer import BPETokenizer


def test_training_sequences_include_inference_boundary_tokens():
    tokenizer = BPETokenizer.train("hello world " * 4, vocab_size=270)
    train_ids, val_ids = encode_splits(tokenizer, "hello world", "tiny test")
    assert train_ids[0] == tokenizer.BOS
    assert train_ids[-1] == tokenizer.EOS
    assert val_ids[0] == tokenizer.BOS
    assert val_ids[-1] == tokenizer.EOS


def test_default_training_arguments_are_valid():
    args = parser().parse_args(["--text", "data/learning_corpus.txt"])
    validate_args(args)


@pytest.mark.parametrize("option,value", [
    ("--steps", "0"),
    ("--batch-size", "0"),
    ("--seq-len", "0"),
    ("--dim", "0"),
    ("--layers", "0"),
    ("--heads", "0"),
    ("--log-every", "0"),
    ("--vocab-size", "258"),
    ("--lr", "0"),
])
def test_invalid_training_arguments_are_rejected(option, value):
    args = parser().parse_args(["--text", "unused.txt", option, value])
    with pytest.raises(ValueError):
        validate_args(args)


def test_model_dimension_must_be_divisible_by_heads():
    args = parser().parse_args(["--text", "unused.txt", "--dim", "30", "--heads", "4"])
    with pytest.raises(ValueError, match="divisible"):
        validate_args(args)

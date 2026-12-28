import pytest
import torch

from kllm.data import effective_seq_len, evaluation_batches, split_text, batches


def test_context_length_is_reduced_to_fit_validation_split():
    train_tokens = list(range(500))
    val_tokens = list(range(40))
    assert effective_seq_len(train_tokens, val_tokens, 128) == 38


def test_context_length_is_not_increased():
    assert effective_seq_len(list(range(500)), list(range(200)), 32) == 32


def test_too_small_split_has_actionable_error():
    with pytest.raises(ValueError, match="at least 3 tokens"):
        effective_seq_len(list(range(100)), [1, 2], 128)


def test_paragraph_split_does_not_break_paragraphs():
    source = "alpha paragraph\n\nbeta paragraph\n\ngamma paragraph\n\ndelta paragraph"
    train, val = split_text(source, 0.5)
    assert train + "\n\n" + val == source
    assert train.endswith("paragraph")
    assert val.startswith("gamma") or val.startswith("beta")


def test_split_fraction_is_validated():
    with pytest.raises(ValueError, match="between 0 and 1"):
        split_text("some text", 1.0)


@pytest.mark.parametrize("batch_size,seq_len", [(0, 4), (2, 0), (-1, 4)])
def test_training_batches_reject_invalid_dimensions(batch_size, seq_len):
    with pytest.raises(ValueError, match="at least 1"):
        batches(list(range(20)), batch_size, seq_len, "cpu")


@pytest.mark.parametrize("batch_size,seq_len", [(0, 4), (2, 0), (-1, 4)])
def test_evaluation_batches_reject_invalid_dimensions(batch_size, seq_len):
    with pytest.raises(ValueError, match="at least 1"):
        list(evaluation_batches(list(range(20)), batch_size, seq_len, "cpu"))


def test_evaluation_batches_are_deterministic_and_cover_each_target_once():
    tokens = list(range(12))
    first = list(evaluation_batches(tokens, batch_size=2, seq_len=4, device="cpu"))
    second = list(evaluation_batches(tokens, batch_size=2, seq_len=4, device="cpu"))
    assert len(first) == 2
    assert sum(y.numel() for _, y in first) == len(tokens) - 1
    assert all(torch.equal(a, b) for (a, _), (b, _) in zip(first, second))
    flattened_x = torch.cat([x.reshape(-1) for x, _ in first])
    flattened_y = torch.cat([y.reshape(-1) for _, y in first])
    assert torch.equal(flattened_x, torch.tensor(tokens[:-1]))
    assert torch.equal(flattened_y, torch.tensor(tokens[1:]))

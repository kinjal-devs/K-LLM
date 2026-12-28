import pytest

from kllm.data import effective_seq_len


def test_context_length_is_reduced_to_fit_validation_split():
    train_tokens = list(range(500))
    val_tokens = list(range(40))
    assert effective_seq_len(train_tokens, val_tokens, 128) == 38


def test_context_length_is_not_increased():
    assert effective_seq_len(list(range(500)), list(range(200)), 32) == 32


def test_too_small_split_has_actionable_error():
    with pytest.raises(ValueError, match="at least 3 tokens"):
        effective_seq_len(list(range(100)), [1, 2], 128)

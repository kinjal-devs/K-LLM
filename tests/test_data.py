import pytest

from kllm.data import batches, split_text


def test_split_text_is_disjoint_and_nonempty():
    train, validation = split_text("abcdefghij")
    assert train == "abcdefghi"
    assert validation == "j"
    assert train + validation == "abcdefghij"


def test_split_rejects_invalid_fraction():
    with pytest.raises(ValueError, match="fraction"):
        split_text("some usable text", fraction=1.0)


def test_split_rejects_tiny_corpus():
    with pytest.raises(ValueError, match="too small"):
        split_text(" x ")


def test_batches_have_next_token_alignment():
    tokens = list(range(20))
    x, y = batches(tokens, batch_size=3, seq_len=5, device="cpu")
    assert x.shape == (3, 5)
    assert y.shape == (3, 5)
    assert (y - x == 1).all()


def test_batches_reject_insufficient_tokens():
    with pytest.raises(ValueError, match="Need at least"):
        batches([1, 2, 3], batch_size=2, seq_len=3, device="cpu")

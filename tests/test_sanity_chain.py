import torch
import pytest

from tools.sanity_chain import encode_corpus, fixed_batch, tokenizer_check
from kllm.tokenizer import BPETokenizer


def test_encode_corpus_matches_training_boundary_tokens():
    tokenizer = BPETokenizer.train("hello world " * 8, vocab_size=270)
    ids = encode_corpus(tokenizer, "hello world")
    assert ids[0] == tokenizer.BOS
    assert ids[-1] == tokenizer.EOS


def test_tokenizer_check_preserves_exact_text_and_trailing_space():
    tokenizer = BPETokenizer.train("hello world  again " * 8, vocab_size=275)
    result = tokenizer_check(tokenizer, "hello world ")
    assert result["passed"] is True
    assert result["trailing_space_preserved"] is True


def test_fixed_batch_is_divisible_by_batch_and_window():
    ids = list(range(1, 61))
    x, y = fixed_batch(ids, seq_len=4, batch_size=2)
    assert x.shape == (2, 4)
    assert y.shape == (2, 4)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_fixed_batch_rejects_short_input():
    with pytest.raises(ValueError, match="Not enough tokens"):
        fixed_batch([1, 2, 3], seq_len=4, batch_size=1)


@pytest.mark.parametrize("seq_len,batch_size", [(0, 1), (4, 0)])
def test_fixed_batch_rejects_invalid_dimensions(seq_len, batch_size):
    with pytest.raises(ValueError, match="positive"):
        fixed_batch(list(range(30)), seq_len, batch_size)

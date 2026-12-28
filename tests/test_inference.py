import pytest
import torch

from kllm.config import ModelConfig
from kllm.inference import generate, sample_next
from kllm.model import TransformerLM
from kllm.tokenizer import BPETokenizer


def test_greedy_sampling_selects_highest_logit():
    logits = torch.tensor([[0.1, 3.0, 1.2]])
    assert sample_next(logits, temperature=0).item() == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -1},
        {"temperature": float("inf")},
        {"top_k": -1},
        {"top_k": 1.5},
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_p": float("nan")},
    ],
)
def test_sampling_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        sample_next(torch.zeros(1, 5), **kwargs)


def test_sampling_rejects_invalid_logits_shape():
    with pytest.raises(ValueError):
        sample_next(torch.zeros(5))


def test_generate_zero_tokens_returns_prompt():
    tokenizer = BPETokenizer()
    model = TransformerLM(ModelConfig(tokenizer.vocab_size, dim=16, layers=1, heads=2, seq_len=16))
    assert generate(model, tokenizer, "hello", max_new_tokens=0) == "hello"


@pytest.mark.parametrize("count", [-1, 1.5])
def test_generate_rejects_invalid_token_count(count):
    tokenizer = BPETokenizer()
    model = TransformerLM(ModelConfig(tokenizer.vocab_size, dim=16, layers=1, heads=2, seq_len=16))
    with pytest.raises(ValueError):
        generate(model, tokenizer, "hello", max_new_tokens=count)


def test_generate_rejects_non_string_prompt():
    tokenizer = BPETokenizer()
    model = TransformerLM(ModelConfig(tokenizer.vocab_size, dim=16, layers=1, heads=2, seq_len=16))
    with pytest.raises(TypeError):
        generate(model, tokenizer, 123)

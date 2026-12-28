from kllm.train import encode_splits
from kllm.tokenizer import BPETokenizer


def test_training_sequences_include_inference_boundary_tokens():
    tokenizer = BPETokenizer.train("hello world " * 4, vocab_size=270)
    train_ids, val_ids = encode_splits(tokenizer, "hello world", "tiny test")
    assert train_ids[0] == tokenizer.BOS
    assert train_ids[-1] == tokenizer.EOS
    assert val_ids[0] == tokenizer.BOS
    assert val_ids[-1] == tokenizer.EOS

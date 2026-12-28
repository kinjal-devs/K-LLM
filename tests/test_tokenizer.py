import pytest

from kllm.tokenizer import BPETokenizer


def test_bpe_round_trip_unicode():
    text = "hello hello — नमस्ते!"
    tok = BPETokenizer.train(text * 4, vocab_size=280)
    assert tok.decode(tok.encode(text)) == text


def test_special_tokens_are_reserved():
    tok = BPETokenizer()
    assert tok.BOS == 1 and tok.EOS == 2 and tok.PAD == 0
    assert tok.encode("A", add_bos=True)[0] == tok.BOS


def test_vocab_size_never_exceeds_requested_size():
    tok = BPETokenizer.train("abc", vocab_size=300, min_frequency=1)
    assert tok.vocab_size <= 300


def test_invalid_training_arguments_are_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        BPETokenizer.train("")
    with pytest.raises(ValueError, match="at least 259"):
        BPETokenizer.train("hello", vocab_size=258)
    with pytest.raises(ValueError, match="min_frequency"):
        BPETokenizer.train("hello", min_frequency=0)


def test_encode_requires_text():
    with pytest.raises(TypeError, match="string"):
        BPETokenizer().encode(123)


def test_save_load_preserves_encoding(tmp_path):
    text = "repeat repeat — नमस्ते"
    tok = BPETokenizer.train(text * 3, vocab_size=280)
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == text

from kllm.tokenizer import BPETokenizer


def reference_encode(tokenizer, text):
    ids = list(text.encode("utf-8"))
    while len(ids) > 1:
        candidates = [
            (tokenizer.ranks[(a, b)], i)
            for i, (a, b) in enumerate(zip(ids, ids[1:]))
            if (a, b) in tokenizer.ranks
        ]
        if not candidates:
            break
        _, index = min(candidates)
        pair = (ids[index], ids[index + 1])
        ids[index:index + 2] = [256 + tokenizer.ranks[pair]]
    return [tokenizer.BYTE_OFFSET + token for token in ids]


def test_heap_encoder_matches_original_merge_order():
    tokenizer = BPETokenizer.train(
        ("banana bandana! café नमस्ते spaces  " * 8), vocab_size=300
    )
    samples = [
        "",
        "A language model learns",
        "  leading and trailing  ",
        "banana bandana banana",
        "café नमस्ते — UTF-8",
        "line one\n\nline two",
    ]
    for sample in samples:
        assert tokenizer.encode(sample) == reference_encode(tokenizer, sample)
        assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_large_corpus_encoding_round_trip():
    tokenizer = BPETokenizer.train("A language model learns patterns. " * 20, vocab_size=300)
    text = ("A language model learns patterns, preserves spaces, and handles UTF-8.\n\n" * 1500)
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text


def test_bos_eos_with_empty_and_nonempty_text():
    tokenizer = BPETokenizer()
    assert tokenizer.encode("", add_bos=True, add_eos=True) == [tokenizer.BOS, tokenizer.EOS]
    assert tokenizer.encode("Hi", add_bos=True, add_eos=True)[0] == tokenizer.BOS
    assert tokenizer.encode("Hi", add_bos=True, add_eos=True)[-1] == tokenizer.EOS

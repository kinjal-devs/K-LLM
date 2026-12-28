from kllm.tokenizer import BPETokenizer

def test_bpe_round_trip_unicode():
    text="hello hello — नमस्ते!"
    tok=BPETokenizer.train(text*4,vocab_size=280)
    assert tok.decode(tok.encode(text))==text

def test_special_tokens_are_reserved():
    tok=BPETokenizer()
    assert tok.BOS==1 and tok.EOS==2 and tok.PAD==0
    assert tok.encode("A",add_bos=True)[0]==tok.BOS

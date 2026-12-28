import torch
from kllm.config import ModelConfig
from kllm.model import TransformerLM
from kllm.finetune import conversation_tokens,sft_loss
from kllm.tokenizer import BPETokenizer

def test_assistant_only_targets_have_loss():
    tok=BPETokenizer.train("user assistant hello answer "*4,vocab_size=270)
    ids,mask=conversation_tokens([{"role":"user","content":"hello"},{"role":"assistant","content":"answer"}],tok)
    assert any(mask) and not all(mask)
    model=TransformerLM(ModelConfig(tok.vocab_size,dim=32,layers=1,heads=4,seq_len=64))
    assert torch.isfinite(sft_loss(model,ids,mask))

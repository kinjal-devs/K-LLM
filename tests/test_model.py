import torch
from kllm.config import ModelConfig
from kllm.model import TransformerLM

def test_forward_and_loss():
    model=TransformerLM(ModelConfig(vocab_size=270,dim=32,layers=2,heads=4,seq_len=16))
    x=torch.randint(0,270,(2,8)); logits,loss,_=model(x,x)
    assert logits.shape==(2,8,270) and torch.isfinite(loss)

def test_cached_next_token_matches_full_prefix():
    torch.manual_seed(1)
    model=TransformerLM(ModelConfig(vocab_size=270,dim=32,layers=2,heads=4,seq_len=16)).eval()
    ids=torch.randint(0,270,(1,5))
    with torch.no_grad():
        _,_,cache=model(ids[:,:4],use_cache=True)
        cached,_,_=model(ids[:,4:],past_kv=cache,use_cache=True)
        full,_,_=model(ids)
    assert torch.allclose(cached[:,-1],full[:,-1],atol=1e-5)


def test_token_embedding_uses_stable_initialization():
    torch.manual_seed(7)
    model = TransformerLM(
        ModelConfig(vocab_size=270, dim=32, layers=1, heads=4, seq_len=16)
    )
    weights = model.token_embedding.weight.detach()
    assert abs(weights.mean().item()) < 0.01
    assert 0.01 < weights.std().item() < 0.03
    assert model.lm_head.weight is model.token_embedding.weight

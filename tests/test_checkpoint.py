import torch

from kllm.checkpoint import load_checkpoint, save_checkpoint
from kllm.config import ModelConfig
from kllm.model import TransformerLM
from kllm.tokenizer import BPETokenizer


def test_checkpoint_round_trip_preserves_model_tokenizer_and_step(tmp_path):
    torch.manual_seed(3)
    tokenizer = BPETokenizer.train("checkpoint round trip test " * 8, vocab_size=270)
    model = TransformerLM(ModelConfig(
        vocab_size=tokenizer.vocab_size, dim=32, layers=1, heads=4, seq_len=16
    ))
    model.eval()
    sample = torch.tensor([tokenizer.encode("checkpoint", add_bos=True)])
    with torch.no_grad():
        expected_logits, _, _ = model(sample)

    save_checkpoint(model, tokenizer, tmp_path / "checkpoint", step=17)
    restored, restored_tokenizer, step = load_checkpoint(tmp_path / "checkpoint")

    with torch.no_grad():
        actual_logits, _, _ = restored(sample)
    assert step == 17
    assert restored_tokenizer.decode(restored_tokenizer.encode("checkpoint")) == "checkpoint"
    assert torch.allclose(actual_logits, expected_logits)

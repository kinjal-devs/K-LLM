from pathlib import Path
import torch
from .config import ModelConfig
from .model import TransformerLM
from .tokenizer import BPETokenizer

def save_checkpoint(model, tokenizer, path, step=0):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.config.save(path / "config.json")
    tokenizer.save(path / "tokenizer.json")
    torch.save({"model": model.state_dict(), "step": step}, path / "model.pt")

def load_checkpoint(path, device="cpu"):
    path = Path(path)
    config = ModelConfig.load(path / "config.json")
    tokenizer = BPETokenizer.load(path / "tokenizer.json")
    model = TransformerLM(config).to(device)
    state = torch.load(path / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    return model, tokenizer, state.get("step", 0)

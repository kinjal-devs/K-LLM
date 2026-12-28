"""Small, deterministic text-data helpers for CPU-friendly training."""
from pathlib import Path
import torch


def read_text(path):
    text = Path(path).read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Training text file is empty: {path}")
    return text


def split_text(text, fraction=0.9):
    if not isinstance(text, str) or len(text.strip()) < 4:
        raise ValueError("Training corpus is too small; provide at least a few characters.")
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be greater than 0 and less than 1.")

    cut = int(len(text) * fraction)
    cut = min(max(cut, 1), len(text) - 1)
    train_text, val_text = text[:cut], text[cut:]
    if not train_text.strip() or not val_text.strip():
        raise ValueError("Corpus must contain non-whitespace text in both train and validation splits.")
    return train_text, val_text


def batches(tokens, batch_size, seq_len, device):
    if batch_size < 1 or seq_len < 1:
        raise ValueError("batch_size and seq_len must be positive integers.")
    data = torch.as_tensor(tokens, dtype=torch.long)
    if data.ndim != 1 or len(data) < seq_len + 1:
        raise ValueError(
            f"Need at least {seq_len + 1} tokens for seq_len={seq_len}; got {len(data)}."
        )

    max_start = len(data) - seq_len - 1
    starts = torch.randint(0, max_start + 1, (batch_size,))
    offsets = torch.arange(seq_len)
    positions = starts[:, None] + offsets[None, :]
    x = data[positions].to(device)
    y = data[positions + 1].to(device)
    return x, y

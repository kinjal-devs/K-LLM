from pathlib import Path
import torch

def read_text(path):
    return Path(path).read_text(encoding="utf-8")

def split_text(text, fraction=0.9):
    cut = max(1, int(len(text) * fraction))
    return text[:cut], text[cut:] or text[-max(1, len(text)//10):]

def batches(tokens, batch_size, seq_len, device):
    data = torch.tensor(tokens, dtype=torch.long)
    if len(data) < seq_len + 2:
        raise ValueError("Not enough tokens; add more text or lower --seq-len.")
    max_start = len(data) - seq_len - 1
    starts = torch.randint(0, max_start + 1, (batch_size,))
    x = torch.stack([data[s:s+seq_len] for s in starts]).to(device)
    y = torch.stack([data[s+1:s+seq_len+1] for s in starts]).to(device)
    return x, y

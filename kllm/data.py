from pathlib import Path
import re
import torch

def read_text(path):
    return Path(path).read_text(encoding="utf-8")

def split_text(text, fraction=0.9):
    """Split on paragraph boundaries when possible; fall back for single-block text."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between 0 and 1.")
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]
    if len(paragraphs) >= 2:
        total_length = len("\n\n".join(paragraphs))
        target = total_length * fraction
        best_index = min(
            range(1, len(paragraphs)),
            key=lambda index: abs(len("\n\n".join(paragraphs[:index])) - target),
        )
        return "\n\n".join(paragraphs[:best_index]), "\n\n".join(paragraphs[best_index:])
    cut = max(1, int(len(text) * fraction))
    return text[:cut], text[cut:] or text[-max(1, len(text)//10):]

def effective_seq_len(train_tokens, val_tokens, requested_seq_len):
    """Choose a context that both training and validation splits can support."""
    if requested_seq_len < 1:
        raise ValueError("seq_len must be at least 1.")
    if len(train_tokens) < 3 or len(val_tokens) < 3:
        raise ValueError(
            "Training and validation splits each need at least 3 tokens. "
            "Provide a larger text corpus or adjust the train/validation split."
        )
    return min(requested_seq_len, len(train_tokens) - 2, len(val_tokens) - 2)

def batches(tokens, batch_size, seq_len, device):
    if batch_size < 1 or seq_len < 1:
        raise ValueError("batch_size and seq_len must be at least 1.")
    data = torch.tensor(tokens, dtype=torch.long)
    if len(data) < seq_len + 2:
        raise ValueError("Not enough tokens; add more text or lower --seq-len.")
    max_start = len(data) - seq_len - 1
    starts = torch.randint(0, max_start + 1, (batch_size,))
    x = torch.stack([data[s:s+seq_len] for s in starts]).to(device)
    y = torch.stack([data[s+1:s+seq_len+1] for s in starts]).to(device)
    return x, y

def evaluation_batches(tokens, batch_size, seq_len, device):
    """Yield deterministic, non-overlapping windows covering every next-token target."""
    if batch_size < 1 or seq_len < 1:
        raise ValueError("batch_size and seq_len must be at least 1.")
    data = torch.tensor(tokens, dtype=torch.long)
    if len(data) < 2:
        raise ValueError("Not enough tokens; add more text for evaluation.")
    target_count = len(data) - 1
    full_window_count = target_count // seq_len
    starts = list(range(0, full_window_count * seq_len, seq_len))
    for offset in range(0, len(starts), batch_size):
        group = starts[offset:offset + batch_size]
        x = torch.stack([data[s:s+seq_len] for s in group]).to(device)
        y = torch.stack([data[s+1:s+seq_len+1] for s in group]).to(device)
        yield x, y
    remainder_start = full_window_count * seq_len
    if remainder_start < target_count:
        x = data[remainder_start:target_count].unsqueeze(0).to(device)
        y = data[remainder_start+1:target_count+1].unsqueeze(0).to(device)
        yield x, y

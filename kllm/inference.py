import math
import torch
from torch.nn import functional as F


def _validate_sampling(logits, temperature, top_k, top_p):
    if logits.ndim != 2 or logits.size(-1) < 1:
        raise ValueError("logits must have shape [batch, vocabulary] with a non-empty vocabulary.")
    if not math.isfinite(float(temperature)) or temperature < 0:
        raise ValueError("temperature must be finite and at least 0.")
    if not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer.")
    if not math.isfinite(float(top_p)) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in the interval (0, 1].")


def sample_next(logits, temperature=1.0, top_k=0, top_p=1.0):
    _validate_sampling(logits, temperature, top_k, top_p)
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k > 0:
        values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probabilities = F.softmax(sorted_logits, dim=-1)
        cumulative = probabilities.cumsum(dim=-1)
        remove = cumulative - probabilities >= top_p
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_indices, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=80, temperature=0.8, top_k=40, top_p=0.95, use_cache=True):
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer.")
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string.")
    model.eval()
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt, add_bos=True) or [tokenizer.BOS]
    output = list(ids[-model.config.seq_len:])
    if max_new_tokens == 0:
        return tokenizer.decode([x for x in output if x not in (tokenizer.BOS, tokenizer.PAD)])
    context = torch.tensor([output], dtype=torch.long, device=device)
    logits, _, cache = model(context, use_cache=use_cache)
    next_logits = logits[:, -1, :]
    for _ in range(max_new_tokens):
        token = sample_next(next_logits, temperature, top_k, top_p)
        value = token.item()
        if value == tokenizer.EOS:
            break
        output.append(value)
        if use_cache and cache[0][0].shape[-2] < model.config.seq_len:
            logits, _, cache = model(token, past_kv=cache, use_cache=True)
            next_logits = logits[:, -1, :]
        else:
            context = torch.tensor([output[-model.config.seq_len:]], device=device)
            logits, _, cache = model(context, use_cache=use_cache)
            next_logits = logits[:, -1, :]
    return tokenizer.decode([x for x in output if x not in (tokenizer.BOS, tokenizer.PAD)])

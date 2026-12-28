"""A compact decoder-only Transformer with RoPE and a per-layer KV cache."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import ModelConfig

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return x * scale.to(x.dtype) * self.weight

def apply_rope(x, offset=0):
    _, _, length, dim = x.shape
    half = dim // 2
    if half == 0:
        return x
    positions = torch.arange(offset, offset + length, device=x.device, dtype=torch.float32)
    frequencies = 1.0 / (10000 ** (torch.arange(half, device=x.device).float() / half))
    angles = positions[:, None] * frequencies[None, :]
    cos, sin = angles.cos()[None, None], angles.sin()[None, None]
    first, second = x[..., :half], x[..., half:2*half]
    rotated = torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
    return torch.cat((rotated, x[..., 2*half:]), dim=-1) if dim % 2 else rotated

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.dim % config.heads == 0
        self.heads = config.heads
        self.head_dim = config.dim // config.heads
        self.qkv = nn.Linear(config.dim, 3 * config.dim, bias=False)
        self.proj = nn.Linear(config.dim, config.dim, bias=False)
        self.dropout = config.dropout

    def forward(self, x, past_kv=None, use_cache=False):
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def split(t):
            return t.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)
        past_length = 0 if past_kv is None else past_kv[0].shape[-2]
        q, k = apply_rope(q, past_length), apply_rope(k, past_length)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=-2)
            v = torch.cat((past_kv[1], v), dim=-2)
        total_length = k.shape[-2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        q_positions = torch.arange(past_length, past_length + length, device=x.device)
        k_positions = torch.arange(total_length, device=x.device)
        mask = k_positions[None, :] <= q_positions[:, None]
        scores = scores.masked_fill(~mask[None, None], float("-inf"))
        weights = F.softmax(scores.float(), dim=-1).to(scores.dtype)
        weights = F.dropout(weights, self.dropout, self.training)
        output = (weights @ v).transpose(1, 2).contiguous().view(batch, length, dim)
        cache = (k, v) if use_cache else None
        return self.proj(output), cache

class SwiGLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = int(8 * dim / 3)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(config.dim), RMSNorm(config.dim)
        self.attn, self.mlp = CausalSelfAttention(config), SwiGLU(config.dim)

    def forward(self, x, past_kv=None, use_cache=False):
        attn, cache = self.attn(self.norm1(x), past_kv, use_cache)
        x = x + attn
        x = x + self.mlp(self.norm2(x))
        return x, cache

class TransformerLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
        # Keep tied input/output embeddings at a stable scale for early training.
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.layers)])
        self.norm = RMSNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids, targets=None, past_kv=None, use_cache=False):
        batch, length = input_ids.shape
        past_length = 0 if past_kv is None else past_kv[0][0].shape[-2]
        if past_length + length > self.config.seq_len:
            raise ValueError("Sequence exceeds configured context length.")
        x = self.token_embedding(input_ids)
        new_cache = []
        for i, block in enumerate(self.blocks):
            old = None if past_kv is None else past_kv[i]
            x, cache = block(x, old, use_cache)
            if use_cache:
                new_cache.append(cache)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss, new_cache if use_cache else None

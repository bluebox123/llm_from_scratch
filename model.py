"""
Inference-only architecture for the FineWeb-Edu GPT.

This is a clean, self-contained re-implementation of the model's forward pass,
written from the architecture spec (RoPE, RMSNorm, ReLU^2 MLP, QK-norm, tied
embeddings, logit soft-cap). It only needs to reproduce the module layout so the
trained checkpoint's weights load correctly. No training code is used here.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope(head_dim, seq_len, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    T, hd = x.size(-2), x.size(-1)
    cos = cos[:T].view(1, 1, T, hd // 2)
    sin = sin[:T].view(1, 1, T, hd // 2)
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def rmsnorm(x):
    return F.rms_norm(x, (x.size(-1),))


class Attention(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.nh = C["n_head"]
        self.hd = C["n_embd"] // C["n_head"]
        self.qkv = nn.Linear(C["n_embd"], 3 * C["n_embd"], bias=False)
        self.proj = nn.Linear(C["n_embd"], C["n_embd"], bias=False)

    def forward(self, x, cos, sin):
        B, T, Cd = x.shape
        q, k, v = self.qkv(x).split(Cd, dim=2)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        q, k = rmsnorm(q), rmsnorm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, Cd))


class MLP(nn.Module):
    def __init__(self, C):
        super().__init__()
        h = 4 * C["n_embd"]
        self.fc = nn.Linear(C["n_embd"], h, bias=False)
        self.proj = nn.Linear(h, C["n_embd"], bias=False)

    def forward(self, x):
        return self.proj(F.relu(self.fc(x)).square())


class Block(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.attn = Attention(C)
        self.mlp = MLP(C)

    def forward(self, x, cos, sin):
        x = x + self.attn(rmsnorm(x), cos, sin)
        x = x + self.mlp(rmsnorm(x))
        return x


class GPT(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.C = C
        self.wte = nn.Embedding(C["vocab_size"], C["n_embd"])
        self.blocks = nn.ModuleList([Block(C) for _ in range(C["n_layer"])])
        cos, sin = precompute_rope(C["n_embd"] // C["n_head"], C["block_size"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, idx):
        x = self.wte(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        x = rmsnorm(x)
        logits = F.linear(x, self.wte.weight)      # tied output head
        logits = 30.0 * torch.tanh(logits / 30.0)  # logit soft-cap
        return logits

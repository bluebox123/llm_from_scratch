
import math, torch, torch.nn as nn, torch.nn.functional as F

# ---- Frequency Phase Alignment (RoPE) ----
def precompute_rope(head_dim, seq_len, base=10000.0, device="cpu"):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()

def apply_rope(x, cos, sin):
    T, hd = x.size(-2), x.size(-1)
    cos = cos[:T].view(1, 1, T, hd // 2); sin = sin[:T].view(1, 1, T, hd // 2)
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

# ---- Signal Amplitude Normalization ----
def rmsnorm(x): return F.rms_norm(x, (x.size(-1),))

# ---- Multi-Channel Signal Attention ----
class Attention(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.nh = C["n_head"]; self.hd = C["n_embd"] // C["n_head"]
        self.qkv  = nn.Linear(C["n_embd"], 3 * C["n_embd"], bias=False)
        self.proj = nn.Linear(C["n_embd"], C["n_embd"], bias=False); self.proj.weight.data.zero_()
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

# ---- Synaptic Burst (Feedforward) ----
class MLP(nn.Module):
    def __init__(self, C):
        super().__init__()
        h = 4 * C["n_embd"]
        self.fc   = nn.Linear(C["n_embd"], h, bias=False)
        self.proj = nn.Linear(h, C["n_embd"], bias=False); self.proj.weight.data.zero_()
    def forward(self, x): return self.proj(F.relu(self.fc(x)).square())

# ---- Cortical Column ----
class Block(nn.Module):
    def __init__(self, C):
        super().__init__(); self.attn = Attention(C); self.mlp = MLP(C)
    def forward(self, x, cos, sin):
        x = x + self.attn(rmsnorm(x), cos, sin)
        x = x + self.mlp(rmsnorm(x))
        return x

# ---- Core Neural Matrix (GPT) ----
class GPT(nn.Module):
    def __init__(self, C):
        super().__init__(); self.C = C
        self.wte = nn.Embedding(C["vocab_size"], C["n_embd"])
        self.blocks = nn.ModuleList([Block(C) for _ in range(C["n_layer"])])
        nn.init.normal_(self.wte.weight, std=0.02)
        cos, sin = precompute_rope(C["n_embd"] // C["n_head"], C["block_size"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
    def forward(self, idx, targets=None):
        x = self.wte(idx)
        for b in self.blocks: x = b(x, self.cos, self.sin)
        x = rmsnorm(x)
        logits = F.linear(x, self.wte.weight)
        logits = 30.0 * torch.tanh(logits / 30.0)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

# ---- Neuromodulator: Noise Filtering & Gradient Orthogonalization ----
@torch.compile
def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16(); X = X / (X.norm() + eps)
    tr = G.size(0) > G.size(1)
    if tr: X = X.T
    for _ in range(steps):
        A = X @ X.T; B = b * A + c * (A @ A); X = a * X + B @ X
    if tr: X = X.T
    return X.to(G.dtype)

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                st = self.state[p]
                if "buf" not in st: st["buf"] = torch.zeros_like(p.grad)
                buf = st["buf"]; buf.mul_(g["momentum"]).add_(p.grad)
                grad = p.grad.add(buf, alpha=g["momentum"]) if g["nesterov"] else buf
                u = zeropower_via_newtonschulz5(grad, steps=g["ns_steps"])
                p.add_(u, alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)

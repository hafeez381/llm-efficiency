"""Part B model: one two-block pre-norm Transformer where only the attention operator changes."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D, H, DH, T_MAX, VOCAB, WINDOW, EPS = 128, 4, 32, 8192, 256, 64, 1e-6
ATTN = ("dense", "window", "dilated", "linear", "delta")


def build_mask(kind, T, device):
    """Boolean (heads, T, T) mask, True = may attend. A correctness implementation, not a sparse kernel."""
    off = torch.arange(T, device=device)[:, None] - torch.arange(T, device=device)[None, :]   # i - j
    causal = off >= 0
    window = causal & (off < WINDOW)                                   # offsets 0..63
    if kind == "dense":
        return causal.expand(H, T, T)
    if kind == "window":
        return window.expand(H, T, T)
    dil = causal & (off % 4 == 0) & (off <= 252)                       # offsets 0, 4, ..., 252
    return torch.stack([window, window, dil, dil])                    # two local heads, two dilated heads


@torch.jit.script
def delta_scan(phi_q, phi_k, v, beta):
    """Delta rule: S_t = S_{t-1} + beta_t phi(k_t) (v_t - S_{t-1}^T phi(k_t))^T, read S_t^T phi(q_t).
    phi_* (B, H, T, F), v (B, H, T, d), beta (B, H, T, 1)."""
    B, Hh, T, Fd = phi_k.shape
    S = torch.zeros(B, Hh, Fd, v.shape[-1], device=v.device, dtype=v.dtype)
    out = []
    ks, vs, qs, bs = phi_k.unbind(2), v.unbind(2), phi_q.unbind(2), beta.unbind(2)
    for t in range(T):
        k = ks[t].unsqueeze(-1)                                        # (B, H, F, 1)
        old = (S * k).sum(2)                                           # (B, H, d) current value for this key
        S = S + k * (bs[t] * (vs[t] - old)).unsqueeze(2)
        out.append((S * qs[t].unsqueeze(-1)).sum(2))
    return torch.stack(out, 2)


def delta_phi(x):
    """ELU+1 features plus one constant feature, L2-normalised: 33-dim, so S has 33 x 32 = 1,056 elements."""
    f = F.elu(x) + 1
    return F.normalize(torch.cat([f, torch.ones_like(f[..., :1])], -1), dim=-1)


class Attention(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.qkv = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)
        if kind == "delta":
            self.beta = nn.Linear(D, H)

    def forward(self, x, kind=None):
        kind = kind or self.kind
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, H, DH).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        if kind in ("dense", "window", "dilated"):
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=build_mask(kind, T, x.device))
        elif kind == "linear":
            pq, pk = F.elu(q) + 1, F.elu(k) + 1
            S = torch.cumsum(pk.unsqueeze(-1) * v.unsqueeze(-2), dim=2)     # prefix tensor (B, H, T, 32, 32)
            z = torch.cumsum(pk, dim=2)
            a = (pq.unsqueeze(-2) @ S).squeeze(-2) / ((pq * z).sum(-1, keepdim=True) + EPS)
        else:
            beta = torch.sigmoid(self.beta(x)).transpose(1, 2).unsqueeze(-1)
            a = delta_scan(delta_phi(q), delta_phi(k), v, beta)
        return self.out(a.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.ln1, self.attn, self.ln2 = nn.LayerNorm(D), Attention(kind), nn.LayerNorm(D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x, kind=None):
        x = x + self.attn(self.ln1(x), kind)
        return x + self.mlp(self.ln2(x))


def sinusoid(T, device):
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, D, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / D))
    pe = torch.zeros(T, D, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        assert kind in ATTN
        self.kind = kind
        self.emb = nn.Embedding(VOCAB, D)
        self.blocks = nn.ModuleList([Block(kind), Block(kind)])
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB)                                 # untied

    def forward(self, tokens, kind=None):
        """kind overrides the mask at test time (the isolation control on a trained dense model)."""
        x = self.emb(tokens) + sinusoid(tokens.shape[1], tokens.device)
        for b in self.blocks:
            x = b(x, kind)
        return self.head(self.ln(x))

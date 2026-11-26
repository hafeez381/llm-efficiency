"""Part A operators on (B, H, L, d) tensors: dense, tiled online softmax (spec eq. 5), PyTorch SDPA."""
import math

import torch
import torch.nn.functional as F


def dense(q, k, v, key_mask=None):
    """Explicit QK^T, causal mask, max-subtracted softmax, times V. A fully masked row gives NaN."""
    L, d = q.shape[-2], q.shape[-1]
    s = q @ k.transpose(-1, -2) / math.sqrt(d)
    allow = torch.ones(L, L, dtype=torch.bool, device=q.device).tril()
    if key_mask is not None:
        allow = allow & key_mask
    s = s.masked_fill(~allow, float("-inf"))
    e = torch.exp(s - s.amax(-1, keepdim=True).detach())
    return (e / e.sum(-1, keepdim=True)) @ v


def tiled(q, k, v, tile=128, key_mask=None):
    """Blockwise exact causal attention with FP32 tile scores, running max, normaliser and numerator.
    Never builds the L x L score matrix. Backward is plain autograd, so it stores intermediates."""
    L, d = q.shape[-2], q.shape[-1]
    vf = v.float()
    out = []
    for i0 in range(0, L, tile):
        i1 = min(i0 + tile, L)
        qb = q[..., i0:i1, :]
        m = torch.full(qb.shape[:-1] + (1,), float("-inf"), device=q.device)
        ell = torch.zeros_like(m)
        o = torch.zeros(qb.shape[:-1] + (v.shape[-1],), device=q.device)
        for j0 in range(0, i1, tile):            # tiles fully above the diagonal are never touched
            j1 = min(j0 + tile, L)
            # scores in FP32: an FP16 product can overflow before the running max can rescale it
            s = qb.float() @ k[..., j0:j1, :].float().transpose(-1, -2) / math.sqrt(d)
            if j1 > i0 + 1:                       # tile crosses the diagonal: mask j > i
                i = torch.arange(i0, i1, device=q.device)[:, None]
                s = s.masked_fill(torch.arange(j0, j1, device=q.device)[None, :] > i, float("-inf"))
            if key_mask is not None:
                s = s.masked_fill(~key_mask[..., j0:j1], float("-inf"))
            new_m = torch.maximum(m, s.amax(-1, keepdim=True).detach())
            shift = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
            decay = torch.exp(m - shift)
            e = torch.exp(s - shift)
            ell = decay * ell + e.sum(-1, keepdim=True)
            o = decay * o + e @ vf[..., j0:j1, :]
            m = new_m
        out.append(torch.where(ell > 0, o / ell.clamp(min=1e-30), torch.zeros_like(o)))
    return torch.cat(out, -2).to(q.dtype)


def sdpa(q, k, v, key_mask=None):
    if key_mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    L = q.shape[-2]
    allow = torch.ones(L, L, dtype=torch.bool, device=q.device).tril() & key_mask
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allow)

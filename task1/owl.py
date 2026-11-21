"""D1/D2: OWL layerwise outlier distribution (LOD) on Wanda scores, and the block allocation rule."""
import torch
from .model_io import eligible
from .prune import scores


@torch.no_grad()
def lod(model, norms, Ms=(3, 5, 7, 10)):
    """Per block: fraction of Wanda scores above M x the block's mean Wanda score."""
    blocks = {}
    for i, n, m in eligible(model):
        blocks.setdefault(i, []).append((m.weight, norms[(i, n)]))
    out = {M: [] for M in Ms}
    for i in sorted(blocks):
        tot = sum(scores(W, x).sum().item() for W, x in blocks[i])
        cnt = sum(W.numel() for W, _ in blocks[i])
        mean = tot / cnt
        for M in Ms:
            out[M].append(sum((scores(W, x) > M * mean).sum().item() for W, x in blocks[i]) / cnt)
    return out


def allocate(lod_values, S, lam, lo=0.10, hi=0.85):
    """s_l = S + lam*(1 - 2*LOD~_l), recentred to mean S, then clipped to [lo, hi] with the excess
    redistributed over unclipped blocks until the mean equals S (blocks have equal sizes)."""
    v = torch.tensor(lod_values, dtype=torch.float64)
    t = (v - v.min()) / (v.max() - v.min()).clamp(min=1e-12)
    s = S + lam * (1 - 2 * t)
    s = s - s.mean() + S
    for _ in range(100):
        s = s.clamp(lo, hi)
        gap = S - s.mean().item()
        if abs(gap) < 1e-12:
            break
        free = (s < hi) if gap > 0 else (s > lo)   # blocks that can still move toward the target mean
        s[free] += gap * len(s) / int(free.sum())
    assert abs(s.mean().item() - S) < 1e-9 and s.min() >= lo - 1e-12 and s.max() <= hi + 1e-12
    return s.tolist()

"""Per-output-row unstructured masks (magnitude, Wanda), exact zero counts, and the 2:4 mask."""
import torch


def scores(W, norm=None):
    """Magnitude |W| (norm None) or Wanda |W| * ||X_j||_2, broadcast over output rows."""
    s = W.abs().float()
    return s if norm is None else s * norm.to(W.device)[None, :]


def row_counts(d_out, zeros):
    """Spread an exact zero count over rows: base per row, the remainder on the first rows."""
    base, rem = divmod(int(zeros), d_out)
    c = torch.full((d_out,), base, dtype=torch.long)
    c[:rem] += 1
    return c


def row_mask(score, zeros):
    """Boolean keep-mask zeroing exactly `zeros` entries, the lowest-score ones within each row.
    Ties break by column index (stable sort), so masks are deterministic."""
    d_out, d_in = score.shape
    k = row_counts(d_out, zeros).to(score.device)
    order = torch.argsort(score, dim=1, stable=True)
    rank = torch.empty_like(order); rank.scatter_(1, order, torch.arange(d_in, device=score.device).expand(d_out, -1))
    return rank >= k[:, None]


def mask_2of4(score):
    """Keep the two highest-score weights in every group of 4 contiguous input columns."""
    d_out, d_in = score.shape
    assert d_in % 4 == 0
    g = score.reshape(d_out, d_in // 4, 4)
    top = g.topk(2, dim=-1).indices
    keep = torch.zeros_like(g, dtype=torch.bool).scatter_(-1, top, True)
    return keep.reshape(d_out, d_in)


def allocate_zeros(targets_real, total):
    """Largest-remainder rounding: integer zero counts per unit summing exactly to `total`."""
    t = torch.tensor(targets_real, dtype=torch.float64)
    t = t * (total / t.sum())
    fl = torch.floor(t).long()
    rem = int(total - fl.sum())
    fl[torch.argsort(-(t - fl), stable=True)[:rem]] += 1
    return fl.tolist()

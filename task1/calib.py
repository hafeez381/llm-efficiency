"""Calibration passes: per-input-channel statistics (Wanda norms, AWQ magnitudes) and
layer-output error of a compressed weight set measured on inputs from the unchanged model (S3)."""
import torch
from .model_io import eligible


def _run(model, seqs, bs=8):
    with torch.no_grad():
        for i in range(0, len(seqs), bs):
            model(input_ids=torch.tensor(seqs[i:i + bs], device=model.device))


def input_stats(model, seqs):
    """For each eligible projection: sum of x_j^2 and sum of |x_j| over all calibration tokens (FP32)."""
    stats, hooks = {}, []
    for i, n, m in eligible(model):
        d = m.in_features
        stats[(i, n)] = {"sq": torch.zeros(d, device=m.weight.device), "abs": torch.zeros(d, device=m.weight.device), "tokens": 0}
        def hook(mod, args, key=(i, n)):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            s = stats[key]; s["sq"] += (x * x).sum(0); s["abs"] += x.abs().sum(0); s["tokens"] += x.shape[0]
        hooks.append(m.register_forward_pre_hook(hook))
    try:
        _run(model, seqs)
    finally:
        for h in hooks: h.remove()
    return {k: {"norm": v["sq"].sqrt().cpu(), "mean_abs": (v["abs"] / v["tokens"]).cpu(), "tokens": v["tokens"]} for k, v in stats.items()}


def layer_error(model, seqs, new_weights, scales=None):
    """Model holds the ORIGINAL weights. new_weights[(i,n)] is the compressed effective weight
    (for AWQ: the dequantized scaled weight divided back by its input scale). Returns per-projection
    ||(W - W_hat) x||^2 and ||W x||^2 summed over calibration tokens."""
    acc, hooks = {}, []
    for i, n, m in eligible(model):
        acc[(i, n)] = [0.0, 0.0]
        def hook(mod, args, key=(i, n), mod_ref=m):
            x = args[0].reshape(-1, args[0].shape[-1])
            dw = (mod_ref.weight - new_weights[key].to(mod_ref.weight.device))
            for c in range(0, x.shape[0], 4096):
                xc = x[c:c + 4096]
                acc[key][0] += (xc @ dw.T).float().pow(2).sum().item()
                acc[key][1] += (xc @ mod_ref.weight.T).float().pow(2).sum().item()
        hooks.append(m.register_forward_pre_hook(hook))
    try:
        _run(model, seqs)
    finally:
        for h in hooks: h.remove()
    per = {f"{i}.{n}": {"err": e, "ref": r, "rel": e / r} for (i, n), (e, r) in acc.items()}
    sizes = {f"{i}.{n}": m.weight.numel() for i, n, m in eligible(model)}
    tot = sum(sizes.values())
    return {"per_projection": per, "weighted_rel": sum(per[k]["rel"] * sizes[k] for k in per) / tot}

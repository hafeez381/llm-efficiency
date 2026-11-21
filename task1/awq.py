"""D6: AWQ-style activation-aware scale search on FP16 calibration inputs, exact folding, then the Q1 quantizer.

Reproduced from AWQ: per-input-channel scales s = mean|x|^alpha found by grid search on calibration
activations, folded into the preceding RMSNorm (q/k/v, gate/up) or into up_proj's rows (down_proj).
Not reproduced: the module-output objective (we use the summed output error of the group's linear
layers), the weight-clipping search, and the fused W4A16 kernels. o_proj reads V through GQA
(2 KV heads feed 12 query heads), so its inverse scales cannot fold into v_proj; they are kept as
1536 FP16 values per block applied to o_proj's input and counted in the byte budget."""
import torch
from .quant import fake_quant

ALPHAS = [i / 20 for i in range(21)]
GROUPS = {"qkv": ("q_proj", "k_proj", "v_proj"), "o": ("o_proj",), "gu": ("gate_proj", "up_proj"), "d": ("down_proj",)}
INPUT_OF = {"qkv": "q_proj", "o": "o_proj", "gu": "gate_proj", "d": "down_proj"}


class _Stop(Exception):
    pass


def _mods(layer):
    return {n: getattr(layer.self_attn, n, None) or getattr(layer.mlp, n) for g in GROUPS.values() for n in g}


@torch.no_grad()
def capture_block_inputs(model, seqs, li, bs=8):
    """FP16 inputs of block li's four linear groups over all calibration tokens (unchanged model)."""
    layer = model.model.layers[li]; mods = _mods(layer)
    got = {g: [] for g in GROUPS}
    hooks = [mods[INPUT_OF[g]].register_forward_pre_hook(lambda m, a, g=g: got[g].append(a[0].reshape(-1, a[0].shape[-1])))
             for g in GROUPS]
    def stop(m, a, o): raise _Stop
    hooks.append(mods["down_proj"].register_forward_hook(stop))
    try:
        for i in range(0, len(seqs), bs):
            try:
                model(input_ids=torch.tensor(seqs[i:i + bs], device=model.device))
            except _Stop:
                pass
    finally:
        for h in hooks: h.remove()
    return {g: torch.cat(v) for g, v in got.items()}


def _err(X, Ws, Weffs, chunk=8192):
    e = 0.0
    for W, We in zip(Ws, Weffs):
        dW = We.to(X.dtype) - W.to(X.dtype)
        for c in range(0, X.shape[0], chunk):
            e += (X[c:c + chunk] @ dW.T).float().pow(2).sum().item()
    return e


def scale_vec(mean_abs, alpha):
    s = mean_abs.float().clamp(min=1e-4).pow(alpha)
    return (s / (s.max() * s.min()).sqrt()).clamp(min=1e-4)


@torch.no_grad()
def search_block(model, X, li, bits):
    """For each group and bit width, the alpha minimizing summed output error. Returns {b: {g: (alpha, s)}}."""
    mods = _mods(model.model.layers[li])
    out = {b: {} for b in bits}
    for g, names in GROUPS.items():
        x = X[g]; Ws = [mods[n].weight for n in names]
        ma = x.abs().float().mean(0)
        for b in bits:
            best = None
            for a in ALPHAS:
                s = scale_vec(ma, a).to(x.dtype)
                Weffs = [fake_quant(W * s[None, :], b) / s[None, :] for W in Ws]
                e = _err(x, Ws, Weffs)
                if best is None or e < best[0]:
                    best = (e, a, s.cpu())
            out[b][g] = {"alpha": best[1], "scale": best[2], "err": best[0]}
    return out


@torch.no_grad()
def apply(model, scales, bits, blocks=None):
    """Fold the scales of `scales[li]` into block li and fake-quantize at bits[li] (None = no rounding,
    used for the rescaling check). Returns effective weights in the ORIGINAL input space for layer_error."""
    eff = {}
    for li, layer in enumerate(model.model.layers):
        if blocks is not None and li not in blocks:
            continue
        sc, b, m = scales[li], bits[li], _mods(layer)
        dev = layer.input_layernorm.weight.device
        s_qkv, s_o, s_gu, s_d = (sc[g]["scale"].to(dev).half() for g in ("qkv", "o", "gu", "d"))
        layer.input_layernorm.weight.div_(s_qkv)
        layer.post_attention_layernorm.weight.div_(s_gu)
        for n in GROUPS["qkv"]: m[n].weight.mul_(s_qkv[None, :])
        for n in GROUPS["gu"]: m[n].weight.mul_(s_gu[None, :])
        m["up_proj"].weight.div_(s_d[:, None])
        m["down_proj"].weight.mul_(s_d[None, :])
        m["o_proj"].weight.mul_(s_o[None, :])
        m["o_proj"].register_forward_pre_hook(lambda mod, a, s=s_o: (a[0] / s,))
        in_s = {"q_proj": s_qkv, "k_proj": s_qkv, "v_proj": s_qkv, "o_proj": s_o, "gate_proj": s_gu, "up_proj": s_gu, "down_proj": s_d}
        for n, mod in m.items():
            if b is not None:
                mod.weight.copy_(fake_quant(mod.weight, b))
            w = mod.weight / in_s[n][None, :]
            if n == "up_proj":
                w = w * s_d[:, None]
            eff[(li, n)] = w.half()
    return eff


def o_scale_bytes(model):
    return sum(2 * layer.self_attn.o_proj.in_features for layer in model.model.layers)

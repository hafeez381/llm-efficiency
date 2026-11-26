"""Part C cache compression: byte accounting (spec eq. 7), retention policies, group-64 quantisation.
Policies see only lengths and attention scores, never the gold code or evidence offsets."""
import torch

GROUP, SINKS, RECENT = 64, 8, 64
META = 4        # FP16 scale + FP16 offset per group


def budget_int4(L, nd):
    """M_4(L): nd = layers * kv_heads * head_dim stored elements per token, for each of K and V."""
    return 2 * nd * ((L // GROUP) * (GROUP * 4 // 8 + META) + 2 * (L % GROUP))


def eviction_bytes(n, nd, idx_bytes):
    return n * 4 * nd + idx_bytes


def max_keep(budget, nd, indexed):
    """Largest legal FP16 position count. Question-aware stores int16 per position, sink-plus-recent two ranges."""
    return budget // (4 * nd + 2) if indexed else (budget - 4) // (4 * nd)


def hybrid_bytes(n16, L, nd):
    n2 = L - n16
    assert n2 % GROUP == 0
    return n16 * 4 * nd + 2 * nd * (n2 // GROUP) * (GROUP * 2 // 8 + META) + 2 * n16


def hybrid_n16(L, nd, budget):
    """Largest FP16 count congruent to L mod 64 (so INT2 holds complete groups) within the budget."""
    best = None
    for n16 in range(L % GROUP, L + 1, GROUP):
        if n16 >= SINKS + RECENT and hybrid_bytes(n16, L, nd) <= budget:
            best = n16
    assert best is not None, "no legal hybrid allocation"
    return best


def sink_recent(L, n):
    n = min(n, L)
    return torch.cat([torch.arange(SINKS), torch.arange(L - (n - SINKS), L)])


def question_aware(scores, n):
    """8 sinks, 64 most recent, and the highest-scored remaining positions. `scores` is (L,)."""
    L = scores.numel(); n = min(n, L)
    assert n >= SINKS + RECENT, f"budget keeps only {n} positions, fewer than the {SINKS + RECENT} safeguards"
    middle = scores[SINKS:L - RECENT]
    top = torch.topk(middle, n - SINKS - RECENT).indices + SINKS
    return torch.cat([torch.arange(SINKS), top.cpu(), torch.arange(L - RECENT, L)]).sort().values


def _group(x, channelwise):
    """(B, H, n, d) -> groups of 64 on the last axis. Channel-wise groups 64 tokens of one channel."""
    B, H, n, d = x.shape
    if channelwise:
        return x.reshape(B, H, n // GROUP, GROUP, d).transpose(-1, -2)
    return x.reshape(B, H, n, d // GROUP, GROUP)


def _ungroup(g, channelwise, shape):
    if channelwise:
        g = g.transpose(-1, -2)
    return g.reshape(shape)


def quantize(x, bits, channelwise):
    """Asymmetric: offset = group min (FP16), scale = range / (2^b - 1) (FP16), round half to even."""
    g = _group(x.float(), channelwise)
    lo = g.amin(-1, keepdim=True).half()
    hi = g.amax(-1, keepdim=True).half()
    s = ((hi.float() - lo.float()) / (2 ** bits - 1)).half()
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round((g - lo.float()) / s.float()).clamp(0, 2 ** bits - 1).to(torch.uint8)
    return q, s, lo


def dequantize(q, s, lo, channelwise, shape, dtype):
    return _ungroup(lo.float() + q.float() * s.float(), channelwise, shape).to(dtype)


def pack_bits(q, bits):
    per = 8 // bits
    flat = q.reshape(-1, per)
    out = torch.zeros(flat.shape[0], dtype=torch.uint8, device=q.device)
    for i in range(per):
        out |= flat[:, i] << (bits * i)
    return out


def unpack_bits(p, bits, shape):
    per = 8 // bits
    return torch.stack([(p >> (bits * i)) & (2 ** bits - 1) for i in range(per)], 1).reshape(shape)


def pack(x, bits, channelwise):
    q, s, lo = quantize(x, bits, channelwise)
    return {"p": pack_bits(q, bits), "s": s, "lo": lo, "qshape": q.shape, "shape": x.shape,
            "bits": bits, "cw": channelwise, "dtype": x.dtype}


def unpack(z):
    return dequantize(unpack_bits(z["p"], z["bits"], z["qshape"]), z["s"], z["lo"], z["cw"], z["shape"], z["dtype"])


def packed_nbytes(z):
    return z["p"].numel() + 2 * z["s"].numel() + 2 * z["lo"].numel()


def fake(x, bits, channelwise):
    return dequantize(*quantize(x, bits, channelwise), channelwise, x.shape, x.dtype)


METHODS = ("fp16", "sink_recent", "question", "int4_tw", "int4_cw", "hybrid")


def compress(method, keys, values, scores, nd):
    """keys/values: lists (per layer) of (1, H, L, d). Returns new lists plus accounting.
    Quantised methods store dequantised FP16 (for SDPA); bytes are counted from actual packed tensors."""
    L = keys[0].shape[2]
    B = budget_int4(L, nd)
    info = {"L": L, "budget": B, "kept_fp16": None, "append_from": None, "int2_positions": 0}
    if method == "fp16":
        info.update(bytes=4 * nd * L, kept_fp16=torch.arange(L))
        return [k.clone() for k in keys], [v.clone() for v in values], info
    if method in ("sink_recent", "question"):
        indexed = method == "question"
        n = max_keep(B, nd, indexed)
        idx = question_aware(scores, n) if indexed else sink_recent(L, n)
        dev = keys[0].device
        K = [k.index_select(2, idx.to(dev)) for k in keys]
        V = [v.index_select(2, idx.to(dev)) for v in values]
        payload = sum(2 * (k.numel() + v.numel()) for k, v in zip(K, V))
        info.update(bytes=payload + (2 * len(idx) if indexed else 4), kept_fp16=idx)
        return K, V, info
    K, V = [k.clone() for k in keys], [v.clone() for v in values]
    err = {"K": [0.0, 0.0], "V": [0.0, 0.0]}           # summed squared error and squared norm over quantised entries

    def track(name, x, y):
        err[name][0] += float(((x.float() - y.float()) ** 2).sum())
        err[name][1] += float((x.float() ** 2).sum())

    def finish():
        info["recon_rel"] = {n: (e / max(n2, 1e-30)) ** 0.5 for n, (e, n2) in err.items()}

    if method in ("int4_tw", "int4_cw"):
        nq = (L // GROUP) * GROUP
        cw = method == "int4_cw"
        total = 0
        for i in range(len(K)):
            for store, channelwise in ((K, cw), (V, False)):
                z = pack(store[i][:, :, :nq], 4, channelwise)
                y = unpack(z)
                track("K" if store is K else "V", store[i][:, :, :nq], y)
                store[i][:, :, :nq] = y
                total += packed_nbytes(z) + 2 * store[i][:, :, nq:].numel()
        info.update(bytes=total, append_from=nq, layout=method)
        finish()
        return K, V, info
    # hybrid
    n16 = hybrid_n16(L, nd, B)
    idx = question_aware(scores, n16)
    low = torch.ones(L, dtype=torch.bool); low[idx] = False
    low = low.nonzero().flatten().to(keys[0].device)
    total = 2 * len(idx)
    for i in range(len(K)):
        for store, channelwise in ((K, True), (V, False)):
            x = store[i].index_select(2, low)                              # gather, then group in position order
            z = pack(x, 2, channelwise)
            y = unpack(z)
            track("K" if store is K else "V", x, y)
            store[i].index_copy_(2, low, y)
            total += packed_nbytes(z) + 2 * len(idx) * store[i].shape[1] * store[i].shape[3]
    info.update(bytes=total, kept_fp16=idx, int2_positions=int(low.numel()))
    finish()
    return K, V, info


def compress_appended(cache, info):
    """INT4 methods: appended tokens join the FP16 residual and are quantised each time 64 accumulate (S12)."""
    if info.get("append_from") is None:
        return
    cw = info["layout"] == "int4_cw"
    while cache.get_seq_length() - info["append_from"] >= GROUP:
        a = info["append_from"]
        for layer in cache.layers:
            layer.keys[:, :, a:a + GROUP] = fake(layer.keys[:, :, a:a + GROUP], 4, cw)
            layer.values[:, :, a:a + GROUP] = fake(layer.values[:, :, a:a + GROUP], 4, False)
        info["append_from"] = a + GROUP

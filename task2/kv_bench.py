"""C5: packed-cache encode/decode and decode-step latency at batch 1 and 8, both context lengths."""
import argparse
import pathlib

import torch

from common import env
from common.io import write_json
from common.timing import time_fn
from task2 import kv_methods as M
from task2.kv_run import cases, encode, load, make_cache, prefill, score_context


def encode_cache(method, K, V, idx):
    """Serialise a batched FP16 cache. idx: per-batch FP16 positions (hybrid)."""
    L = K[0].shape[2]
    if method == "fp16":
        return {"raw": (K, V)}
    out = []
    if method in ("int4_tw", "int4_cw"):
        nq = L // M.GROUP * M.GROUP
        for k, v in zip(K, V):
            out.append((M.pack(k[:, :, :nq], 4, method == "int4_cw"), M.pack(v[:, :, :nq], 4, False), k[:, :, nq:].clone(), v[:, :, nq:].clone()))
    else:
        low = [torch.ones(L, dtype=torch.bool, device=K[0].device) for _ in idx]
        for m, i in zip(low, idx):
            m[i] = False
        low = [m.nonzero().flatten() for m in low]
        gather = lambda x, ix: torch.cat([x[b:b + 1].index_select(2, ix[b]) for b in range(x.shape[0])])
        for k, v in zip(K, V):
            out.append((M.pack(gather(k, low), 2, True), M.pack(gather(v, low), 2, False), gather(k, idx), gather(v, idx)))
        return {"layers": out, "low": low, "idx": idx, "shape": K[0].shape}
    return {"layers": out}


def decode_cache(method, z):
    if method == "fp16":
        return z["raw"]
    K, V = [], []
    for pk, pv, k16, v16 in z["layers"]:
        if method in ("int4_tw", "int4_cw"):
            K.append(torch.cat([M.unpack(pk), k16], 2)); V.append(torch.cat([M.unpack(pv), v16], 2))
            continue
        for store, packed, full in ((K, pk, k16), (V, pv, v16)):
            x = torch.empty(z["shape"], dtype=full.dtype, device=full.device)
            low = M.unpack(packed)
            for b in range(x.shape[0]):
                x[b].index_copy_(1, z["low"][b], low[b]); x[b].index_copy_(1, z["idx"][b], full[b])
            store.append(x)
    return K, V


def nbytes(method, z):
    if method == "fp16":
        return sum(2 * (k.numel() + v.numel()) for k, v in zip(*z["raw"]))
    total = sum(M.packed_nbytes(a) + M.packed_nbytes(b) + 2 * (c.numel() + d.numel()) for a, b, c, d in z["layers"])
    return total + (2 * sum(len(i) for i in z["idx"]) if method == "hybrid" else 0)


@torch.no_grad()
def step(model, K, V, token, L):
    B = K[0].shape[0]
    return model(input_ids=torch.full((B, 1), token, device=model.device), past_key_values=make_cache(K, V), use_cache=True,
                 position_ids=torch.full((B, 1), L, device=model.device), cache_position=torch.tensor([L], device=model.device)).logits


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--out", default="results/task2/kv")
    a = ap.parse_args()
    smoke = a.mode == "smoke"
    model, tok = load(smoke)
    cfg = model.config
    nd = cfg.num_hidden_layers * cfg.num_key_value_heads * (cfg.hidden_size // cfg.num_attention_heads)
    env.capture(f"task2_kvbench_{a.mode}")
    reps, warmup = (2, 1) if smoke else (10, 3)
    rows = []
    for target in (2048,) if smoke else (2048, 4096):
        group = sorted((c for c in cases() if c["target_tokens"] == target), key=lambda c: c["id"])[:2 if smoke else 8]
        enc = [encode(tok, c, smoke) for c in group]
        L = min(b for _, b, _ in enc)                 # matched shape: truncate every context to the shortest
        caches, scores = [], []
        for ids, boundary, _ in enc:
            K, V = prefill(model, ids[:L])
            scores.append(score_context(model, K, V, ids[boundary:]))
            caches.append(([k.cpu() for k in K], [v.cpu() for v in V]))
        for batch in (1, 2) if smoke else (1, 8):
            K = [torch.cat([caches[b][0][i] for b in range(batch)]).to(model.device) for i in range(cfg.num_hidden_layers)]
            V = [torch.cat([caches[b][1][i] for b in range(batch)]).to(model.device) for i in range(cfg.num_hidden_layers)]
            n16 = M.hybrid_n16(L, nd, M.budget_int4(L, nd))
            idx = [M.question_aware(scores[b], n16).to(model.device) for b in range(batch)]
            for method in ("fp16", "int4_tw", "int4_cw", "hybrid"):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                z = encode_cache(method, K, V, idx)
                row = {"method": method, "batch": batch, "target_tokens": target, "L": L, "serialized_bytes": nbytes(method, z),
                       "formula_bytes_per_sequence": {"fp16": 4 * nd * L, "int4_tw": M.budget_int4(L, nd), "int4_cw": M.budget_int4(L, nd),
                                                      "hybrid": M.hybrid_bytes(n16, L, nd)}[method]}
                row["pack_ms"] = time_fn(lambda: encode_cache(method, K, V, idx), warmup, reps)
                row["unpack_ms"] = time_fn(lambda: decode_cache(method, z), warmup, reps)
                row["decode_step_ms"] = time_fn(lambda: step(model, *decode_cache(method, z), 100, L), warmup, reps)
                row["peak_allocated"] = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
                rows.append(row)
                print("bench", method, batch, target, flush=True)
            del K, V
    write_json(pathlib.Path(a.out) / "bench.json", {"reps": reps, "warmup": warmup, "rows": rows})


if __name__ == "__main__":
    main()

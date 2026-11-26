"""C10-C12: output/gradient fidelity, latency and peak memory of every operator, by dtype and length."""
import argparse
import functools

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

from common import env
from common.io import write_json
from common.timing import time_fn
from task2 import attention as A

B, H, D, SEED = 2, 4, 64, 6304
BACKENDS = {"sdpa_flash": SDPBackend.FLASH_ATTENTION, "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION,
            "sdpa_math": SDPBackend.MATH}


def operators(tiles=(64, 128, 256)):
    ops = {"dense": A.dense}
    ops.update({f"tiled_{t}": functools.partial(A.tiled, tile=t) for t in tiles})
    ops["sdpa_default"] = A.sdpa
    for name, backend in BACKENDS.items():
        def forced(q, k, v, key_mask=None, backend=backend):
            with sdpa_kernel(backend):
                return A.sdpa(q, k, v, key_mask)
        ops[name] = forced
    return ops


def inputs(L, dtype, device, scale=1.0):
    g = torch.Generator().manual_seed(SEED + L)
    q, k, v = (torch.randn(B, H, L, D, generator=g).to(device, dtype) for _ in range(3))
    return q * scale, k * scale, v


def upstream(L, device):
    return torch.randn(B, H, L, D, generator=torch.Generator().manual_seed(SEED - 1)).to(device)


def run_grad(op, q, k, v, G):
    leaves = [t.detach().requires_grad_(True) for t in (q, k, v)]
    out = op(*leaves)
    out.backward(G.to(out.dtype))
    return out.detach(), [t.grad for t in leaves]


def err(x, ref):
    d = x.float() - ref.float()
    return {"max_abs": d.abs().max().item(), "rel_fro": (d.norm() / ref.float().norm()).item()}


def peak(fn, device):
    if device != "cuda":
        fn(); return {}
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn(); torch.cuda.synchronize()
    return {"peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved(),
            "extra_allocated": torch.cuda.max_memory_allocated() - base}


def attempt(fn):
    """Run fn; an out-of-memory or unsupported-backend error becomes a recorded status, never a silent gap."""
    try:
        return {"status": "ok", **fn()}
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        return {"status": "oom", "error": str(e).split("\n")[0][:200]}
    except RuntimeError as e:
        return {"status": "unsupported", "error": str(e).split("\n")[0][:200]}


def dispatched(q, k, v):
    """Kernel name the default SDPA dispatch actually runs."""
    with profile(activities=[ProfilerActivity.CPU]) as p:
        with torch.no_grad():
            A.sdpa(q, k, v)
    return sorted({e.key for e in p.key_averages() if "scaled_dot_product" in e.key and e.key != "aten::scaled_dot_product_attention"})


def measure(op, q, k, v, G, ref, device, reps, warmup):
    def go():
        with torch.no_grad():
            out = op(q, k, v)
        row = {"forward_peak": peak(lambda: torch.no_grad()(op)(q, k, v), device)}
        with torch.no_grad():
            row["forward_ms"] = time_fn(lambda: op(q, k, v), warmup, reps)
        row["fwdbwd_peak"] = peak(lambda: run_grad(op, q, k, v, G), device)
        row["fwdbwd_ms"] = time_fn(lambda: run_grad(op, q, k, v, G), warmup, reps)
        if ref is not None:
            _, grads = run_grad(op, q, k, v, G)
            row["output_error"] = err(out, ref[0])
            row["grad_error"] = {n: err(g, r) for n, g, r in zip("QKV", grads, ref[1])}
        row["finite"] = bool(torch.isfinite(out).all())
        return row
    return attempt(go)


def checks(device, dtype):
    """Causality (perturb the future), an all-masked query row, and extreme scores."""
    L, cut = 256, 100
    q, k, v = inputs(L, dtype, device)
    k2, v2 = k.clone(), v.clone()
    k2[..., cut + 1:, :] += 5.0; v2[..., cut + 1:, :] -= 5.0
    key_mask = torch.ones(1, 1, 1, L, dtype=torch.bool, device=device)
    key_mask[..., :3] = False                       # query rows 0..2 then have no legal key
    xq, xk, xv = inputs(L, dtype, device, scale=100.0 if dtype == torch.float16 else 100.0)
    ref_extreme = A.dense(xq.float(), xk.float(), xv.float())
    out = {}
    for name, op in operators((64,)).items():
        def go(op=op):
            with torch.no_grad():
                a, b = op(q, k, v), op(q, k2, v2)
                masked = op(q, k, v, key_mask=key_mask) if name in ("dense", "tiled_64", "sdpa_default") else None
                extreme = op(xq, xk, xv)
            r = {"causal_max_diff_before_cut": (a[..., :cut + 1, :] - b[..., :cut + 1, :]).float().abs().max().item(),
                 "extreme_finite": bool(torch.isfinite(extreme).all()), "extreme_error": err(extreme, ref_extreme)}
            if masked is not None:
                row = masked[..., 0, :]
                r["all_masked_row"] = "nan" if torch.isnan(row).all() else ("zero" if (row == 0).all() else "finite")
            return r
        out[name] = attempt(go)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--out", default="results/task2/attn")
    a = ap.parse_args()
    smoke = a.mode == "smoke"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lengths = [64, 256] if smoke else [256, 512, 1024, 2048, 4096, 8192]
    dtypes = [torch.float32] if device == "cpu" else [torch.float32, torch.float16]
    reps, warmup = (2, 1) if smoke else (10, 3)
    res = {"shape": {"B": B, "H": H, "d": D}, "reps": reps, "warmup": warmup, "cells": [], "checks": {}, "dispatch": {}}
    env.capture(f"task2_attn_{a.mode}")
    for dtype in dtypes:
        tag = str(dtype).split(".")[-1]
        res["checks"][tag] = checks(device, dtype)
    for L in lengths:
        G = upstream(L, device)
        q32, k32, v32 = inputs(L, torch.float32, device)
        ref = attempt(lambda: {"ref": run_grad(A.dense, q32, k32, v32, G)})
        ref = ref.get("ref")
        for dtype in dtypes:
            tag = str(dtype).split(".")[-1]
            q, k, v = inputs(L, dtype, device)
            if device == "cuda":
                res["dispatch"][f"{tag}_{L}"] = dispatched(q, k, v)
            for name, op in operators().items():
                row = {"op": name, "dtype": tag, "L": L, **measure(op, q, k, v, G, ref, device, reps, warmup)}
                res["cells"].append(row)
                print(name, tag, L, row["status"], flush=True)
                write_json(f"{a.out}/bench.json", res)
        del ref
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

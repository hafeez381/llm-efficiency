"""Latency and memory of the dense FP16 execution (D8, S5): prefill 512/2048, 64-token decode after 512."""
import torch
from common.timing import time_fn

def measure(model, warmup=3, reps=10, seed=6304):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1000, 100_000, (1, 2048), generator=g).to(model.device)
    out = {"unit": "ms", "warmup": warmup, "reps": reps, "batch": 1, "execution": "dense FP16 (no sparse or low-bit kernel)"}
    with torch.no_grad():
        for L in (512, 2048):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            out[f"prefill_{L}_ms"] = time_fn(lambda: model(input_ids=ids[:, :L], use_cache=False), warmup, reps)
            out[f"prefill_{L}_peak_alloc_bytes"] = torch.cuda.max_memory_allocated()

        def decode():
            o = model(input_ids=ids[:, :512], use_cache=True)
            pkv, tok = o.past_key_values, o.logits[:, -1:].argmax(-1)
            torch.cuda.synchronize()
            import time; t0 = time.perf_counter()
            for _ in range(64):
                o = model(input_ids=tok, past_key_values=pkv, use_cache=True)
                pkv, tok = o.past_key_values, o.logits[:, -1:].argmax(-1)
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1e3
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        for _ in range(warmup): decode()
        out["decode_64_ms"] = [decode() for _ in range(reps)]
        out["decode_peak_alloc_bytes"] = torch.cuda.max_memory_allocated()
    return out

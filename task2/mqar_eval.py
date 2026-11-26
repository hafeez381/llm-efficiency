"""Final-test evaluation of every checkpoint, test-time mask control, and the theory/inference sweep (C17).
Runs only after the B3 config is committed (assert_heldout_final_only)."""
import argparse
import pathlib

import torch

from common import env
from common.guards import check
from common.io import read_json, write_json
from common.timing import time_fn
from task2.mqar_data import frozen
from task2.mqar_model import ATTN, D, DH, H, WINDOW, Model, build_mask
from task2.mqar_train import accuracy

BINS = ((0, 32), (32, 64), (64, 128), (128, 256))
CONTROL = ("dense_K4_mixed", "dense_K8_mixed", "dense_K16_mixed", "dense_K16_near")


def cell_stats(correct, data):
    d = data["distances"]
    out = {"acc": correct.float().mean().item(), "n": correct.numel()}
    out["bins"] = {f"{lo}-{hi}": [int(correct[(d >= lo) & (d < hi)].sum()), int(((d >= lo) & (d < hi)).sum())] for lo, hi in BINS}
    align = (data["query_positions"] - data["source_positions"] - 1) % 4    # layer 2 must reach offset q - s - 1
    far = d >= 128
    out["far_by_alignment"] = {r: [int(correct[far & (align == r)].sum()), int((far & (align == r)).sum())] for r in range(4)}
    return out


def evaluate_all(out, device):
    test = frozen("test")
    res = {}
    for ck in sorted((pathlib.Path(out) / "checkpoints").glob("*.pt")):
        name = ck.stem
        attn, K = name.split("_")[0], int(name.split("_")[1][1:])
        model = Model(attn).to(device).eval()
        model.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
        kinds = [None] + (["window"] if name.rsplit("_", 1)[0] in CONTROL else [])
        for kind in kinds:
            cells = {}
            for (k, g), data in test.items():
                correct, ce = accuracy(model, data, device, kind)
                cells[f"K{k}_{g}"] = {**cell_stats(correct, data), "ce": ce}
            res[name + ("" if kind is None else "__testmask")] = {"trained_K": K, "cells": cells}
        print("tested", name, flush=True)
    write_json(pathlib.Path(out) / "test_results.json", res)


def accessible(device):
    """Mean number of key/value positions one head can attend to at a query, per distance bin (from the masks)."""
    test = frozen("test")
    out = {}
    for kind in ("dense", "window", "dilated"):
        m = build_mask(kind, 256, "cpu")
        per_pos = m.sum(-1).float().mean(0)                          # (T,) averaged over the 4 heads
        out[kind] = {"pairs_per_head": m.sum((-1, -2)).tolist(),
                     "per_query_by_bin": {f"{lo}-{hi}": 0.0 for lo, hi in BINS}}
        q = torch.cat([d["query_positions"].flatten() for d in test.values()])
        dist = torch.cat([d["distances"].flatten() for d in test.values()])
        for lo, hi in BINS:
            sel = (dist >= lo) & (dist < hi)
            out[kind]["per_query_by_bin"][f"{lo}-{hi}"] = per_pos[q[sel]].mean().item()
    return out


def sweep(device, smoke=False):
    """Forward-only operator cost with fixed random embeddings at matched B, H, d (no learning involved)."""
    from task2.mqar_model import Attention
    B = 8
    rows = []
    for T in (256, 1024) if smoke else (256, 1024, 4096, 8192):
        g = torch.Generator().manual_seed(6304)
        x = torch.randn(B, T, D, generator=g).to(device)
        for kind in ATTN:
            torch.manual_seed(6304)
            layer = Attention(kind).to(device).eval()
            row = {"op": kind, "T": T, "materialises": {"dense": "dense boolean T x T mask", "window": "dense boolean T x T mask",
                                                        "dilated": "dense boolean 4 x T x T mask", "linear": "prefix tensor B x H x T x 32 x 32",
                                                        "delta": "state only, Python-level recurrence (TorchScript)"}[kind]}
            try:
                with torch.no_grad():
                    if device == "cuda":
                        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                        base = torch.cuda.memory_allocated()
                    layer(x)
                    if device == "cuda":
                        torch.cuda.synchronize()
                        row["extra_peak_bytes"] = torch.cuda.max_memory_allocated() - base
                    row["ms"] = time_fn(lambda: layer(x), 1 if smoke else 3, 2 if smoke else 10)
                row["status"] = "ok"
            except torch.cuda.OutOfMemoryError as e:
                row["status"] = "oom"; row["error"] = str(e).split("\n")[0][:200]
                torch.cuda.empty_cache()
            rows.append(row)
            print("sweep", kind, T, row["status"], flush=True)
    return {"B": B, "H": H, "d": DH, "window": WINDOW, "rows": rows}


def state_table():
    """Theoretical per-head, per-layer persistent state at T = 256 and attention pairs per head."""
    return {"pairs_per_head": {"dense": 256 * 257 // 2, "window": 2080 + 64 * 192, "dilated_head": sum(i // 4 + 1 for i in range(256))},
            "state_elements_per_head": {"kv_cache_dense_T256": 2 * DH * 256, "window_W64": 2 * DH * WINDOW,
                                        "linear": DH * DH + DH, "delta": (DH + 1) * DH}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["test", "sweep"], required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--out", default="results/task2/mqar")
    ap.add_argument("--config", default="task2/configs/b3_intervention.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env.capture(f"task2_mqar_{a.what}_{a.mode}")
    if a.what == "sweep":
        write_json(pathlib.Path(a.out) / "sweep.json", {**sweep(device, a.mode == "smoke"), **state_table()})
        return
    check(a.mode == "smoke" or pathlib.Path(a.config).is_file(),
          "assert_heldout_final_only: commit the B3 config before the test file is read")
    evaluate_all(a.out, device)
    write_json(pathlib.Path(a.out) / "accessible.json", accessible(device))


if __name__ == "__main__":
    main()

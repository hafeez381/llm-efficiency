"""C13-C16 training with the fixed protocol. One file per run; finished runs are skipped on restart."""
import argparse
import math
import pathlib
import time

import torch
import torch.nn.functional as F

from common import env
from common.io import read_json, write_json
from task2.mqar_data import frozen, train_batch
from task2.mqar_model import Model

UPDATES, WARMUP, PEAK_LR, FLOOR, CKPTS = 4500, 200, 8e-4, 0.15, (500, 1000, 1500, 2000, 3000, 4500)
SEEDS = (6304, 6305, 6306)
B1 = [("dense", K, "mixed") for K in (4, 8, 16)] + [("dense", 16, "near")] + \
     [("window", K, "near") for K in (4, 8, 16)] + [("window", 16, "mixed")]
B2 = [("linear", K, "mixed") for K in (4, 8, 16)] + [("dilated", 4, "mixed"), ("dilated", 16, "mixed")]


def lr_at(u, total=UPDATES, warmup=WARMUP):
    """Linear warmup over `warmup` updates, then linear decay to 15% of peak at the last update."""
    if u < warmup:
        return PEAK_LR * (u + 1) / warmup
    return PEAK_LR * (1 - (1 - FLOOR) * (u - warmup) / max(1, total - 1 - warmup))


def run_name(attn, K, regime, seed):
    return f"{attn}_K{K}_{regime}_s{seed}"


@torch.no_grad()
def accuracy(model, data, device, kind=None, bs=256):
    """Per-query correctness (N, K) and mean query cross-entropy."""
    correct, ce = [], 0.0
    for i in range(0, len(data["tokens"]), bs):
        tok = data["tokens"][i:i + bs].to(device)
        qpos = data["query_positions"][i:i + bs].to(device)
        ans = data["answer_ids"][i:i + bs].to(device)
        logits = model(tok, kind)[torch.arange(len(tok), device=device)[:, None], qpos].float()
        ce += F.cross_entropy(logits.flatten(0, 1), ans.flatten(), reduction="sum").item()
        correct.append((logits.argmax(-1) == ans).cpu())
    c = torch.cat(correct)
    return c, ce / c.numel()


def train(attn, K, regime, seed, out, device, updates=UPDATES, width_check=False):
    name = run_name(attn, K, regime, seed)
    log_path = pathlib.Path(out) / "runs" / f"{name}.json"
    if log_path.exists():
        return read_json(log_path)
    torch.manual_seed(seed)
    model = Model(attn).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    warmup = min(WARMUP, max(1, updates // 10))
    ckpts = [c for c in CKPTS if c < updates] + [updates]
    dev = frozen("development")
    log = {"name": name, "attn": attn, "K": K, "regime": regime, "seed": seed, "updates": updates,
           "params": sum(p.numel() for p in model.parameters()), "loss": [], "dev": {}}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_data = t_step = 0.0
    t0 = time.time()
    for u in range(updates):
        a = time.time()
        b = train_batch(seed, K, regime, u)
        tok, qpos, ans = (b[x].to(device) for x in ("tokens", "query_positions", "answer_ids"))
        t_data += time.time() - a
        a = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(u, updates, warmup)
        logits = model(tok)[torch.arange(len(tok), device=device)[:, None], qpos]
        loss = F.cross_entropy(logits.flatten(0, 1), ans.flatten())      # query positions only
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        log["loss"].append(loss.detach())
        t_step += time.time() - a
        if u + 1 in ckpts:
            model.eval()
            log["dev"][u + 1] = {f"K{k}_{g}": accuracy(model, d, device)[0].float().mean().item() for (k, g), d in dev.items()}
            model.train()
            print(name, u + 1, round(float(loss.detach()), 3), "dev own", round(log["dev"][u + 1][f"K{K}_{regime}"], 3), flush=True)
    log["loss"] = torch.stack(log["loss"]).cpu().tolist()
    assert all(math.isfinite(x) for x in log["loss"]), f"non-finite loss in {name}"
    log.update(seconds=time.time() - t0, data_seconds=t_data, step_seconds=t_step,
               peak_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else None)
    ck = pathlib.Path(out) / "checkpoints" / f"{name}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck)
    write_json(log_path, log)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["b1b2", "b3"], required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--out", default="results/task2/mqar")
    ap.add_argument("--config", default="task2/configs/b3_intervention.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env.capture(f"task2_mqar_{a.group}_{a.mode}")
    if a.group == "b1b2":
        runs = [(x, K, g) for x, K, g in B1 + B2]
    else:
        cfg = read_json(a.config)
        runs = [(cfg["attn"], cfg["K"], cfg["regime"])]
    seeds = SEEDS
    updates = UPDATES
    if a.mode == "smoke":
        runs, seeds, updates = runs[:1] + runs[-1:], SEEDS[:1], 30
    for attn, K, regime in runs:
        for seed in seeds:
            train(attn, K, regime, seed, a.out, device, updates)
    print("training done", flush=True)


if __name__ == "__main__":
    main()

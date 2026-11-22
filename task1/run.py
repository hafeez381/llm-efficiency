"""Task 1 runner.

Stage A: FP16 baseline, calibration statistics, P1 and P2 at 25/50/75%, Q1 and AWQ-style Q2 at 8/4/3 bits,
then everything that chooses an allocation from calibration and development data only: the P3 dev grid
(D1, D2) and the Q3 probes and knapsack (D3, D4). It writes allocations.json and stops.
Stage B (run only after allocations.json is committed): P3 at 50/75%, Q3 at the INT4/INT3 budgets, 2:4.

usage: python -m task1.run --stage A|B --mode smoke|full --out results/task1
Every condition is skipped if its result file exists, so a stopped run resumes.
"""
import argparse, math, pathlib, time
import torch
from common import env
from common.guards import assert_same, check
from common.io import read_json, write_json
from task1 import awq, calib, data, evaluate, owl, prune, quant, resources
from task1.mixed import dp_allocate
from task1.model_io import N_ELIGIBLE, N_UNIQUE, Snapshot, counts, eligible, load, other_bytes, sparse_bytes

FULL_HS = {"fp16", "P1_s50", "P2_s50", "P3_s50", "Q1_b4", "Q2_b4", "Q3_int4", "Q1_b3", "Q2_b3", "Q3_int3"}


class Ctx:
    def __init__(self, mode, out):
        self.mode, self.out = mode, pathlib.Path(out)
        smoke = mode == "smoke"
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float32 if dev == "cpu" else torch.float16
        self.model, self.tok = load(dev, "Qwen/Qwen2.5-0.5B" if smoke else "Qwen/Qwen2.5-1.5B", self.dtype)
        c = counts(self.model)
        if not smoke:
            assert_same("eligible weights", c["eligible"], N_ELIGIBLE)
            assert_same("unique parameters (tied once)", c["unique"], N_UNIQUE)
        self.counts = c
        self.snap = Snapshot(self.model)
        cut = (lambda s: [x[:64] for x in s[:4]]) if smoke else (lambda s: s)
        self.calib, self.dev = cut(data.calibration()), cut(data.development())
        self.windows = {k: (data.windows(k)[:6] if smoke else data.windows(k)) for k in ("wikitext2", "c4val")}
        self.hs = data.hellaswag(8 if smoke else 2000)
        self.hs_diag = self.hs[:4] if smoke else self.hs[:512]
        self.calib_sha = data.calib_sha()
        self.bytes_other = other_bytes(self.model)
        self.cuda = dev == "cuda"

    def path(self, *p):
        q = self.out.joinpath(*p); q.parent.mkdir(parents=True, exist_ok=True); return q


def fresh(ctx):
    ctx.snap.restore(ctx.model)
    ctx.snap.assert_fresh(ctx.model)


def run_condition(ctx, name, build, meta):
    """build(model) mutates the model into the compressed condition and returns effective weights
    {(block, name): W_hat} in the original input space, plus a dict of byte/size accounting."""
    f = ctx.path("conditions", f"{name}.json")
    if f.exists():
        print("skip", name, flush=True); return read_json(f)
    print("condition", name, flush=True)
    fresh(ctx)
    t0 = time.time(); eff, acct = build(ctx.model); t_compress = time.time() - t0
    fresh(ctx)
    err = calib.layer_error(ctx.model, ctx.calib, eff)
    del eff
    fresh(ctx); build(ctx.model)
    zeros = sum(int((m.weight == 0).sum()) for _, _, m in eligible(ctx.model))
    res = {"name": name, **meta, "calib_sha": ctx.calib_sha, "compress_seconds": t_compress, **acct,
           "eligible_zeros": zeros, "achieved_sparsity": zeros / ctx.counts["eligible"],
           "layer_error_weighted_rel": err["weighted_rel"]}
    pe = {"layer_error": err["per_projection"]}
    for suite, rows in ctx.windows.items():
        r = evaluate.ppl(ctx.model, rows)
        res[suite] = {k: r[k] for k in ("N", "mean_nll", "ppl")}; pe[suite] = r["per_window"]
    hs = ctx.hs if name in FULL_HS else ctx.hs_diag
    r = evaluate.hellaswag(ctx.model, ctx.tok, hs)
    res["hellaswag"] = {k: r[k] for k in ("n", "acc", "acc_norm")}; pe["hellaswag"] = r["per_example"]
    if name not in FULL_HS:   # the 512-ID diagnostic subset is what every condition shares
        res["hellaswag_diag"] = res["hellaswag"]
    else:
        d = [x for x in r["per_example"] if x["order"] < len(ctx.hs_diag)]
        res["hellaswag_diag"] = {"n": len(d), "acc": sum(x["pred"] == x["label"] for x in d) / len(d),
                                 "acc_norm": sum(x["pred_norm"] == x["label"] for x in d) / len(d)}
    if ctx.cuda:
        res["resources"] = resources.measure(ctx.model)
    res["created_unix"] = time.time()
    write_json(ctx.path("per_example", f"{name}.json"), pe)
    write_json(f, res)
    fresh(ctx)
    return res


# ---------- builders ----------

def dense_bytes(model):
    return {"fp16_bytes": 2 * counts(model)["unique"]}


def build_prune(ctx, method, s=None, zeros_per_proj=None, two_four=False):
    norms = ctx.norms

    @torch.no_grad()
    def build(model):
        eff, sb = {}, 0
        for i, n, m in eligible(model):
            W = m.weight
            sc = prune.scores(W, None if method == "magnitude" else norms[(i, n)]["norm"])
            if two_four:
                keep = prune.mask_2of4(sc)
            else:
                z = zeros_per_proj[f"{i}.{n}"] if zeros_per_proj else round(s * W.numel())
                if not zeros_per_proj:
                    check(s * W.shape[1] == int(s * W.shape[1]), "s*d_in must be an integer")
                keep = prune.row_mask(sc, z)
            W.mul_(keep)
            eff[(i, n)] = W.clone()
            sb += sparse_bytes(W.shape, int(keep.sum()))
        return eff, {"sparse16_bytes": sb + ctx.bytes_other, **dense_bytes(model)}
    return build


def build_q1(ctx, b):
    @torch.no_grad()
    def build(model):
        eff, pb = {}, 0
        for i, n, m in eligible(model):
            q, s, z = quant.quantize(m.weight, b)
            pb += quant.packed_bytes(m.weight.shape, b)
            m.weight.copy_(quant.dequant(q, s, z)); eff[(i, n)] = m.weight.clone()
        return eff, {"packed_eligible_bytes": pb, "packed_total_bytes": pb + ctx.bytes_other, **dense_bytes(model)}
    return build


def build_awq(ctx, bits_per_block, scales_all):
    @torch.no_grad()
    def build(model):
        scales = {li: scales_all[b][li] for li, b in enumerate(bits_per_block)}
        eff = awq.apply(model, scales, bits_per_block)
        pb = sum(quant.packed_bytes(m.weight.shape, bits_per_block[i]) for i, n, m in eligible(model))
        ob = awq.o_scale_bytes(model)
        return eff, {"packed_eligible_bytes": pb, "o_proj_scale_bytes": ob, "packed_total_bytes": pb + ob + ctx.bytes_other,
                     "bits_per_block": list(bits_per_block), **dense_bytes(model)}
    return build


# ---------- stage A helpers ----------

def calibration_stats(ctx):
    f = ctx.path("calib_stats.pt")
    if f.exists():
        ctx.norms = torch.load(f); return
    fresh(ctx); t0 = time.time()
    st = calib.input_stats(ctx.model, ctx.calib)
    ctx.norms = st
    torch.save(st, f)
    write_json(ctx.path("calib_stats_meta.json"), {"seconds": time.time() - t0, "calib_sha": ctx.calib_sha,
                                                    "tokens": next(iter(st.values()))["tokens"]})


@torch.no_grad()
def rq11_stats(ctx):
    """Magnitude vs activation vs removal impact, per projection (RQ 1.1). Sparsity-specific parts
    (mask overlap, pruned share on outlier channels) for s in 25/50/75%."""
    f = ctx.path("rq11_stats.json")
    if f.exists(): return
    fresh(ctx)
    g = torch.Generator(device=ctx.model.device).manual_seed(6304)
    out = {}
    for i, n, m in eligible(ctx.model):
        W = m.weight; x = ctx.norms[(i, n)]["norm"].to(W.device)
        mag, wan = prune.scores(W), prune.scores(W, x)
        idx = torch.randint(0, W.numel(), (min(200_000, W.numel()),), device=W.device, generator=g)
        a, b = mag.reshape(-1)[idx], wan.reshape(-1)[idx]
        ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
        rho = torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()
        top = x >= torch.quantile(x.float(), 0.99)
        q = torch.quantile(wan.reshape(-1)[idx], torch.tensor([.01, .05, .25, .5, .75, .95, .99, .999], device=W.device)).tolist()
        mean = wan.mean().item()
        row = {"spearman_mag_wanda": rho, "act_norm_max_over_median": (x.max() / x.median()).item(),
               "wanda_quantiles": q, "wanda_mean": mean,
               "frac_above_M_mean": {M: (wan > M * mean).float().mean().item() for M in (3, 5, 7, 10)}}
        for s in (0.25, 0.5, 0.75):
            z = round(s * W.numel())
            pm, pw = ~prune.row_mask(mag, z), ~prune.row_mask(wan, z)
            inter = (pm & pw).sum().item(); union = (pm | pw).sum().item()
            row[f"s{int(s*100)}"] = {"jaccard_pruned": inter / union,
                                    "mag_pruned_on_top1pct_channels": pm[:, top].sum().item() / z,
                                    "wanda_pruned_on_top1pct_channels": pw[:, top].sum().item() / z}
        out[f"{i}.{n}"] = row
    write_json(f, out)


def awq_scales(ctx, bits=(2, 3, 4, 8)):
    f = ctx.path("awq_scales.pt")
    if f.exists(): return torch.load(f)
    fresh(ctx); t0 = time.time()
    res = {b: {} for b in bits}; alphas = {b: {} for b in bits}
    for li in range(len(ctx.model.model.layers)):
        X = awq.capture_block_inputs(ctx.model, ctx.calib, li)
        r = awq.search_block(ctx.model, X, li, bits)
        del X
        for b in bits:
            res[b][li] = {g: {"scale": v["scale"], "alpha": v["alpha"]} for g, v in r[b].items()}
            alphas[b][li] = {g: v["alpha"] for g, v in r[b].items()}
        print("awq block", li, flush=True)
    torch.save(res, f)
    write_json(ctx.path("awq_search.json"), {"seconds": time.time() - t0, "alpha_grid": awq.ALPHAS, "alphas": alphas,
                                             "calib_sha": ctx.calib_sha})
    return res


@torch.no_grad()
def awq_rescale_check(ctx, scales_all):
    """D6 gate. The spec asks that the full-precision rescaling preserve outputs before rounding, so the
    model is cast to FP32 for this check. FP16 storage of the folded weights is recorded alongside, since
    re-rounding every scaled weight and norm to FP16 adds its own small logit shift."""
    f = ctx.path("awq_rescale_check.json")
    if f.exists(): return
    L = len(ctx.model.model.layers)
    ids = torch.tensor(ctx.calib[:4], device=ctx.model.device)
    out = {"sequences": 4, "tokens_per_sequence": len(ctx.calib[0])}
    for tag, dtype in (("fp32", torch.float32), ("fp16", ctx.model.dtype)):
        fresh(ctx)
        ctx.model.to(dtype)
        ref = ctx.model(input_ids=ids).logits.float()
        awq.apply(ctx.model, {li: scales_all[4][li] for li in range(L)}, [None] * L)
        got = ctx.model(input_ids=ids).logits.float()
        out[tag] = {"max_abs_logit_diff": (got - ref).abs().max().item(),
                    "argmax_agreement": (got.argmax(-1) == ref.argmax(-1)).float().mean().item()}
        del ref, got
        ctx.model.to(ctx.dtype)
    out["tolerance_fp32"] = 1e-3
    write_json(f, out)
    fresh(ctx)
    check(out["fp32"]["max_abs_logit_diff"] <= 1e-3, f"AWQ rescaling changed FP32 outputs before rounding: {out['fp32']}")


def p2_zero_count(ctx, s):
    return sum(round(s * m.weight.numel()) for _, _, m in eligible(ctx.model))


def p3_dev_grid(ctx, sparsities):
    f = ctx.path("owl_dev_grid.json")
    if f.exists(): return read_json(f)
    fresh(ctx); t0 = time.time()
    lods = owl.lod(ctx.model, {k: v["norm"] for k, v in ctx.norms.items()})
    sizes = {f"{i}.{n}": m.weight.numel() for i, n, m in eligible(ctx.model)}
    out = {"lod": {str(M): v for M, v in lods.items()}, "fp16_dev_nll": evaluate.calib_nll(ctx.model, ctx.dev), "grid": []}
    for S in sparsities:
        Z = p2_zero_count(ctx, S)
        build_prune(ctx, "wanda", S)(ctx.model)
        out[f"P2_s{int(S*100)}_dev_nll"] = evaluate.calib_nll(ctx.model, ctx.dev); fresh(ctx)
        for M in (5, 7):
            for lam in (0.04, 0.08, 0.12):
                s_l = owl.allocate(lods[M], S, lam)
                keys = list(sizes)
                zp = prune.allocate_zeros([s_l[int(k.split('.')[0])] * sizes[k] for k in keys], Z)
                zpp = dict(zip(keys, zp))
                build_prune(ctx, "wanda", zeros_per_proj=zpp)(ctx.model)
                nll = evaluate.calib_nll(ctx.model, ctx.dev); fresh(ctx)
                out["grid"].append({"S": S, "M": M, "lambda": lam, "s_l": s_l, "dev_nll": nll, "zeros": sum(zp),
                                    "zeros_per_proj": zpp})
                print("P3 dev", S, M, lam, nll, flush=True)
    out["seconds"] = time.time() - t0
    write_json(f, out)
    return out


@torch.no_grad()
def q3_probes(ctx, scales_all, bits=(2, 3, 4, 8)):
    f = ctx.path("q3_probes.json")
    if f.exists(): return read_json(f)
    fresh(ctx); t0 = time.time()
    L = len(ctx.model.model.layers)
    blocks = range(L)
    base = evaluate.calib_nll(ctx.model, ctx.calib)
    delta = {}
    for li in blocks:
        delta[li] = {}
        for b in bits:
            awq.apply(ctx.model, {li: scales_all[b][li]}, {li: b}, blocks={li})
            delta[li][b] = evaluate.calib_nll(ctx.model, ctx.calib) - base
            fresh(ctx)
        print("probe block", li, delta[li], flush=True)
    out = {"fp16_calib_nll": base, "delta": {str(k): {str(b): v for b, v in d.items()} for k, d in delta.items()},
           "seconds": time.time() - t0, "calib_sha": ctx.calib_sha}
    write_json(f, out)
    return out


def q3_allocate(ctx, probes, scales_all, budgets):
    L = len(ctx.model.model.layers)
    delta = [{int(b): v for b, v in probes["delta"][str(l)].items()} for l in range(L)]
    shapes = {}
    for i, n, m in eligible(ctx.model):
        shapes.setdefault(i, []).append(tuple(m.weight.shape))
    block_bytes = [{b: sum(quant.packed_bytes(s, b) for s in shapes[l]) for b in (2, 3, 4, 8)} for l in range(L)]
    fixed = ctx.bytes_other + awq.o_scale_bytes(ctx.model)
    out = {}
    for name, B in budgets.items():
        b_uni = {"int4": 4, "int3": 3}[name]
        fresh(ctx); build_awq(ctx, [b_uni] * L, scales_all)(ctx.model)
        q2_dev = evaluate.calib_nll(ctx.model, ctx.dev)
        choice, pred, total = dp_allocate(delta, block_bytes, B, fixed)
        fresh(ctx)
        build_awq(ctx, choice, scales_all)(ctx.model)
        dev_nll = evaluate.calib_nll(ctx.model, ctx.dev)
        cal_nll = evaluate.calib_nll(ctx.model, ctx.calib)
        fresh(ctx)
        out[name] = {"budget_bytes": B, "bits_per_block": choice, "predicted_delta_sum": pred, "packed_total_bytes": total,
                     "dev_nll": dev_nll, "Q2_uniform_dev_nll": q2_dev, "calib_nll_measured": cal_nll,
                     "calib_nll_predicted": probes["fp16_calib_nll"] + pred}
    return out


def stage_a(ctx):
    run_condition(ctx, "fp16", lambda m: ({(i, n): mod.weight.clone() for i, n, mod in eligible(m)},
                                          {"fp16_bytes": 2 * ctx.counts["unique"]}), {"family": "baseline"})
    calibration_stats(ctx)
    rq11_stats(ctx)
    sp = [0.5] if ctx.mode == "smoke" else [0.25, 0.5, 0.75]
    for method, tag in (("magnitude", "P1"), ("wanda", "P2")):
        for s in sp:
            run_condition(ctx, f"{tag}_s{int(s*100)}", build_prune(ctx, method, s), {"family": "pruning", "method": tag, "sparsity_target": s})
    bits = [4] if ctx.mode == "smoke" else [8, 4, 3]
    for b in bits:
        run_condition(ctx, f"Q1_b{b}", build_q1(ctx, b), {"family": "quantization", "method": "Q1", "bits": b})
    scales_all = awq_scales(ctx)
    awq_rescale_check(ctx, scales_all)
    L = len(ctx.model.model.layers)
    q2 = {}
    for b in bits:
        q2[b] = run_condition(ctx, f"Q2_b{b}", build_awq(ctx, [b] * L, scales_all), {"family": "quantization", "method": "Q2", "bits": b})
    grid = p3_dev_grid(ctx, [0.5] if ctx.mode == "smoke" else [0.5, 0.75])
    probes = q3_probes(ctx, scales_all)
    budgets = {f"int{b}": q2[b]["packed_total_bytes"] for b in (4, 3) if b in q2}
    q3 = q3_allocate(ctx, probes, scales_all, budgets)
    p3 = {}
    for S in sorted({g["S"] for g in grid["grid"]}):
        cands = [g for g in grid["grid"] if g["S"] == S]
        best = min(cands, key=lambda g: g["dev_nll"])
        p3[f"s{int(S*100)}"] = {**best, "selection": "lowest dev NLL over M in {5,7}, lambda in {0.04,0.08,0.12}",
                                "P2_dev_nll": grid[f"P2_s{int(S*100)}_dev_nll"], "P2_zeros": p2_zero_count(ctx, S)}
    write_json(ctx.path("allocations.json"), {"P3": p3, "Q3": q3, "calib_sha": ctx.calib_sha,
                                              "note": "frozen before any P3/Q3 held-out evaluation (stage B)"})
    print("stage A done; commit allocations.json before stage B", flush=True)


def stage_b(ctx, alloc_path):
    alloc = read_json(alloc_path)
    calibration_stats(ctx)
    scales_all = awq_scales(ctx)
    for key, a in alloc["P3"].items():
        check(a["zeros"] == a["P2_zeros"], "assert_matched_zeros: P3 zero count differs from P2")
        run_condition(ctx, f"P3_{key}", build_prune(ctx, "wanda", zeros_per_proj=a["zeros_per_proj"]),
                      {"family": "pruning", "method": "P3", "sparsity_target": a["S"], "M": a["M"], "lambda": a["lambda"], "s_l": a["s_l"]})
    for key, a in alloc["Q3"].items():
        r = run_condition(ctx, f"Q3_{key}", build_awq(ctx, a["bits_per_block"], scales_all),
                          {"family": "quantization", "method": "Q3", "budget": key, "budget_bytes": a["budget_bytes"]})
        check(r["packed_total_bytes"] <= a["budget_bytes"], "assert_matched_bytes: Q3 exceeds its Q2 budget")
    run_condition(ctx, "P2_2of4", build_prune(ctx, "wanda", two_four=True), {"family": "pruning", "method": "2:4 Wanda", "sparsity_target": 0.5})


def stage_t(ctx, alloc_path):
    """Re-time every condition in one kernel session, so latency differences are not GPU-instance differences.
    FP16 is timed first, between every 6 conditions and last, to show drift within the session."""
    f = ctx.path("timing_same_session.json")
    if f.exists(): return
    alloc = read_json(alloc_path)
    calibration_stats(ctx)
    scales_all = awq_scales(ctx)
    L = len(ctx.model.model.layers)
    b = {"P1_s25": build_prune(ctx, "magnitude", 0.25), "P1_s50": build_prune(ctx, "magnitude", 0.5),
         "P1_s75": build_prune(ctx, "magnitude", 0.75), "P2_s25": build_prune(ctx, "wanda", 0.25),
         "P2_s50": build_prune(ctx, "wanda", 0.5), "P2_s75": build_prune(ctx, "wanda", 0.75),
         "P2_2of4": build_prune(ctx, "wanda", two_four=True)}
    for k, a in alloc["P3"].items():
        b[f"P3_{k}"] = build_prune(ctx, "wanda", zeros_per_proj=a["zeros_per_proj"])
    for bits in (8, 4, 3):
        b[f"Q1_b{bits}"] = build_q1(ctx, bits)
        b[f"Q2_b{bits}"] = build_awq(ctx, [bits] * L, scales_all)
    for k, a in alloc["Q3"].items():
        b[f"Q3_{k}"] = build_awq(ctx, a["bits_per_block"], scales_all)
    order, names = [], list(b)
    for i in range(0, len(names), 6):
        order += ["fp16"] + names[i:i + 6]
    order.append("fp16")
    out = {"order": order, "runs": []}
    for name in order:
        print("time", name, flush=True)
        fresh(ctx)
        if name != "fp16":
            b[name](ctx.model)
        out["runs"].append({"name": name, **resources.measure(ctx.model)})
        fresh(ctx)
    write_json(f, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B", "T"], required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--out", default="results/task1")
    ap.add_argument("--allocations", default="task1/configs/allocations.json")
    a = ap.parse_args()
    ctx = Ctx(a.mode, a.out)
    env.capture(f"task1_stage{a.stage}_{a.mode}", calib_sha=ctx.calib_sha, hellaswag_format=data.FORMAT,
                model=ctx.model.config._name_or_path, dtype=str(ctx.model.dtype), attn=ctx.model.config._attn_implementation)
    if a.stage == "A":
        stage_a(ctx)
    elif a.stage == "B":
        stage_b(ctx, a.allocations)
    else:
        stage_t(ctx, a.allocations)


if __name__ == "__main__":
    main()

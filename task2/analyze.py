"""Tables, paired bootstraps and figures for Task 2, read back from results/task2 only."""
import argparse
import csv
import json
import pathlib
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.bootstrap import mean_stat, paired
from common.io import read_json, read_jsonl, write_json

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "pdf.fonttype": 42})
STYLE = [("o", "-"), ("s", "-"), ("^", "-"), ("D", "-"), ("v", "--"), ("x", "--"), ("P", ":"), ("*", ":")]


def tag(ax, t):
    ax.text(-0.2, 1.03, t, transform=ax.transAxes, fontsize=8)


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def part_a(res, out):
    b = read_json(res / "attn" / "bench.json")
    rows = []
    for c in b["cells"]:
        r = {k: c[k] for k in ("op", "dtype", "L", "status")}
        if c["status"] == "ok":
            r.update(fwd_ms=st.median(c["forward_ms"]), fwdbwd_ms=st.median(c["fwdbwd_ms"]),
                     fwd_extra_MB=c["forward_peak"].get("extra_allocated", 0) / 1e6,
                     fwdbwd_extra_MB=c["fwdbwd_peak"].get("extra_allocated", 0) / 1e6,
                     fwd_reserved_MB=c["forward_peak"].get("peak_reserved", 0) / 1e6,
                     out_max_abs=c.get("output_error", {}).get("max_abs"), out_rel=c.get("output_error", {}).get("rel_fro"),
                     grad_max_abs=max((g["max_abs"] for g in c.get("grad_error", {}).values()), default=None))
        else:
            r["error"] = c.get("error")
        rows.append(r)
    write_csv(out / "t2a_operators.csv", rows)
    ops = ["dense", "tiled_64", "tiled_128", "tiled_256", "sdpa_default", "sdpa_math"]
    for dtype in ("float16", "float32"):
        fig, ax = plt.subplots(1, 4, figsize=(5.5, 1.7))
        for a, (key, label) in zip(ax, [("fwd_ms", "forward (ms)"), ("fwdbwd_ms", "forward + backward (ms)"),
                                        ("fwd_extra_MB", "forward peak (MB)"), ("fwdbwd_extra_MB", "backward peak (MB)")]):
            for op, (m, ls) in zip(ops, STYLE):
                pts = [(r["L"], r[key]) for r in rows if r["op"] == op and r["dtype"] == dtype and r.get(key)]
                if pts:
                    a.plot(*zip(*pts), marker=m, ls=ls, ms=2.5, lw=0.9, label=op.replace("_", " "))
            a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("length $L$"); a.set_ylabel(label)
        for a, t in zip(ax, "abcd"):
            tag(a, f"({t})")
        fig.tight_layout(pad=0.4, rect=(0, 0.12, 1, 1))
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=6)
        save(fig, out, f"t2a_scaling_{dtype}")


MECHS = [("dense", "mixed"), ("dense", "near"), ("window", "near"), ("window", "mixed"), ("linear", "mixed"),
         ("dilated", "mixed"), ("delta", "mixed")]


def part_b(res, out):
    runs = [read_json(p) for p in sorted((res / "mqar" / "runs").glob("*.json"))]
    test = read_json(res / "mqar" / "test_results.json")
    groups = {}
    for r in runs:
        groups.setdefault((r["attn"], r["regime"], r["K"]), []).append(r)
    summary = [{"attn": a, "train_regime": g, "train_K": K, "seeds": len(v), "params": v[0]["params"],
                "train_s": st.mean(x["seconds"] for x in v), "peak_MB": (v[0]["peak_allocated"] or 0) / 1e6,
                "final_loss": st.mean(np.mean(x["loss"][-100:]) for x in v)} for (a, g, K), v in sorted(groups.items())]
    write_csv(out / "t2b_runs.csv", summary)

    cells = []
    for name, e in test.items():
        base, _, control = name.partition("__")
        attn, K, regime, seed = base.split("_")
        for cell, c in e["cells"].items():
            row = {"attn": attn, "train_K": int(K[1:]), "train_regime": regime, "seed": int(seed[1:]), "test_mask": bool(control),
                   "test_K": int(cell.split("_")[0][1:]), "test_regime": cell.split("_")[1], "acc": c["acc"], "ce": c["ce"]}
            row.update({f"bin_{k}": (v[0] / v[1] if v[1] else None) for k, v in c["bins"].items()})
            row.update({f"far_mod{k}": (v[0] / v[1] if v[1] else None) for k, v in c["far_by_alignment"].items()})
            cells.append(row)
    write_csv(out / "t2b_test_cells.csv", cells)

    def sel(**kw):
        return [c for c in cells if all(c[k] == v for k, v in kw.items())]

    agg = []
    keys = sorted({(c["attn"], c["train_regime"], c["train_K"], c["test_mask"], c["test_K"], c["test_regime"]) for c in cells})
    for k in keys:
        v = sel(**dict(zip(("attn", "train_regime", "train_K", "test_mask", "test_K", "test_regime"), k)))
        accs = [x["acc"] for x in v]
        agg.append(dict(zip(("attn", "train_regime", "train_K", "test_mask", "test_K", "test_regime"), k),
                        mean=st.mean(accs), min=min(accs), max=max(accs), seeds=len(v)))
    write_csv(out / "t2b_accuracy.csv", agg)

    # learning curves: dev accuracy on the training cell, one line per K, mean over seeds with min-max band
    present = [m for m in MECHS if any(r["attn"] == m[0] and r["regime"] == m[1] for r in runs)]
    ncol = 4
    nrow = -(-len(present) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.5, 1.5 * nrow), squeeze=False, sharex=True, sharey=True)
    for ax, (attn, regime) in zip(axes.flat, present):
        for K, (m, ls) in zip((4, 8, 16), STYLE):
            v = groups.get((attn, regime, K))
            if not v:
                continue
            ups = sorted(int(u) for u in v[0]["dev"])
            acc = np.array([[x["dev"][str(u)][f"K{K}_{regime}"] for u in ups] for x in v])
            ax.plot(ups, 100 * acc.mean(0), marker=m, ls=ls, ms=2.5, lw=0.9, color=f"C{(4, 8, 16).index(K)}", label=f"$K={K}$")
            ax.fill_between(ups, 100 * acc.min(0), 100 * acc.max(0), alpha=0.2, color=f"C{(4, 8, 16).index(K)}", lw=0)
        ax.set_title(f"{attn}, {regime}")
        ax.set_ylim(0, 102)
    for ax in list(axes.flat)[len(present):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("update")
    for ax in axes[:, 0]:
        ax.set_ylabel("dev accuracy (%)")
    axes.flat[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.4)
    save(fig, out, "t2b_curves")

    # distance-by-load heatmaps from the mixed test cells, for mechanisms trained on mixed data
    bins = ["0-32", "32-64", "64-128", "128-256"]
    shown = [m for m in ("dense", "window", "dilated", "linear", "delta") if sel(attn=m, train_regime="mixed", test_mask=False)]
    fig, axes = plt.subplots(1, len(shown), figsize=(5.5, 1.7), squeeze=False)
    for ax, attn in zip(axes[0], shown):
        trained = sorted({c["train_K"] for c in sel(attn=attn, train_regime="mixed", test_mask=False)})
        M = np.full((3, 4), np.nan)
        for i, K in enumerate((4, 8, 16)):
            for j, b in enumerate(bins):
                v = [c[f"bin_{b}"] for c in sel(attn=attn, train_regime="mixed", test_mask=False, train_K=K, test_K=K, test_regime="mixed")]
                if v:
                    M[i, j] = 100 * st.mean(v)
        im = ax.imshow(M, vmin=0, vmax=100, cmap="viridis", aspect="auto")
        for i in range(3):
            for j in range(4):
                ax.text(j, i, "--" if np.isnan(M[i, j]) else f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if np.nan_to_num(M[i, j]) < 60 else "black")
        ax.set_title(attn)
        ax.set_xticks(range(4), ["<32", "32-63", "64-127", "128+"], rotation=45, fontsize=6)
        ax.set_yticks(range(3), [f"{K}" + ("" if K in trained else " (not trained)") for K in (4, 8, 16)] if ax is axes[0][0] else [""] * 3, fontsize=6)
    axes[0][0].set_ylabel("pairs $K$")
    fig.colorbar(im, ax=axes[0].tolist(), label="accuracy (%)", fraction=0.025)
    save(fig, out, "t2b_heatmap")


PAIRS = [("sink_recent", "fp16"), ("question", "fp16"), ("int4_tw", "fp16"), ("int4_cw", "fp16"), ("hybrid", "fp16"),
         ("question", "sink_recent"), ("int4_cw", "int4_tw"), ("hybrid", "question"), ("hybrid", "int4_cw"), ("int4_cw", "question")]


def part_c(res, out):
    rows = read_jsonl(res / "kv" / "main.jsonl")
    ids = sorted({r["id"] for r in rows})
    by = {(r["id"], r["method"]): r for r in rows}
    methods = ["fp16", "sink_recent", "question", "int4_tw", "int4_cw", "hybrid"]
    assert len(rows) == len(ids) * len(methods), "a prompt is missing a method"
    assert all(r["method"] == "fp16" or r["bytes"] <= r["budget"] for r in rows), "assert_kv_budget"

    def agg(sub):
        out_ = {}
        for m in methods:
            v = [r for r in sub if r["method"] == m]
            ref_ok = [r for r in v if by[(r["id"], "fp16")]["correct"]]
            ev = [r["evidence_retained"] for r in v if r["evidence_retained"] is not None]
            out_[m] = {"n": len(v), "em": 100 * st.mean(r["correct"] for r in v),
                       "em_given_fp16_correct": 100 * st.mean(r["correct"] for r in ref_ok) if ref_ok else None,
                       "gold_nll": st.mean(r["gold_nll"] for r in v), "kl_first": st.mean(r["kl_first"] for r in v),
                       "kl_teacher": st.mean(r["kl_teacher"] for r in v), "evidence_retained": 100 * st.mean(ev) if ev else None,
                       "evidence_all_retained": 100 * st.mean(x == 1.0 for x in ev) if ev else None,
                       "bytes_MB": st.mean(r["bytes"] for r in v) / 1e6, "fraction_of_fp16": st.mean(r["fraction_of_fp16"] for r in v),
                       "live_total_MB": st.mean(r["live_total_bytes"] for r in v) / 1e6,
                       "allocated_cache_MB": st.mean(r["allocated_cache_bytes"] for r in v) / 1e6,
                       "prefill_ms": st.median(r["prefill_ms"] for r in v), "score_ms": st.median(r["score_ms"] for r in v),
                       "compress_ms": st.median(r["compress_ms"] for r in v), "suffix_ms": st.median(r["suffix_ms"] for r in v),
                       "decode_ms_per_token": st.median(r["decode_ms"] / max(1, r["new_tokens"]) for r in v),
                       "recon_rel_K": st.mean(r["recon_rel_K"] for r in v) if v[0].get("recon_rel_K") is not None else None,
                       "recon_rel_V": st.mean(r["recon_rel_V"] for r in v) if v[0].get("recon_rel_V") is not None else None,
                       "peak_alloc_GB": max(r["peak_allocated"] for r in v) / 1e9}
        return out_

    main = agg(rows)
    write_csv(out / "t2c_main.csv", [{"method": m, **v} for m, v in main.items()])
    breakdown = []
    for factor in ("target_tokens", "position", "distractors"):
        for level in sorted({r[factor] for r in rows}, key=str):
            for m, v in agg([r for r in rows if r[factor] == level]).items():
                breakdown.append({"factor": factor, "level": level, "method": m, **{k: v[k] for k in ("n", "em", "gold_nll", "kl_first", "evidence_retained")}})
    write_csv(out / "t2c_breakdown.csv", breakdown)
    boot = {}
    for a, b in PAIRS:
        for key, name in (("correct", "em_pp"), ("gold_nll", "gold_nll"), ("kl_first", "kl_first")):
            scale = 100 if key == "correct" else 1
            va = [scale * float(by[(i, a)][key]) for i in ids]
            vb = [scale * float(by[(i, b)][key]) for i in ids]
            boot.setdefault(f"{a}-{b}", {})[name] = paired(mean_stat(va), mean_stat(vb), len(ids))
    write_json(out / "t2c_bootstrap.json", boot)
    lengths = {t: sorted({r["context_tokens"] for r in rows if r["target_tokens"] == t}) for t in (2048, 4096)}
    write_json(out / "t2c_lengths.json", {str(t): [v[0], v[-1]] for t, v in lengths.items() if v})
    aligned(res, out, by)
    bench = res / "kv" / "bench.json"
    if bench.exists():
        write_csv(out / "t2c_bench.csv", [{**{k: r[k] for k in ("method", "batch", "target_tokens", "L", "serialized_bytes")},
                                          **{k: st.median(r[k]) for k in ("pack_ms", "unpack_ms", "decode_step_ms")}}
                                         for r in read_json(bench)["rows"]])


def aligned(res, out, by):
    """The 6 prompts fixed by ID before any result: evidence span, each method's FP16 selection and output."""
    path = res / "kv" / "aligned_masks.jsonl"
    if not path.exists():
        return
    recs = sorted(read_jsonl(path), key=lambda r: r["id"])
    names = [("sink_recent", "Sink + recent"), ("question", "Question-aware"), ("hybrid", "Hybrid FP16 set")]
    fig, axes = plt.subplots(len(recs), 1, figsize=(5.5, 0.55 * len(recs) + 0.3), squeeze=False)
    table = []
    for ax, r in zip(axes[:, 0], recs):
        L = r["context_tokens"]
        for row, (m, label) in enumerate(names):
            idx = np.array(r["kept"][m])
            ax.vlines(idx, row + 0.1, row + 0.9, lw=0.2, color=f"C{row}")
        ax.axvspan(r["evidence_tokens"][0], r["evidence_tokens"][-1] + 1, color="red", alpha=0.35, lw=0)
        ax.set_xlim(0, L); ax.set_ylim(0, 3); ax.invert_yaxis()
        ax.set_yticks([0.5, 1.5, 2.5], [n for _, n in names], fontsize=5)
        ax.tick_params(axis="x", labelsize=6)
        ax.set_title(f"{r['id']} (context {L} tokens)", fontsize=6, pad=2)
        for m in ("fp16", "sink_recent", "question", "int4_tw", "int4_cw", "hybrid"):
            x = by[(r["id"], m)]
            table.append({"id": r["id"], "method": m, "evidence": r["evidence_text"], "output": x["output"], "correct": x["correct"],
                          "evidence_retained": x["evidence_retained"], "kept_fp16": x["kept_fp16"]})
    axes[-1, 0].set_xlabel("context position (token index)", fontsize=7)
    fig.tight_layout(pad=0.3, h_pad=0.2)
    save(fig, out, "t2c_aligned_masks")
    write_csv(out / "t2c_aligned.csv", table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/task2")
    a = ap.parse_args()
    res = pathlib.Path(a.res)
    out = res / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    for name, fn, need in (("A", part_a, res / "attn" / "bench.json"), ("B", part_b, res / "mqar" / "test_results.json"),
                           ("C", part_c, res / "kv" / "main.jsonl")):
        if need.exists():
            fn(res, out); print("part", name, "done")
        else:
            print("part", name, "skipped: no", need)


if __name__ == "__main__":
    main()

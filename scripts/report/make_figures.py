"""Regenerate all report figures into report/figures/ strictly from saved results/ (read-only)."""
import csv, gzip, json, pathlib, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times", "Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})

OUT = pathlib.Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)
STYLE = [("o", "-"), ("s", "-"), ("^", "-"), ("D", "-"), ("v", "--"), ("x", "--"), ("P", ":"), ("*", ":")]


def tag(ax, t):
    ax.set_title(t, loc="left", fontsize=8, pad=3)


def make_t1():
    res = pathlib.Path("results/task1")
    order = ["fp16", "P1_s25", "P1_s50", "P1_s75", "P2_s25", "P2_s50", "P2_s75", "P3_s50", "P3_s75", "P2_2of4",
             "Q1_b8", "Q1_b4", "Q1_b3", "Q2_b8", "Q2_b4", "Q2_b3", "Q3_int4", "Q3_int3"]
    cond = {p.stem: json.load(open(p)) for p in (res / "conditions").glob("*.json")}
    base = cond["fp16"]

    # t1_tradeoffs.pdf (Appendix B): 8 pt legends placed below panels so nothing covers data
    fig, ax = plt.subplots(1, 3, figsize=(5.30, 2.15))
    for k_tag, mk in (("P1", "o-"), ("P2", "s-"), ("P3", "^-")):
        ks = [k for k in order if k.startswith(k_tag + "_s") and k in cond]
        if ks:
            xs = [100 * cond[k]["achieved_sparsity"] for k in ks]
            lab = {"P1": "P1 magnitude", "P2": "P2 Wanda", "P3": "P3 OWL"}[k_tag]
            ax[0].plot(xs, [cond[k]["wikitext2"]["ppl"] for k in ks], mk, label=lab, ms=3, lw=0.9)
            ax[1].plot(xs, [100 * cond[k]["hellaswag_diag"]["acc_norm"] for k in ks], mk, ms=3, lw=0.9)
    if "P2_2of4" in cond:
        ax[0].plot([50], [cond["P2_2of4"]["wikitext2"]["ppl"]], "kx", ms=4, label="Wanda 2:4")
        ax[1].plot([50], [100 * cond["P2_2of4"]["hellaswag_diag"]["acc_norm"]], "kx", ms=4)
    ax[0].axhline(base["wikitext2"]["ppl"], color="0.45", lw=0.6, ls="--")
    ax[1].axhline(100 * base["hellaswag_diag"]["acc_norm"], color="0.45", lw=0.6, ls="--")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("sparsity $S$ (%)")
    ax[0].set_ylabel("WikiText-2 PPL (log)")
    ax[1].set_xlabel("sparsity $S$ (%)")
    ax[1].set_ylabel("normalized accuracy (%)")

    for q_tag, mk in (("Q1", "o-"), ("Q2", "s-"), ("Q3", "^")):
        ks = [k for k in order if k.startswith(q_tag) and k in cond]
        if ks:
            pts = sorted((cond[k]["packed_total_bytes"] / 1e6, cond[k]["wikitext2"]["ppl"]) for k in ks)
            lab = {"Q1": "Q1 uniform", "Q2": "Q2 AWQ", "Q3": "Q3 mixed"}[q_tag]
            ax[2].plot(*zip(*pts), mk, ms=3, lw=0.9, label=lab)
    ax[2].plot([base["fp16_bytes"] / 1e6], [base["wikitext2"]["ppl"]], "k*", ms=4.5, label="FP16")
    ax[2].set_xlabel("packed size (MB)")
    ax[2].set_ylabel("WikiText-2 PPL")
    for a_, t in zip(ax, "abc"):
        tag(a_, f"({t})")
    fig.tight_layout(pad=0.35, rect=(0, 0.16, 1, 1))
    h0, l0 = ax[0].get_legend_handles_labels()
    h2, l2 = ax[2].get_legend_handles_labels()
    fig.legend(h0, l0, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=2, frameon=False, columnspacing=0.8, handlelength=1.3)
    fig.legend(h2, l2, loc="lower right", bbox_to_anchor=(0.99, 0.0), ncol=2, frameon=False, columnspacing=0.8, handlelength=1.3)
    fig.savefig(OUT / "t1_tradeoffs.pdf", bbox_inches="tight")
    plt.close(fig)

    # t1_sensitivity.pdf (Main Figure 1): 8 pt fonts, D_ell symbol matching prose, bottom legend strip off data
    alloc = json.load(open(res / "allocations.json"))
    grid = json.load(open(res / "owl_dev_grid.json"))
    probes = json.load(open(res / "q3_probes.json"))
    L = len(probes["delta"])
    fig, ax = plt.subplots(1, 3, figsize=(5.30, 1.95))
    M = str(alloc["P3"]["s75"]["M"])
    ax[0].bar(range(L), [100 * v for v in grid["lod"][M]], color="tab:blue", width=0.78)
    ax[0].set_xlabel("block $\\ell$")
    ax[0].set_ylabel("outlier ratio $D_\\ell$ (%)")
    ax[0].set_ylim(0, 0.76)

    for key, mk in (("s50", "o-"), ("s75", "s-")):
        ax[1].plot(range(L), [100 * v for v in alloc["P3"][key]["s_l"]], mk, ms=2.2, lw=0.9, label=f"P3 {key[1:]}%")
    ax[1].set_xlabel("block $\\ell$")
    ax[1].set_ylabel("sparsity $S_\\ell$ (%)")
    ax[1].set_ylim(35, 86)

    d = np.array([[probes["delta"][str(l)][str(b)] for l in range(L)] for b in (2, 3, 4, 8)])
    im = ax[2].imshow(np.log10(np.clip(d, 1e-5, None)), aspect="auto", cmap="viridis")
    ax[2].set_yticks(range(4), ["2", "3", "4", "8"])
    ax[2].set_ylabel("bits $b$")
    ax[2].set_xlabel("block $\\ell$")
    for key, c, mk in (("int4", "0.25", "o"), ("int3", "tab:red", "x")):
        bits = alloc["Q3"][key]["bits_per_block"]
        col = "white" if key == "int4" else "tab:red"
        ax[2].plot(range(L), [[2, 3, 4, 8].index(b) for b in bits], mk, color=col,
                   markeredgecolor="0.25" if key == "int4" else "tab:red", ms=2.6, mew=0.8, label=f"Q3 {key.upper()}")
    cbar = fig.colorbar(im, ax=ax[2], pad=0.03)
    cbar.set_label("$\\log_{10}\\Delta_{\\ell,b}$ (nats)", fontsize=8)
    for a_, t in zip(ax, "abc"):
        tag(a_, f"({t})")
    fig.tight_layout(pad=0.35, rect=(0, 0.12, 1, 1))
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax[2].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.62, 0.0), ncol=4, frameon=False, columnspacing=1.0, handlelength=1.3)
    fig.savefig(OUT / "t1_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def make_t2():
    res = pathlib.Path("results/task2")
    # t2b_curves.pdf: move legend into the empty 8th subplot slot so panel (a) has zero overlap
    mechs = [("dense", "mixed"), ("dense", "near"), ("window", "near"), ("window", "mixed"),
             ("linear", "mixed"), ("dilated", "mixed"), ("delta", "mixed")]
    runs = [json.load(open(p)) for p in sorted((res / "mqar" / "runs").glob("*.json"))]
    groups = {}
    for r in runs:
        groups.setdefault((r["attn"], r["regime"], r["K"]), []).append(r)
    fig, axes = plt.subplots(2, 4, figsize=(5.32, 2.95), squeeze=False, sharex=True, sharey=True)
    handles_labels = None
    for idx, (ax, (attn, regime)) in enumerate(zip(axes.flat, mechs)):
        for K, (m, ls) in zip((4, 8, 16), STYLE):
            v = groups.get((attn, regime, K))
            if not v:
                continue
            ups = sorted(int(u) for u in v[0]["dev"])
            acc = np.array([[x["dev"][str(u)][f"K{K}_{regime}"] for u in ups] for x in v])
            ax.plot(ups, 100 * acc.mean(0), marker=m, ls=ls, ms=2.5, lw=0.9, color=f"C{(4, 8, 16).index(K)}", label=f"$K={K}$")
            ax.fill_between(ups, 100 * acc.min(0), 100 * acc.max(0), alpha=0.2, color=f"C{(4, 8, 16).index(K)}", lw=0)
        if handles_labels is None:
            handles_labels = ax.get_legend_handles_labels()
        tag(ax, f"({'abcdefg'[idx]})")
        ax.set_ylim(0, 103)
    axes.flat[7].axis("off")
    axes.flat[7].legend(*handles_labels, frameon=False, loc="center")
    for ax in axes[0, :3]:
        pass
    for ax in axes[1, :3]:
        ax.set_xlabel("update")
    axes[0, 3].tick_params(labelbottom=True)
    axes[0, 3].set_xlabel("update")
    for ax in axes[:, 0]:
        ax.set_ylabel("dev accuracy (%)")
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT / "t2b_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def make_t3():
    res = pathlib.Path("results/task3")
    curves = {}
    for d in ("off_policy_6304", "off_policy_6305", "on_policy_6304", "on_policy_6305"):
        upd = [json.loads(l) for l in open(res / "train" / d / "updates.jsonl")]
        cum, xs, ys = 0, [], []
        for u in upd:
            cum += u["tokens"]
            xs.append(cum)
            ys.append(u["loss"])
        curves[d] = (xs, ys)
    fig, ax = plt.subplots(1, 2, figsize=(5.35, 1.85), sharey=True)
    for k, m in enumerate(("off_policy", "on_policy")):
        for s, ls in ((6304, "-"), (6305, "--")):
            x, y = curves[f"{m}_{s}"]
            sm = np.convolve(y, np.ones(5) / 5, mode="valid")
            ax[k].plot(np.array(x[4:]) / 1e3, sm, ls=ls, lw=0.9, label=f"seed {s}")
        tag(ax[k], "(a)" if k == 0 else "(b)")
        ax[k].set_xlabel("target-scored tokens (thousands)")
    ax[0].set_ylabel("forward KL (nats/token)")
    ax[0].legend(frameon=False, loc="upper right")
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT / "t3_loss.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_t1()
    make_t2()
    make_t3()
    print("Regenerated figures:", sorted(p.name for p in OUT.glob("*.pdf")))

"""Task 1 analysis from saved result files only: summary table, paired bootstrap intervals,
calibration-vs-held-out diagnostics, resource table, figures and qualitative cases (D9).

usage: python -m task1.analyze --res results/task1
"""
import argparse, csv, math, pathlib
import numpy as np
from scipy.stats import spearmanr
from common import bootstrap
from common.io import read_json, write_json

ORDER = ["fp16", "P1_s25", "P1_s50", "P1_s75", "P2_s25", "P2_s50", "P2_s75", "P3_s50", "P3_s75", "P2_2of4",
         "Q1_b8", "Q1_b4", "Q1_b3", "Q2_b8", "Q2_b4", "Q2_b3", "Q3_int4", "Q3_int3"]


def load(res):
    cond = {p.stem: read_json(p) for p in (res / "conditions").glob("*.json")}
    pe = {k: read_json(res / "per_example" / f"{k}.json") for k in cond}
    return cond, pe


def mean_ms(x):
    return float(np.mean(x)) if x else None


def summary(cond, out):
    base = cond["fp16"]
    rows = []
    for k in [k for k in ORDER if k in cond]:
        r = cond[k]
        size = r.get("packed_total_bytes") or r.get("sparse16_bytes") or r["fp16_bytes"]
        res = r.get("resources", {})
        rows.append({
            "condition": k, "family": r.get("family"), "method": r.get("method", "FP16"),
            "target": r.get("sparsity_target", r.get("bits", r.get("budget", ""))),
            "achieved_sparsity": round(r["achieved_sparsity"], 6),
            "stored_MB": round(size / 1e6, 1), "storage_kind": "packed" if "packed_total_bytes" in r else ("sparse16" if "sparse16_bytes" in r else "fp16"),
            "bits_per_eligible": round(8 * r["packed_eligible_bytes"] / 1_310_195_712, 4) if "packed_eligible_bytes" in r else "",
            "wt2_ppl": round(r["wikitext2"]["ppl"], 3), "wt2_dppl": round(r["wikitext2"]["ppl"] - base["wikitext2"]["ppl"], 3),
            "wt2_nll": round(r["wikitext2"]["mean_nll"], 5),
            "c4_ppl": round(r["c4val"]["ppl"], 3), "c4_dppl": round(r["c4val"]["ppl"] - base["c4val"]["ppl"], 3),
            "c4_nll": round(r["c4val"]["mean_nll"], 5),
            "hs_n": r["hellaswag"]["n"], "hs_acc": round(100 * r["hellaswag"]["acc"], 2), "hs_acc_norm": round(100 * r["hellaswag"]["acc_norm"], 2),
            "hs512_acc_norm": round(100 * r["hellaswag_diag"]["acc_norm"], 2),
            "hs512_dacc_norm_pp": round(100 * (r["hellaswag_diag"]["acc_norm"] - base["hellaswag_diag"]["acc_norm"]), 2),
            "layer_err_rel": r["layer_error_weighted_rel"], "compress_s": round(r["compress_seconds"], 1),
            "prefill512_ms": mean_ms(res.get("prefill_512_ms")), "prefill2048_ms": mean_ms(res.get("prefill_2048_ms")),
            "decode64_ms": mean_ms(res.get("decode_64_ms")), "peak_alloc_GB": round(res.get("prefill_2048_peak_alloc_bytes", 0) / 1e9, 3),
        })
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def hs_stat(pe, key, norm=True):
    ex = pe["hellaswag"]
    v = np.array([(x["pred_norm"] if norm else x["pred"]) == x["label"] for x in ex], float)
    return v, [x["order"] for x in ex]


def pair_boot(pe, a, b):
    out = {}
    for suite in ("wikitext2", "c4val"):
        sa, na = map(np.array, zip(*pe[a][suite])); sb, nb = map(np.array, zip(*pe[b][suite]))
        assert (na == nb).all(), "windows differ between conditions"
        out[f"{suite}_ppl"] = bootstrap.paired(bootstrap.ppl_stat(sa, na), bootstrap.ppl_stat(sb, nb), len(sa))
    for norm, tag in ((True, "acc_norm"), (False, "acc")):
        va, oa = hs_stat(pe[a], a, norm); vb, ob = hs_stat(pe[b], b, norm)
        n = min(len(oa), len(ob))
        assert oa[:n] == ob[:n]
        r = bootstrap.paired(bootstrap.mean_stat(100 * va[:n]), bootstrap.mean_stat(100 * vb[:n]), n)
        out[f"hellaswag_{tag}_pp"] = r
    return out


def diagnostics(cond, res):
    """Calibration criterion vs held-out quality, across conditions and for the adaptive choices."""
    ks = [k for k in ORDER if k in cond and k != "fp16"]
    err = [cond[k]["layer_error_weighted_rel"] for k in ks]
    out = {"n_conditions": len(ks)}
    for suite in ("wikitext2", "c4val"):
        rho, p = spearmanr(err, [cond[k][suite]["mean_nll"] for k in ks])
        out[f"spearman_layer_err_vs_{suite}_nll"] = {"rho": rho, "p": p}
    rho, p = spearmanr(err, [cond[k]["hellaswag_diag"]["acc_norm"] for k in ks])
    out["spearman_layer_err_vs_hs512_acc_norm"] = {"rho": rho, "p": p}
    alloc = read_json(res / "allocations.json")
    carry = {}
    for key, a in alloc["P3"].items():
        p3, p2 = cond.get(f"P3_{key}"), cond.get(f"P2_{key}")
        if p3 and p2:
            carry[f"P3_{key}"] = {"dev_nll_P3_minus_P2": a["dev_nll"] - a["P2_dev_nll"],
                                  "wt2_nll_P3_minus_P2": p3["wikitext2"]["mean_nll"] - p2["wikitext2"]["mean_nll"],
                                  "c4_nll_P3_minus_P2": p3["c4val"]["mean_nll"] - p2["c4val"]["mean_nll"],
                                  "layer_err_P3_minus_P2": p3["layer_error_weighted_rel"] - p2["layer_error_weighted_rel"]}
    for key, a in alloc["Q3"].items():
        b = {"int4": 4, "int3": 3}[key]
        q3, q2 = cond.get(f"Q3_{key}"), cond.get(f"Q2_b{b}")
        if q3 and q2:
            carry[f"Q3_{key}"] = {"dev_nll_Q3_minus_Q2": a["dev_nll"] - a["Q2_uniform_dev_nll"],
                                  "wt2_nll_Q3_minus_Q2": q3["wikitext2"]["mean_nll"] - q2["wikitext2"]["mean_nll"],
                                  "c4_nll_Q3_minus_Q2": q3["c4val"]["mean_nll"] - q2["c4val"]["mean_nll"],
                                  "calib_nll_measured_minus_predicted": a["calib_nll_measured"] - a["calib_nll_predicted"],
                                  "predicted_delta_sum": a["predicted_delta_sum"],
                                  "measured_delta": a["calib_nll_measured"] - (a["calib_nll_predicted"] - a["predicted_delta_sum"])}
    out["calibration_to_heldout"] = carry
    return out


def selection_effort(res):
    g, pr, aw = read_json(res / "owl_dev_grid.json"), read_json(res / "q3_probes.json"), read_json(res / "awq_search.json")
    cs = read_json(res / "calib_stats_meta.json")
    return {"calibration_stats_s": cs["seconds"], "awq_search_s_all_bits": aw["seconds"], "p3_lod_and_dev_grid_s": g["seconds"],
            "p3_candidates": len(g["grid"]), "q3_probe_s": pr["seconds"], "q3_probes": sum(len(v) for v in pr["delta"].values())}


def qualitative(pe, out):
    """D9: first 8 diagnostic examples (fixed in advance) plus the 4 largest drops in the gold-ending
    normalized margin under P2_s75 and under Q1_b3."""
    def margin(x):
        s = [x["ll"][k] / x["chars"][k] for k in range(4)]
        return s[x["label"]] - max(s[k] for k in range(4) if k != x["label"])
    base = {x["order"]: x for x in pe["fp16"]["hellaswag"]}
    picks = [(o, "fixed: first 8 of the diagnostic subset") for o in range(8)]
    for k in ("P2_s75", "Q1_b3"):
        if k in pe:
            drops = sorted(((margin(base[x["order"]]) - margin(x), x["order"]) for x in pe[k]["hellaswag"]), reverse=True)
            picks += [(o, f"rule: largest margin drop under {k}") for _, o in drops[:4]]
    show = [k for k in ("fp16", "P1_s50", "P2_s50", "P3_s50", "P2_s75", "Q1_b4", "Q2_b4", "Q3_int4", "Q1_b3") if k in pe]
    cases = []
    for o, why in picks:
        row = {"order": o, "selected_by": why, "label": base[o]["label"], "configs": {}}
        for k in show:
            x = next(y for y in pe[k]["hellaswag"] if y["order"] == o)
            row["configs"][k] = {"ll_per_char": [round(x["ll"][j] / x["chars"][j], 4) for j in range(4)], "pred_norm": x["pred_norm"]}
        cases.append(row)
    write_json(out / "qual_cases.json", cases)


def figures(cond, res, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                         "mathtext.fontset": "stix", "axes.linewidth": 0.6, "savefig.bbox": "tight"})
    ptag = lambda a, t: a.text(-0.22, 1.02, t, transform=a.transAxes, fontsize=8)
    base = cond["fp16"]
    # Figure 1: pruning quality vs sparsity, and quantization quality vs packed MB
    fig, ax = plt.subplots(1, 3, figsize=(5.5, 1.9))
    for tag, mk in (("P1", "o-"), ("P2", "s-"), ("P3", "^")):
        ks = [k for k in ORDER if k.startswith(tag + "_s") and k in cond]
        if ks:
            xs = [100 * cond[k]["achieved_sparsity"] for k in ks]
            ax[0].plot(xs, [cond[k]["wikitext2"]["ppl"] for k in ks], mk, label={"P1": "P1 magnitude", "P2": "P2 Wanda", "P3": "P3 OWL-Wanda"}[tag], ms=3)
            ax[1].plot(xs, [100 * cond[k]["hellaswag_diag"]["acc_norm"] for k in ks], mk, ms=3)
    if "P2_2of4" in cond:
        ax[0].plot([50], [cond["P2_2of4"]["wikitext2"]["ppl"]], "kx", label="Wanda 2:4"); ax[1].plot([50], [100 * cond["P2_2of4"]["hellaswag_diag"]["acc_norm"]], "kx")
    ax[0].axhline(base["wikitext2"]["ppl"], color="grey", lw=0.6, ls="--"); ax[1].axhline(100 * base["hellaswag_diag"]["acc_norm"], color="grey", lw=0.6, ls="--")
    ax[0].set_yscale("log"); ax[0].set_xlabel("eligible-weight sparsity (%)"); ax[0].set_ylabel("WikiText-2 perplexity (log)")
    ax[1].set_xlabel("eligible-weight sparsity (%)"); ax[1].set_ylabel("HellaSwag acc_norm, n = 512 (%)")
    ax[0].legend(fontsize=6, frameon=False)
    for tag, mk in (("Q1", "o-"), ("Q2", "s-"), ("Q3", "^")):
        ks = [k for k in ORDER if k.startswith(tag) and k in cond]
        if ks:
            pts = sorted((cond[k]["packed_total_bytes"] / 1e6, cond[k]["wikitext2"]["ppl"]) for k in ks)
            ax[2].plot(*zip(*pts), mk, ms=3, label={"Q1": "Q1 uniform", "Q2": "Q2 AWQ-style", "Q3": "Q3 mixed"}[tag])
    ax[2].plot([base["fp16_bytes"] / 1e6], [base["wikitext2"]["ppl"]], "k*", label="FP16")
    ax[2].set_xlabel("packed model size incl. metadata (MB)"); ax[2].set_ylabel("WikiText-2 perplexity"); ax[2].legend(fontsize=6, frameon=False)
    for a_, t in zip(ax, "abc"): ptag(a_, f"({t})")
    fig.tight_layout(); fig.savefig(out / "t1_tradeoffs.pdf"); plt.close(fig)
    # Figure 2: sensitivity and allocation maps
    alloc, grid, probes = read_json(res / "allocations.json"), read_json(res / "owl_dev_grid.json"), read_json(res / "q3_probes.json")
    L = len(probes["delta"])
    fig, ax = plt.subplots(1, 3, figsize=(5.5, 1.9))
    M = str(alloc["P3"]["s75"]["M"]) if "s75" in alloc["P3"] else "5"
    ax[0].bar(range(L), [100 * v for v in grid["lod"][M]], color="tab:blue")
    ax[0].set_xlabel("block"); ax[0].set_ylabel(f"LOD, scores > {M}× block mean (%)")
    for key, mk in (("s50", "o-"), ("s75", "s-")):
        if key in alloc["P3"]:
            ax[1].plot(range(L), [100 * v for v in alloc["P3"][key]["s_l"]], mk, ms=2, label=f"P3 {key[1:]}%")
    ax[1].set_xlabel("block"); ax[1].set_ylabel("allocated sparsity (%)"); ax[1].legend(fontsize=6, frameon=False)
    d = np.array([[probes["delta"][str(l)][str(b)] for l in range(L)] for b in (2, 3, 4, 8)])
    im = ax[2].imshow(np.log10(np.clip(d, 1e-5, None)), aspect="auto", cmap="viridis")
    ax[2].set_yticks(range(4)); ax[2].set_yticklabels(["2", "3", "4", "8"]); ax[2].set_ylabel("bits"); ax[2].set_xlabel("block")
    for key, c in (("int4", "white"), ("int3", "red")):
        if key in alloc["Q3"]:
            bits = alloc["Q3"][key]["bits_per_block"]
            ax[2].plot(range(L), [[2, 3, 4, 8].index(b) for b in bits], "o" if key == "int4" else "x", color=c, ms=2.5, label=f"Q3 {key.upper()}")
    fig.colorbar(im, ax=ax[2], label="log10 calibration ΔNLL")
    ax[2].legend(fontsize=5, frameon=False, loc="upper right")
    for a_, t in zip(ax, "abc"): ptag(a_, f"({t})")
    fig.tight_layout(); fig.savefig(out / "t1_sensitivity.pdf"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results/task1"); a = ap.parse_args()
    res = pathlib.Path(a.res); out = res / "analysis"; out.mkdir(exist_ok=True, parents=True)
    cond, pe = load(res)
    summary(cond, out)
    boots = {}
    for a3, a2 in (("P3_s50", "P2_s50"), ("P3_s75", "P2_s75"), ("Q3_int4", "Q2_b4"), ("Q3_int3", "Q2_b3"), ("Q2_b4", "Q1_b4"), ("Q2_b3", "Q1_b3"),
                   ("P2_s50", "P1_s50"), ("P2_2of4", "P2_s50")):
        if a3 in pe and a2 in pe:
            boots[f"{a3}-{a2}"] = pair_boot(pe, a3, a2)
    write_json(out / "bootstrap.json", boots)
    write_json(out / "diagnostics.json", {**diagnostics(cond, res), "selection_effort": selection_effort(res)})
    qualitative(pe, out)
    figures(cond, res, out)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()

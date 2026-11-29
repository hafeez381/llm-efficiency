"""Task 3 analysis: every table and figure for the report, read only from results/task3."""
import argparse, csv, gzip, json, pathlib, statistics as st
from collections import defaultdict

import numpy as np

from common.bootstrap import paired
from common.io import read_json, read_jsonl, write_json
from .common import DRAFTS

LAB = {"original": "Original", "off_policy_6304": "Off-policy 6304", "off_policy_6305": "Off-policy 6305",
       "on_policy_6304": "On-policy 6304", "on_policy_6305": "On-policy 6305"}
CONT_IDS = ("GSM8K-0000", "GSM8K-0001", "SHORT-familiar-0000", "SHORT-shifted-0000")  # fixed before any result


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def plt_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman"], "mathtext.fontset": "stix",
                         "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
    return plt


def tag(ax, t):
    ax.set_title(t, loc="left", fontsize=8)


def breakeven(gamma, c, v):
    if 1 + gamma <= gamma * c + v:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if 1 + sum(mid ** j for j in range(1, gamma + 1)) > gamma * c + v:
            hi = mid
        else:
            lo = mid
    return hi


def training(res, out, plt):
    rows, curves = [], {}
    for d in DRAFTS[1:]:
        p = res / "train" / d
        if not (p / "costs.json").exists():
            continue
        c, upd, pres = read_json(p / "costs.json"), read_jsonl(p / "updates.jsonl"), read_jsonl(p / "presentations.jsonl")
        cum, xs, ys = 0, [], []
        for u in upd:
            cum += u["tokens"]; xs.append(cum); ys.append(u["loss"])
        curves[d] = (xs, ys)
        lens = {k: [x["scored"] for x in pres if x["kind"] == k] for k in ("math", "short")}
        merge = read_json(res / "spec" / "merge_check.json").get(d, {}) if (res / "spec" / "merge_check.json").exists() else {}
        total = c["teacher_generation_s"] + c["teacher_scoring_s"] + c["student_rollout_s"] + c["student_update_s"] + merge.get("merge_s", 0)
        rows.append(dict(draft=d, updates=c["updates"], skipped=c["skipped_updates"], presentations=c["presentations"],
                         math_presentations=len(lens["math"]), short_presentations=len(lens["short"]),
                         mean_math_tokens=st.mean(lens["math"]), mean_short_tokens=st.mean(lens["short"]),
                         quota_truncated=sum(x["quota_truncated"] for x in pres), cap_terminated=sum(x["termination"] == "cap" for x in pres),
                         first_loss=st.mean(ys[:5]), final_loss=st.mean(ys[-5:]), teacher_generation_s=c["teacher_generation_s"],
                         teacher_scoring_s=c["teacher_scoring_s"], student_rollout_s=c["student_rollout_s"],
                         student_update_s=c["student_update_s"], merge_s=merge.get("merge_s"), total_s=total, train_wall_s=c["train_wall_s"],
                         peak_GB=c["peak_mem_GB"], trainable=c["trainable_params"], total_params=c["total_params"],
                         init_sha=c["init_adapter_sha"][:12]))
    write_csv(out / "t3_train.csv", rows)
    if curves:
        fig, ax = plt.subplots(1, 2, figsize=(5.35, 1.9), sharey=True)
        for k, m in enumerate(("off_policy", "on_policy")):
            for s, ls in ((6304, "-"), (6305, "--")):
                if f"{m}_{s}" in curves:
                    x, y = curves[f"{m}_{s}"]
                    sm = np.convolve(y, np.ones(5) / 5, mode="valid")
                    ax[k].plot(np.array(x[4:]) / 1e3, sm, ls=ls, lw=0.9, label=f"seed {s}")
            tag(ax[k], "(a)" if k == 0 else "(b)")
            ax[k].set_xlabel("teacher-scored tokens (thousands)")
        ax[0].set_ylabel("forward KL (nats/token)")
        ax[0].legend(frameon=False)
        fig.tight_layout(pad=0.3)
        fig.savefig(out / "t3_loss.pdf", bbox_inches="tight")
    return rows


def alignment(res, out):
    path = res / "align" / "align_rows.csv.gz"
    if not path.exists():
        return {}
    acc = defaultdict(lambda: np.zeros(5))
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            pos = int(r["position"])
            span = "1-64" if pos <= 64 else "65-192"
            v = np.array([float(r["fkl"]), float(r["rkl"]), float(r["tv"]), float(r["agree"]), 1.0])
            bank = "student" if r["bank"].startswith("student_") else r["bank"]
            for key in ((r["bank"], r["draft"], span, "all", "all"), (r["bank"], r["draft"], span, r["domain"], "all"),
                        (r["bank"], r["draft"], "bin", r["domain"], r["bin"])):
                acc[key] += v
    table = []
    for (bank, d, span, dom, bn), v in sorted(acc.items()):
        n = v[4]
        table.append(dict(bank=bank, draft=d, span=span, domain=dom, bin=bn, n=int(n), fkl=v[0] / n, rkl=v[1] / n, tv=v[2] / n,
                          agree=v[3] / n, accept=1 - v[2] / n))
    write_csv(out / "t3_align.csv", table)
    return {(t["bank"], t["draft"], t["span"], t["domain"], t["bin"]): t for t in table}


def spec(res, out, align):
    rows = []
    for g in (2, 4):
        p = res / "spec" / f"runs_g{g}.jsonl"
        if p.exists():
            rows += read_jsonl(p)
    if not rows:
        return
    iso = {g: read_json(res / "spec" / f"isolated_g{g}.json") for g in (2, 4) if (res / "spec" / f"isolated_g{g}.json").exists()}
    summary, decomp, domain, lengths = [], [], [], []
    base = {}
    for tagname in ("main", "fixed64", "unmerged"):
        for g in (2, 4):
            for d in DRAFTS:
                R = [r for r in rows if r["tag"] == tagname and r["gamma"] == g and r["draft"] == d]
                if not R:
                    continue
                ids = sorted({r["id"] for r in R})
                by = {i: [r for r in R if r["id"] == i] for i in ids}
                ratio = [st.mean(r["target"]["total_s"] / r["spec"]["total_s"] for r in by[i]) for i in ids]
                ae = [sum(r["spec"]["accepted"] for r in by[i]) / max(1, sum(r["spec"]["examined"] for r in by[i])) for i in ids]
                tps_s = [st.mean(r["spec"]["tokens"] / r["spec"]["total_s"] for r in by[i]) for i in ids]
                tps_t = [st.mean(r["target"]["tokens"] / r["target"]["total_s"] for r in by[i]) for i in ids]
                S = paired(lambda idx: np.mean(np.array(ratio)[idx]), lambda idx: 0.0, len(ids))
                if tagname == "main" and d == "original":
                    base[g] = dict(zip(ids, ae))
                sp = [r["spec"] for r in R]
                tok = sum(x["tokens"] for x in sp)
                alpha = sum(x["accepted"] for x in sp) / max(1, sum(x["examined"] for x in sp))
                row = dict(tag=tagname, gamma=g, draft=d, prompts=len(ids), runs=len(R), S_measured=S["diff"], S_lo=S["ci95"][0], S_hi=S["ci95"][1],
                           accepted_examined=alpha, accepted_proposed=sum(x["accepted"] for x in sp) / max(1, sum(x["proposed"] for x in sp)),
                           accepted_prefix=st.mean([a for x in sp for a in x["accepted_prefix"]] or [0]),
                           target_passes_per_token=sum(x["target_passes"] for x in sp) / tok,
                           target_only_passes_per_token=sum(r["target"]["target_passes"] for r in R) / sum(r["target"]["tokens"] for r in R),
                           draft_forwards_per_token=sum(x["draft_forwards"] for x in sp) / tok,
                           tokens_per_s_spec=st.mean(tps_s), tokens_per_s_target=st.mean(tps_t),
                           latency_spec_s=st.mean(x["total_s"] for x in sp), latency_target_s=st.mean(r["target"]["total_s"] for r in R),
                           mean_tokens=tok / len(sp), eos_frac=st.mean(x["eos"] for x in sp), trunc_frac=st.mean(x["truncated"] for x in sp),
                           peak_GB_spec=max(x["peak_GB"] for x in sp), peak_GB_target=max(r["target"]["peak_GB"] for r in R))
                if g in iso:
                    cost = iso[g]["costs"]["256"]
                    t = st.median(cost["target_step"])
                    c = st.median(cost[f"draft_step_{d}"]) / t if f"draft_step_{d}" in cost else st.median(cost["draft_step_original"]) / t
                    v = st.median(cost["target_verify"]) / t
                    row.update(c=c, v=v, S_hat=(1 + sum(alpha ** j for j in range(1, g + 1))) / (g * c + v), breakeven_alpha=breakeven(g, c, v))
                if tagname == "main" and d != "original" and g in base:
                    row["accept_vs_original"] = paired(lambda idx: np.mean(np.array(ae)[idx]),
                                                       lambda idx: np.mean(np.array([base[g][i] for i in ids])[idx]), len(ids))
                summary.append(row)
                if tagname == "main":
                    keys = ("prefill", "draft", "verify", "accept", "cache")
                    comp = {k: st.mean(x["times"].get(k, 0) for x in sp) for k in keys}
                    tot = st.mean(x["total_s"] for x in sp)
                    decomp.append(dict(gamma=g, draft=d, total_s=tot, **{k + "_s": v for k, v in comp.items()},
                                       host_s=tot - sum(comp.values()), rounds=st.mean(x["rounds"] for x in sp)))
                    for dom in ("math", "familiar", "shifted"):
                        D = [r for r in R if r["domain"] == dom]
                        dsp = [r["spec"] for r in D]
                        domain.append(dict(gamma=g, draft=d, domain=dom,
                                           accepted_examined=sum(x["accepted"] for x in dsp) / max(1, sum(x["examined"] for x in dsp)),
                                           S_measured=st.mean(r["target"]["total_s"] / r["spec"]["total_s"] for r in D),
                                           target_passes_per_token=sum(x["target_passes"] for x in dsp) / sum(x["tokens"] for x in dsp),
                                           mean_tokens=st.mean(x["tokens"] for x in dsp), eos_frac=st.mean(x["eos"] for x in dsp),
                                           bank_accept=align.get(("teacher_pure_t1", d, "1-64", dom, "all"), {}).get("accept")))
                    for lo, hi in ((1, 16), (17, 32), (33, 64)):
                        D = [r for r in R if lo <= r["spec"]["tokens"] <= hi]
                        if D:
                            dsp = [r["spec"] for r in D]
                            lengths.append(dict(gamma=g, draft=d, bin=f"{lo}-{hi}", runs=len(D),
                                                accepted_examined=sum(x["accepted"] for x in dsp) / max(1, sum(x["examined"] for x in dsp)),
                                                S_measured=st.mean(r["target"]["total_s"] / r["spec"]["total_s"] for r in D)))
    for r in summary:
        if "accept_vs_original" in r:
            a = r.pop("accept_vs_original"); r.update(dacc=a["diff"], dacc_lo=a["ci95"][0], dacc_hi=a["ci95"][1])
    write_csv(out / "t3_spec.csv", summary); write_csv(out / "t3_decomp.csv", decomp)
    write_csv(out / "t3_domain.csv", domain); write_csv(out / "t3_lengths.csv", lengths)
    cont = {}
    for i in CONT_IDS:
        R = [r for r in rows if r["tag"] == "main" and r["gamma"] == 4 and r["rep"] == 0 and r["id"] == i]
        if R:
            cont[i] = dict(target=R[0]["target"]["out"], **{r["draft"]: r["spec"]["out"] for r in R})
    write_json(out / "t3_continuations_ids.json", cont)
    return summary


def quality(res, out):
    p = res / "quality" / "quality.jsonl"
    if not p.exists():
        return
    rows = read_jsonl(p)
    tab = []
    for d in DRAFTS:
        for dom in ("math", "familiar", "shifted"):
            R = [r for r in rows if r["draft"] == d and r["domain"] == dom]
            tab.append(dict(draft=d, domain=dom, n=len(R), correct=st.mean(r["correct"] for r in R),
                            truncated=st.mean(r["truncated"] for r in R),
                            unextractable=st.mean(r["unextractable"] for r in R) if dom == "math" else None,
                            compliant=st.mean(r["compliant"] for r in R) if dom != "math" else None,
                            mean_tokens=st.mean(r["tokens"] for r in R)))
    write_csv(out / "t3_quality.csv", tab)


def deployment(out, train_rows, summary):
    if not train_rows or not summary:
        return
    res = []
    for t in train_rows:
        for g in (2, 4):
            s = next((r for r in summary if r["tag"] == "main" and r["gamma"] == g and r["draft"] == t["draft"]), None)
            if s:
                saved = s["latency_target_s"] - s["latency_spec_s"]
                res.append(dict(draft=t["draft"], gamma=g, training_cost_s=t["total_s"], saved_per_request_s=saved,
                                requests_to_amortize=t["total_s"] / saved if saved > 0 else "never"))
    write_csv(out / "t3_breakeven.csv", res)


def bank_vs_measured(out, summary, align, plt):
    pts = []
    for r in summary:
        if r["tag"] == "main":
            b = align.get(("teacher_pure_t1", r["draft"], "1-64", "all", "all"))
            if b:
                pts.append((r["gamma"], r["draft"], b["accept"], r["accepted_examined"]))
    write_json(out / "t3_bank_vs_measured.json", pts)
    if pts:
        fig, ax = plt.subplots(1, 1, figsize=(2.8, 2.2))
        for g, mk in ((2, "o"), (4, "s")):
            P = [p for p in pts if p[0] == g]
            ax.scatter([p[2] * 100 for p in P], [p[3] * 100 for p in P], marker=mk, s=14, label=f"$\\gamma={g}$")
        lo = min(min(p[2], p[3]) for p in pts) * 100 - 2; hi = max(max(p[2], p[3]) for p in pts) * 100 + 2
        ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.7, ls=":")
        ax.set_xlabel("bank expected acceptance (%)"); ax.set_ylabel("measured accepted/examined (%)")
        ax.legend(frameon=False)
        fig.tight_layout(pad=0.3); fig.savefig(out / "t3_bank_vs_measured.pdf", bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/task3")
    a = ap.parse_args()
    res = pathlib.Path(a.res); out = res / "analysis"; out.mkdir(parents=True, exist_ok=True)
    plt = plt_style()
    tr = training(res, out, plt)
    al = alignment(res, out)
    sm = spec(res, out, al)
    quality(res, out)
    deployment(out, tr, sm)
    bank_vs_measured(out, sm or [], al, plt)
    print("task3 analysis done")


if __name__ == "__main__":
    main()

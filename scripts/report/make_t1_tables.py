"""Build the Task 1 LaTeX tables from results/task1 (read-only). Run from repo root."""
import gzip, json, statistics as st
from pathlib import Path

R = Path("results/task1"); T = Path("report/tables"); T.mkdir(parents=True, exist_ok=True)
C = {p.stem: json.load(open(p)) for p in (R / "conditions").glob("*.json")}
B = json.load(open(R / "analysis/bootstrap.json"))
NAMES = {"fp16": "FP16", "P2_2of4": "Wanda 2:4"}


def name(c):
    if c in NAMES:
        return NAMES[c]
    m, t = c.split("_")
    return f"{m} {t[1:]}\\%" if t.startswith("s") else (f"{m} INT{t[1:]}" if t.startswith("b") else f"{m} {t.upper()}")


def sci(x):
    m, e = f"{abs(x):.1e}".split("e")
    return f"${'-' if x < 0 else ''}{m}{{\\times}}10^{{{int(e)}}}$"


def ppl(x):
    return sci(x) if x >= 1e4 else (f"{x:,.0f}" if x >= 1000 else (f"{x:.1f}" if x >= 100 else f"{x:.2f}"))


def signed(x, d=2):
    s = f"{abs(x):,.{d}f}"
    return f"+{s}" if x > 0 else (f"$-${s}" if x < 0 else s)


def diag(c):
    return C[c].get("hellaswag_diag", C[c]["hellaswag"])


ORDER = ["fp16", "P1_s25", "P2_s25", "P1_s50", "P2_s50", "P3_s50", "P2_2of4", "P1_s75", "P2_s75", "P3_s75",
         "Q1_b8", "Q2_b8", "Q1_b4", "Q2_b4", "Q3_int4", "Q1_b3", "Q2_b3", "Q3_int3"]


def stored(c):
    d = C[c]
    return d.get("packed_total_bytes") or d.get("sparse16_bytes") or d["fp16_bytes"]


# Main quality table: 2 clean midrules (after FP16 and between pruning and quantization), full-word headers.
f0 = C["fp16"]; h0 = diag("fp16")["acc_norm"] * (100 if diag("fp16")["acc_norm"] <= 1 else 1)
rows = []
for c in ORDER:
    d = C[c]; h = diag(c)["acc_norm"] * (100 if diag(c)["acc_norm"] <= 1 else 1)
    w, c4 = d["wikitext2"]["ppl"], d["c4val"]["ppl"]
    dd = (lambda x, x0: "" if c == "fp16" else (f" (+{sci(x - x0)})" if x - x0 >= 1e4 else f" ({signed(x - x0, 2 if abs(x - x0) < 100 else 0)})"))
    e = d["layer_error_weighted_rel"]
    m, x = f"{e:.1e}".split("e")
    err = "--" if c == "fp16" else (f"{e:.4f}" if e >= 1e-3 else f"${m}\\times10^{{{int(x)}}}$")
    rows.append(f"{name(c)} & {stored(c) / 1e6:,.1f} & {ppl(w)}{dd(w, f0['wikitext2']['ppl'])} & {ppl(c4)}{dd(c4, f0['c4val']['ppl'])} & "
                f"{h:.1f}{'' if c == 'fp16' else ' (' + signed(h - h0, 1) + ')'} & {err} \\\\")
    if c in ("fp16", "P3_s75"):
        rows.append("\\midrule")
open(T / "t1_quality.tex", "w").write(
    "\\begin{tabular}{lrrrrr}\\toprule Condition & Size (MB) & WikiText-2 PPL & C4 PPL & Normalized accuracy (\\%) & Layer error \\\\ \\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")

# Appendix: mean NLLs (N = 50,000) and full HellaSwag raw + normalized accuracy (2,000 IDs on headline models, 512 on diagnostic).
rows = []
for c in ORDER:
    d = C[c]
    hs = d["hellaswag"]
    bits = "--" if "packed_eligible_bytes" not in d else f"{8 * d['packed_eligible_bytes'] / 1_310_195_712:.2f}"
    rows.append(f"{name(c)} & {bits} & {d['wikitext2']['mean_nll']:.4f} & {d['c4val']['mean_nll']:.4f} & "
                f"{hs['n']:,} & {100 * hs['acc']:.1f} & {100 * hs['acc_norm']:.1f} \\\\")
    if c in ("fp16", "P3_s75"):
        rows.append("\\midrule")
open(T / "t1_nll_hs2k.tex", "w").write(
    "\\begin{tabular}{lrrrrrr}\\toprule & Nominal & WikiText-2 & C4 & HellaSwag & Raw & Normalized \\\\ "
    "Condition & bits & mean NLL & mean NLL & examples & accuracy (\\%) & accuracy (\\%) \\\\ \\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")

# Paired bootstrap table.
PAIRS = [("P2_s50-P1_s50", "P2 $-$ P1, 50\\%"), ("P3_s50-P2_s50", "P3 $-$ P2, 50\\%"),
         ("P3_s75-P2_s75", "P3 $-$ P2, 75\\%"), ("P2_2of4-P2_s50", "2:4 $-$ P2, 50\\%"),
         ("Q2_b4-Q1_b4", "Q2 $-$ Q1, INT4"), ("Q2_b3-Q1_b3", "Q2 $-$ Q1, INT3"),
         ("Q3_int4-Q2_b4", "Q3 $-$ Q2, INT4"), ("Q3_int3-Q2_b3", "Q3 $-$ Q2, INT3")]


def ci(r, d):
    lo, hi = r["ci95"]
    return f"{signed(r['diff'], d)} [{signed(lo, d)}, {signed(hi, d)}]"


rows = []
for k, lab in PAIRS:
    b = B[k]; big = abs(b["wikitext2_ppl"]["diff"]) > 1000; small = abs(b["wikitext2_ppl"]["diff"]) < 0.1
    d = 0 if big else (4 if small else 2)
    rows.append(f"{lab} & {ci(b['wikitext2_ppl'], d)} & {ci(b['c4val_ppl'], d)} & {ci(b['hellaswag_acc_norm_pp'], 2)} \\\\")
open(T / "t1_paired.tex", "w").write(
    "\\begin{tabular}{lrrr}\\toprule Comparison & $\\Delta$ WikiText-2 PPL & $\\Delta$ C4 PPL & $\\Delta$ Normalized accuracy (pp) \\\\ \\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")

# RQ 1.1 per projection type (appendix).
r = json.load(open(R / "rq11_stats.json"))
le = {c: json.load(open(R / f"per_example/{c}.json"))["layer_error"] for c in ["P1_s25", "P1_s50", "P1_s75", "P2_s25", "P2_s50", "P2_s75"]}
PLAB = {"q_proj": "Query", "k_proj": "Key", "v_proj": "Value", "o_proj": "Output", "gate_proj": "Gate", "up_proj": "Up", "down_proj": "Down"}
rows = []
for p in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
    x = [r[f"{i}.{p}"] for i in range(28)]
    e = lambda c: st.mean(le[c][f"{i}.{p}"]["rel"] for i in range(28))
    rows.append(f"{PLAB[p]} & {st.mean(v['spearman_mag_wanda'] for v in x):.3f} & {st.median(v['act_norm_max_over_median'] for v in x):.1f} & "
                f"{100 * st.mean(v['s50']['mag_pruned_on_top1pct_channels'] for v in x):.2f} / {100 * st.mean(v['s50']['wanda_pruned_on_top1pct_channels'] for v in x):.2f} & "
                + " & ".join(f"{st.mean(v[f's{s}']['jaccard_pruned'] for v in x):.2f}" for s in (25, 50, 75)) + " & "
                + " & ".join(f"{e(f'P1_s{s}') / e(f'P2_s{s}'):.2f}" for s in (25, 50, 75)) + " \\\\")
open(T / "t1_rq11.tex", "w").write(
    "\\begin{tabular}{lrrrrrrrrr}\\toprule & & & Top-1\\% zeros & \\multicolumn{3}{c}{Mask overlap} & \\multicolumn{3}{c}{Error ratio P1 / P2} \\\\ "
    "\\cmidrule(lr){5-7}\\cmidrule(lr){8-10} Projection & Spearman $\\rho$ & Max / median & P1 / P2 (\\%) & 25\\% & 50\\% & 75\\% & 25\\% & 50\\% & 75\\% \\\\ \\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")

# Qualitative HellaSwag cases (appendix): 16-case summary + full 4-candidate scores for Examples 0 and 501.
q = json.load(open(R / "analysis/qual_cases.json")); prev = None
CF = ["fp16", "P1_s50", "P2_s50", "P3_s50", "P2_s75", "Q1_b4", "Q2_b4", "Q1_b3"]
rows = []
for case in q:
    lab = case["label"]; cells = []
    for c in CF:
        s = case["configs"][c]["ll_per_char"]; m = s[lab] - max(v for i, v in enumerate(s) if i != lab)
        cells.append(f"{case['configs'][c]['pred_norm']} ({signed(m, 2)})")
    if rows and case["selected_by"] != prev:
        rows.append("\\midrule")
    prev = case["selected_by"]
    rows.append(f"{case['order']} & {lab} & " + " & ".join(cells) + " \\\\")
open(T / "t1_qual.tex", "w").write(
    "\\begin{tabular}{rlllllllll}\\toprule Example & Label & " + " & ".join(name(c) for c in CF) + " \\\\ \\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")

# Full candidate scores for Example 0 (pre-fixed) and Example 501 (largest P2 75% margin drop).
with gzip.open("data/course/data/public_locked/hellaswag_val_locked.jsonl.gz", "rt") as f:
    hs_locked = {json.loads(l)["order"]: json.loads(l)["example"] for l in f}
q_by_order = {case["order"]: case for case in q}
full_rows = []
for ord_id in (0, 501):
    ex = hs_locked[ord_id]; case = q_by_order[ord_id]
    ctx = f"{ex['activity_label']} --- {ex['ctx_a']} {ex['ctx_b'].capitalize()}"
    full_rows.append(f"\\multicolumn{{10}}{{@{{}}p{{0.96\\textwidth}}@{{}}}}{{\\textit{{Example {ord_id} (correct ending {case['label']}).}} {ctx}}} \\\\")
    for idx_e, ending in enumerate(ex["endings"]):
        scores = " & ".join(f"{case['configs'][c]['ll_per_char'][idx_e]:.2f}".replace("-", "$-$") for c in CF)
        mark = "$^{\\star}$" if idx_e == case["label"] else ""
        short_end = ending if len(ending) <= 44 else ending[:41].rsplit(" ", 1)[0] + "\\dots"
        full_rows.append(f"{idx_e}{mark} & {short_end} & {scores} \\\\")
    if ord_id == 0:
        full_rows.append("\\midrule")
open(T / "t1_qual_full.tex", "w").write(
    "\\begin{tabular}{rlrrrrrrrr}\\toprule Ending & Candidate text & " + " & ".join(name(c) for c in CF) + " \\\\ \\midrule\n"
    + "\n".join(full_rows) + "\n\\bottomrule\\end{tabular}\n")

# Resources: same-session timing.
tp = R / "timing_same_session.json"
if tp.exists():
    t = json.load(open(tp)); runs = {}
    for x in t["runs"]:
        runs.setdefault(x["name"], []).append(x)
    rows = []
    for c in ORDER:
        x = runs[c][1:] if c == "fp16" else runs[c]
        md = lambda k: st.median([v for y in x for v in y[k]])
        comp = "--" if c == "fp16" else f"{C[c]['compress_seconds']:.1f}"
        rows.append(f"{name(c)} & {stored(c) / 1e6:,.1f} & {comp} & {md('prefill_512_ms'):.1f} & {md('prefill_2048_ms'):.1f} & "
                    f"{md('decode_64_ms'):,.0f} & {max(y['prefill_2048_peak_alloc_bytes'] for y in x) / 1e9:.2f} \\\\")
        if c in ("fp16", "P3_s75"):
            rows.append("\\midrule")
    open(T / "t1_resources.tex", "w").write(
        "\\begin{tabular}{lrrrrrr}\\toprule Condition & Size (MB) & Build (s) & Prefill 512 (ms) & Prefill 2,048 (ms) & Decode 64 (ms) & Peak (GB) \\\\ \\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")

# Per-block sensitivity and allocation (appendix).
g = json.load(open(R / "owl_dev_grid.json")); pr = json.load(open(R / "q3_probes.json"))["delta"]
al = json.load(open(R / "allocations.json"))
lod = g["lod"]["7"] if isinstance(g["lod"], dict) else g["lod"]
rows = []
for l in range(28):
    d = pr[str(l)]
    rows.append(f"{l} & {100 * lod[l]:.2f} & " + " & ".join(f"{1000 * d[b]:.2f}".replace("-0.00", "0.00") for b in ("2", "3", "4", "8")).replace("-", "$-$")
                + f" & {100 * al['P3']['s50']['s_l'][l]:.1f} & {100 * al['P3']['s75']['s_l'][l]:.1f} \\\\")
open(T / "t1_blocks.tex", "w").write(
    "\\begin{tabular}{rrrrrrrr}\\toprule & & \\multicolumn{4}{c}{Probe NLL increase $\\Delta_{\\ell,b}$ ($10^{-3}$ nats)} & \\multicolumn{2}{c}{P3 sparsity $S_\\ell$ (\\%)} \\\\ "
    "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8} Block $\\ell$ & Outliers $D_\\ell$ (\\%) & 2 bits & 3 bits & 4 bits & 8 bits & 50\\% & 75\\% \\\\ \\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")


def hs(c):
    return {x["order"]: x for x in json.load(open(R / f"per_example/{c}.json"))["hellaswag"]}


def margin(x):
    s = [l / c for l, c in zip(x["ll"], x["chars"])]; y = x["label"]
    return s[y] - max(v for i, v in enumerate(s) if i != y)


rows = []
for a_, b_, lab in (("P2_s50", "P3_s50", "P3 $-$ P2, 50\\%"), ("P2_s75", "P3_s75", "P3 $-$ P2, 75\\%"), ("Q1_b3", "Q2_b3", "Q2 $-$ Q1, INT3")):
    a, b = hs(a_), hs(b_); O = [o for o in b if o in a]
    shift = st.mean(sum(b[o]["ll"]) / sum(b[o]["chars"]) - sum(a[o]["ll"]) / sum(a[o]["chars"]) for o in O)
    dm = st.mean(margin(b[o]) - margin(a[o]) for o in O)
    ch = [o for o in O if a[o]["pred_norm"] != b[o]["pred_norm"]]
    gain = sum(b[o]["pred_norm"] == b[o]["label"] for o in ch); lost = sum(a[o]["pred_norm"] == a[o]["label"] for o in ch)
    rows.append(f"{lab} & {len(O):,} & {signed(shift, 4)} & {signed(dm, 5)} & {st.median(abs(margin(a[o])) for o in O):.3f} & {len(ch)} & {gain} & {lost} \\\\")
open(T / "t1_decisions.tex", "w").write(
    "\\begin{tabular}{lrrrrrrr}\\toprule Comparison & Examples & Mean shift & Gap change & Median gap & Changed & Gained & Lost \\\\ \\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
print("Task 1 tables written:", sorted(p.name for p in T.glob("t1_*.tex")))

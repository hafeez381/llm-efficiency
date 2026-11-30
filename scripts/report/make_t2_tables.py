"""Build the Task 2 LaTeX tables from results/task2 (read-only). Run from repo root."""
import csv, json, re, statistics as st
from pathlib import Path

R = Path("results/task2"); A = R / "analysis"; T = Path("report/tables"); T.mkdir(parents=True, exist_ok=True)


def rows(name):
    return list(csv.DictReader(open(A / name)))


def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def num(x, d=1):
    return f"{x:,.{d}f}"


def signed(x, d):
    s = f"{abs(x):,.{d}f}"
    return f"+{s}" if x > 0 else (f"$-${s}" if x < 0 else s)


def write(name, header, body):
    open(T / name, "w").write(f"\\begin{{tabular}}{{{header[0]}}}\\toprule {header[1]} \\\\ \\midrule\n" + "\n".join(body) + "\n\\bottomrule\\end{tabular}\n")


# Part A, appendix: every operator at 8,192 tokens in FP16, including reserved memory and unsupported backend.
ops = rows("t2a_operators.csv")
bench_raw = { (c["op"], c["dtype"], str(c["L"])): c for c in json.load(open(R / "attn/bench.json"))["cells"] }
NAMES = [("dense", "Dense"), ("tiled_256", "Tiled, 256-token blocks"), ("tiled_128", "Tiled, 128-token blocks"), ("tiled_64", "Tiled, 64-token blocks"),
         ("sdpa_default", "SDPA, default dispatch"), ("sdpa_efficient", "SDPA, memory-efficient"), ("sdpa_math", "SDPA, math"),
         ("sdpa_flash", "SDPA, FlashAttention")]
body = []
for op, label in NAMES:
    x = next(r for r in ops if r["op"] == op and r["dtype"] == "float16" and r["L"] == "8192")
    if x["status"] != "ok":
        body.append(f"{label} & \\multicolumn{{6}}{{l}}{{Unsupported on the T4 at every length and precision.}} \\\\")
        continue
    res_mb = bench_raw[(op, "float16", "8192")]["fwdbwd_peak"]["peak_reserved"] / 1e6
    body.append(f"{label} & {sci(float(x['out_max_abs']))} & {num(float(x['fwd_ms']))} & {num(float(x['fwdbwd_ms']))} & "
                f"{num(float(x['fwd_extra_MB']))} & {num(float(x['fwdbwd_extra_MB']))} & {num(res_mb)} \\\\")
write("t2_ops.tex", ("lrrrrrr", "& & \\multicolumn{2}{c}{Latency (ms)} & \\multicolumn{2}{c}{Extra allocated (MB)} & Peak reserved \\\\ "
                                "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6} Operator & Output error & Forward & Forward + backward & Forward & Forward + backward & (MB)"), body)

# Part A, appendix: maximum output and gradient error by dtype and length.
body = []
for L in ("256", "512", "1024", "2048", "4096", "8192"):
    cells = []
    for dt in ("float32", "float16"):
        ok = [r for r in ops if r["dtype"] == dt and r["L"] == L and r["status"] == "ok" and r["op"] != "dense" and r["out_max_abs"]]
        cells += [sci(max(float(r["out_max_abs"]) for r in ok)), sci(max(float(r["grad_max_abs"]) for r in ok))]
    d16 = next(r for r in ops if r["dtype"] == "float16" and r["L"] == L and r["op"] == "dense")
    body.append(f"{int(L):,} & " + " & ".join(cells) + f" & {sci(float(d16['out_max_abs']))} \\\\")
write("t2_errors.tex", ("rrrrrr", "& \\multicolumn{2}{c}{FP32, tiled and SDPA} & \\multicolumn{2}{c}{FP16, tiled and SDPA} & FP16 dense \\\\ "
                                  "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5} Length & Output & Gradient & Output & Gradient & Output"), body)

# Part B, appendix: test accuracy by mechanism, K and regime.
acc = rows("t2b_accuracy.csv")
SHOW = [("dense", "mixed"), ("dense", "near"), ("window", "near"), ("window", "mixed"), ("linear", "mixed"), ("dilated", "mixed"), ("delta", "mixed")]
LAB = {"dense": "Dense", "window": "Window", "linear": "Linear", "dilated": "Dilated", "delta": "Delta rule"}
body = []
for attn, g in SHOW:
    for K in (4, 8, 16):
        v = {r["test_regime"]: r for r in acc if r["attn"] == attn and r["train_regime"] == g and r["train_K"] == str(K)
             and r["test_K"] == str(K) and r["test_mask"] == "False"}
        if not v:
            continue

        def cell(reg):
            x = v[reg]; m, lo, hi = (100 * float(x[k]) for k in ("mean", "min", "max"))
            return f"{m:.1f}" + (f" [{lo:.1f}, {hi:.1f}]" if hi - lo > 1 else "")
        body.append(f"{LAB[attn]} & {g.capitalize()} & {K} & {cell('near')} & {cell('far')} & {cell('mixed')} \\\\")
    body.append("\\midrule")
body = body[:-1]
write("t2_recall.tex", ("llrlll", "Attention & Training regime & $K$ & Near & Far & Mixed"), body)

# Part B, appendix: test-time window mask on trained dense models, against trained window models.
body = []
for g, K in (("mixed", 4), ("mixed", 8), ("mixed", 16), ("near", 16)):
    for mask in ("False", "True"):
        v = {r["test_regime"]: 100 * float(r["mean"]) for r in acc if r["attn"] == "dense" and r["train_regime"] == g and r["train_K"] == str(K)
             and r["test_K"] == str(K) and r["test_mask"] == mask}
        body.append(f"Dense, {g}, $K={K}$ & {'Test-time window.' if mask == 'True' else 'None.'} & {v['near']:.1f} & {v['far']:.1f} & {v['mixed']:.1f} \\\\")
for K in (4, 8, 16):
    v = {r["test_regime"]: 100 * float(r["mean"]) for r in acc if r["attn"] == "window" and r["train_regime"] == "near" and r["train_K"] == str(K)
         and r["test_K"] == str(K) and r["test_mask"] == "False"}
    body.append(f"Window, near, $K={K}$ & Trained window. & {v['near']:.1f} & {v['far']:.1f} & {v['mixed']:.1f} \\\\")
write("t2_mask.tex", ("llrrr", "Model & Mask & Near & Far & Mixed"), body)

# Part B, appendix: theoretical and measured operator cost.
sw = json.load(open(R / "mqar" / "sweep.json"))
runs = {(r["attn"], r["train_regime"], r["train_K"]): r for r in rows("t2b_runs.csv")}
theory = {"dense": ("32,896", "16,384"), "window": ("14,368", "4,096"), "dilated": ("8,320 / 14,368", "16,192 / 4,096"),
          "linear": ("All.", "1,056"), "delta": ("All.", "1,056")}
body = []
for op in ("dense", "window", "dilated", "linear", "delta"):
    m = {r["T"]: r for r in sw["rows"] if r["op"] == op}
    tr = runs[(op, "mixed", "16")]
    body.append(f"{LAB[op]} & {theory[op][0]} & {theory[op][1]} & {st.median(m[1024]['ms']):.1f} & {st.median(m[8192]['ms']):.1f} & "
                f"{m[8192]['extra_peak_bytes'] / 1e6:,.0f} & {float(tr['train_s']):,.0f} \\\\")
write("t2_cost.tex", ("lrrrrrr", "& Pairs per head & State per head & \\multicolumn{2}{c}{Forward (ms)} & Memory & Training \\\\ "
                                 "\\cmidrule(lr){4-5} Attention & ($T=256$) & (elements) & 1,024 & 8,192 & (MB) & (s)"), body)

# Part C, main: matched-budget table with full-word headers.
LABC = {"fp16": "FP16 reference", "sink_recent": "Sink + recent eviction", "question": "Question-aware eviction",
        "int4_tw": "INT4, token-wise keys", "int4_cw": "INT4, channel-wise keys", "hybrid": "Hybrid FP16 + INT2"}
SHORT = {"fp16": "FP16", "sink_recent": "Sink + recent", "question": "Question-aware", "int4_tw": "INT4 token-wise",
         "int4_cw": "INT4 channel-wise", "hybrid": "Hybrid"}
body = []
for r in rows("t2c_main.csv"):
    f = lambda k, d: "--" if r.get(k) in (None, "") else f"{float(r[k]):.{d}f}"
    kl = "0" if r["method"] == "fp16" else f"{float(r['kl_first']):.4f}"
    body.append(f"{SHORT[r['method']]} & {f('em', 1)} & {float(r['gold_nll']):.4f} & {kl} & {f('evidence_retained', 1)} & "
                f"{float(r['bytes_MB']):.1f} & {100 * float(r['fraction_of_fp16']):.1f} & {f('recon_rel_K', 3)} & {f('recon_rel_V', 3)} \\\\")
write("t2_kv.tex", ("lrrrrrrrr", "& Exact & Answer & Logit & Evidence & Packed & Share of & Key & Value \\\\ "
                                 "Method & match (\\%) & NLL & KL & kept (\\%) & (MB) & FP16 (\\%) & error & error"), body)

# Part C, appendix: breakdown by length, position and distractors.
bd = rows("t2c_breakdown.csv")
order = ["sink_recent", "question", "int4_tw", "int4_cw", "hybrid"]
body = []
for factor, levels, lab in (("target_tokens", ["2048", "4096"], "Length"), ("position", ["start", "middle", "end"], "Position"),
                            ("distractors", ["0", "2", "8"], "Distractors")):
    for lv in levels:
        v = {r["method"]: r for r in bd if r["factor"] == factor and r["level"] == lv}
        body.append(f"{lab} {lv} & " + " & ".join(f"{float(v[m]['em']):.1f}" for m in order) + " \\\\")
write("t2_breakdown.tex", ("lrrrrr", "Cell (60 or 90 prompts) & Sink + recent & Question-aware & INT4 token & INT4 channel & Hybrid"), body)

# Part C, appendix: paired bootstrap differences.
bs = json.load(open(A / "t2c_bootstrap.json"))
PAIRS = [("question-sink_recent", "Question $-$ sink + recent"), ("int4_cw-int4_tw", "INT4 channel $-$ token"),
         ("hybrid-question", "Hybrid $-$ question"), ("hybrid-int4_cw", "Hybrid $-$ INT4 channel"),
         ("int4_cw-question", "INT4 channel $-$ question"), ("sink_recent-fp16", "Sink + recent $-$ FP16")]
ci = lambda x, d: f"{signed(x['diff'], d)} [{signed(x['ci95'][0], d)}, {signed(x['ci95'][1], d)}]"
write("t2_paired.tex", ("lrrr", "Comparison & Exact match (pp) & Answer NLL & Logit KL"),
      [f"{lab} & {ci(bs[k]['em_pp'], 1)} & {ci(bs[k]['gold_nll'], 3)} & {ci(bs[k]['kl_first'], 3)} \\\\" for k, lab in PAIRS])

# Part C, appendix: packed encode/decode benchmark.
body = []
for r in rows("t2c_bench.csv"):
    body.append(f"{LABC[r['method']].replace(' reference', '')} & {r['batch']} & {int(r['L']):,} & {int(r['serialized_bytes']) / 1e6:,.1f} & "
                + ("--" if r["method"] == "fp16" else f"{float(r['pack_ms']):.1f}") + " & " + ("--" if r["method"] == "fp16" else f"{float(r['unpack_ms']):.1f}")
                + f" & {float(r['decode_step_ms']):.1f} \\\\")
write("t2_bench.tex", ("lrrrrrr", "Cache & Batch & Tokens & Size (MB) & Pack (ms) & Unpack (ms) & Step (ms)"), body)

# Part C, appendix: answers on the 6 fixed aligned prompts.
al = rows("t2c_aligned.csv")
ids = sorted({r["id"] for r in al})
body = []
for i in ids:
    v = {r["method"]: r for r in al if r["id"] == i}
    def ans(m):
        o = v[m]["output"]; c = re.search(r"\d{5}", o)
        return (c.group(0) if c else "No code.") + ("" if v[m]["correct"] == "True" else "$^{\\times}$")
    body.append(f"{i.replace('KV-', '')} & " + " & ".join(ans(m) for m in ["fp16"] + order) + " \\\\")
write("t2_aligned.tex", ("lllllll", "Prompt & FP16 & Sink + recent & Question-aware & INT4 token & INT4 channel & Hybrid"), body)

# Part C, appendix: systems cost per method and length, including live cache size (context + suffix/decode extra).
kv = [json.loads(l) for l in open(R / "kv" / "main.jsonl")]
body = []
for t in (2048, 4096):
    for m in ["fp16"] + order:
        v = [r for r in kv if r["method"] == m and r["target_tokens"] == t]
        md = lambda k: st.median(r[k] for r in v)
        score = "--" if not any(r["score_ms"] for r in v) else f"{st.median(r['score_ms'] for r in v):.0f}"
        body.append(f"{SHORT[m]} & {min(r['context_tokens'] for r in v):,}--{max(r['context_tokens'] for r in v):,} & {md('prefill_ms'):,.0f} & {score} & "
                    f"{st.median(r['decode_ms'] / max(1, r['new_tokens']) for r in v):.1f} & {st.mean(r['bytes'] for r in v) / 1e6:.1f} & "
                    f"{st.mean(r['live_total_bytes'] for r in v) / 1e6:.1f} & {st.mean(r['allocated_cache_bytes'] for r in v) / 1e6:.1f} & "
                    f"{md('prefill_peak') / 1e9:.2f} & {md('peak_allocated') / 1e9:.2f} \\\\")
    body.append("\\midrule")
write("t2_systems.tex", ("llrrrrrrrr", "& Context & Prefill & Scoring & Decode & Packed & Live & Allocated & Prefill & Decode \\\\ "
                                       "Cache & (tokens) & (ms) & (ms) & (ms/token) & (MB) & (MB) & (MB) & peak (GB) & peak (GB)"), body[:-1])

# Part B, appendix: dilated and other far accuracy by (distance - 1) mod 4.
cells = rows("t2b_test_cells.csv")
body = []
for attn, K in (("dilated", 4), ("dilated", 16), ("dense", 4), ("linear", 4)):
    v = [c for c in cells if c["attn"] == attn and c["train_regime"] == "mixed" and c["train_K"] == str(K) and c["test_K"] == str(K)
         and c["test_regime"] == "far" and c["test_mask"] == "False"]
    body.append(f"{LAB[attn]}, $K={K}$ & " + " & ".join(f"{100 * st.mean(float(c[f'far_mod{j}']) for c in v):.1f}" for j in range(4)) + " \\\\")
write("t2_dilated.tex", ("lrrrr", "& \\multicolumn{4}{c}{$(\\text{distance}-1)\\bmod 4$} \\\\ \\cmidrule(lr){2-5} Model & 0 & 1 & 2 & 3"), body)
print("Task 2 tables written:", sorted(p.name for p in T.glob("t2_*.tex")))

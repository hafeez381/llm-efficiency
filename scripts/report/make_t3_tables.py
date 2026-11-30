"""Build the Task 3 LaTeX tables from results/task3 (read-only). Run from repo root."""
import csv, json, statistics as st
from pathlib import Path

R = Path("results/task3"); A = R / "analysis"; T = Path("report/tables"); T.mkdir(parents=True, exist_ok=True)
LAB = {"original": "Original", "off_policy_6304": "Off-policy 6304", "off_policy_6305": "Off-policy 6305",
       "on_policy_6304": "On-policy 6304", "on_policy_6305": "On-policy 6305"}
DR = list(LAB)
SH = {"original": "Original", "off_policy_6304": "Off 6304", "off_policy_6305": "Off 6305", "on_policy_6304": "On 6304", "on_policy_6305": "On 6305"}


def rows(name):
    return list(csv.DictReader(open(A / name)))


def write(name, spec, header, body):
    open(T / name, "w").write(f"\\begin{{tabular}}{{{spec}}}\\toprule {header} \\\\ \\midrule\n" + "\n".join(body) + "\n\\bottomrule\\end{tabular}\n")


def sg(x, d):
    x = float(x); s = f"{abs(x):.{d}f}"
    return f"+{s}" if x > 0 else (f"$-${s}" if x < 0 else s)


F = lambda x, d=2: f"{float(x):.{d}f}"

# Main: speculative execution per draft and gamma (full-word headers).
sp = rows("t3_spec.csv")
body = []
for g in ("2", "4"):
    for d in DR:
        r = next(x for x in sp if x["tag"] == "main" and x["gamma"] == g and x["draft"] == d)
        dacc = "--" if d == "original" else f"{sg(100 * float(r['dacc']), 1)} [{sg(100 * float(r['dacc_lo']), 1)}, {sg(100 * float(r['dacc_hi']), 1)}]"
        body.append(f"{g} & {SH[d]} & {100 * float(r['accepted_examined']):.1f} & {dacc} & {100 * float(r['accepted_proposed']):.1f} & "
                    f"{F(r['accepted_prefix'])} & {F(r['target_passes_per_token'], 3)} & {F(r['c'])} & {F(r['S_hat'])} & "
                    f"{F(r['S_measured'])} [{F(r['S_lo'])}, {F(r['S_hi'])}] \\\\")
    body.append("\\midrule")
write("t3_spec.tex", "llrlrrrrrl",
      "& & Examined & Gain over & Proposed & Accepted & Passes & Cost & Predicted & Measured \\\\ "
      "$\\gamma$ & Draft & (\\%) & original (pp) & (\\%) & prefix & per token & ratio $c$ & $\\hat S_\\gamma$ & $S_\\gamma$", body[:-1])

# Appendix: time decomposition per round phase.
body = []
for r in rows("t3_decomp.csv"):
    tot = float(r["total_s"])
    body.append(f"{r['gamma']} & {LAB[r['draft']]} & {tot:.3f} & {float(r['prefill_s']):.3f} & {float(r['draft_s']):.3f} & {float(r['verify_s']):.3f} & "
                f"{float(r['accept_s']) * 1e3:.1f} & {float(r['cache_s']) * 1e3:.1f} & {float(r['rounds']):.1f} \\\\")
write("t3_decomp.tex", "llrrrrrrr", "$\\gamma$ & Draft & Total (s) & Prefill (s) & Draft (s) & Verify (s) & Accept (ms) & Cache (ms) & Rounds", body)

# Appendix: workload breakdown + output-length bins (using 'Accepted (%)' in full words, never 'Acc. (%)').
dom = rows("t3_domain.csv")
lens = rows("t3_lengths.csv")
body = []
for g in ("2", "4"):
    for d in DR:
        v = {x["domain"]: x for x in dom if x["gamma"] == g and x["draft"] == d}
        lv = {x["bin"]: x for x in lens if x["gamma"] == g and x["draft"] == d}
        body.append(f"{g} & {SH[d]} & "
                    + " & ".join(f"{100 * float(v[k]['accepted_examined']):.1f} & {F(v[k]['S_measured'])}" for k in ("math", "familiar", "shifted"))
                    + " & " + " & ".join(f"{100 * float(lv[b]['accepted_examined']):.1f}" for b in ("1-16", "17-32", "33-64")) + " \\\\")
write("t3_domain.tex", "llrrrrrrrrr",
      "& & \\multicolumn{2}{c}{Math} & \\multicolumn{2}{c}{Familiar} & \\multicolumn{2}{c}{Shifted} & \\multicolumn{3}{c}{Accepted (\\%) by output length} \\\\ "
      "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-11} "
      "$\\gamma$ & Draft & Accepted (\\%) & $S_\\gamma$ & Accepted (\\%) & $S_\\gamma$ & Accepted (\\%) & $S_\\gamma$ & 1--16 & 17--32 & 33--64", body)

# Appendix: fixed-64 diagnostic and unmerged adapter (full-word headers).
body = []
for tag, lab in (("fixed64", "Fixed 64, EOS ignored"), ("unmerged", "Unmerged adapter")):
    for r in sp:
        if r["tag"] == tag:
            body.append(f"{lab} & {r['gamma']} & {LAB[r['draft']]} & {100 * float(r['accepted_examined']):.1f} & {F(r['tokens_per_s_spec'], 1)} & "
                        f"{F(r['tokens_per_s_target'], 1)} & {F(r['S_measured'])} [{F(r['S_lo'])}, {F(r['S_hi'])}] \\\\")
write("t3_fixed.tex", "lllrrrl", "Run & $\\gamma$ & Draft & Accepted (\\%) & Speculative (tokens/s) & Target (tokens/s) & Measured $S_\\gamma$", body)

# Appendix: distillation cost and loss per run.
mc = json.load(open(R / "spec" / "merge_check.json"))
body = []
for r in rows("t3_train.csv"):
    d = r["draft"]
    body.append(f"{SH[d]} & {r['updates']} & {r['presentations']} & {F(r['first_loss'], 3)} & {F(r['final_loss'], 3)} & {float(r['teacher_generation_s']):.0f} & "
                f"{float(r['teacher_scoring_s']):.0f} & {float(r['student_rollout_s']):,.0f} & {float(r['student_update_s']):.0f} & {mc[d]['merge_s']:.1f} & {F(r['peak_GB'])} \\\\")
write("t3_train.tex", "lrrrrrrrrrr",
      "& & & First & Last & Target & Scoring & Rollouts & Updates & Merge & Peak \\\\ "
      "Run & Updates & Responses & KL & KL & generation (s) & (s) & (s) & (s) & (s) & (GB)", body)

# Appendix: standalone accuracy at caps 512 / 32.
q = rows("t3_quality.csv")
body = []
for d in DR:
    v = {x["domain"]: x for x in q if x["draft"] == d}
    m = v["math"]
    body.append(f"{LAB[d]} & {100 * float(m['correct']):.1f} & {100 * float(m['truncated']):.1f} & " +
                " & ".join(f"{100 * float(v[k]['correct']):.1f} & {100 * float(v[k]['compliant']):.1f}" for k in ("familiar", "shifted")) + " \\\\")
write("t3_quality.tex", "lrrrrrr", "& \\multicolumn{2}{c}{Math} & \\multicolumn{2}{c}{Familiar} & \\multicolumn{2}{c}{Shifted} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7} "
      "Draft & Correct & Truncated & Correct & Exact form & Correct & Exact form", body)

# Appendix: chi-square table of the 27 joint sequences (no vertical bars '|', full-word 'Sequence').
c = json.load(open(R / "chi2.json"))
good, bad = c["correct"]["table"], c["wrong_residual"]["table"]
body = []
for i in range(0, 27, 3):
    body.append(" & ".join(f"{g['seq']} & {g['joint']:.4f} & {g['observed']:,} & {b['observed']:,}" for g, b in zip(good[i:i + 3], bad[i:i + 3])) + " \\\\")
write("t3_chi2.tex", "lrrrlrrrlrrr",
      " & ".join(["Sequence & $P$ & Correct & Wrong"] * 3) + " \\\\ \\cmidrule(lr){1-4}\\cmidrule(lr){5-8}\\cmidrule(lr){9-12}", body)
# fix double midrule from write()
txt = open(T / "t3_chi2.tex").read().replace("\\\\ \\midrule\n", "\n")
open(T / "t3_chi2.tex", "w").write(txt)

# Alignment tables: include Forward KL, Reverse KL, and Expected acceptance across all banks.
if (A / "t3_align.csv").exists():
    al = {(r["bank"], r["draft"], r["span"], r["domain"], r["bin"]): r for r in rows("t3_align.csv")}
    get = lambda b, d, k, span="1-64", dom="all", bn="all": float(al[(b, d, span, dom, bn)][k])
    SB = {"off": ["student_off_policy_6304", "student_off_policy_6305"], "on": ["student_on_policy_6304", "student_on_policy_6305"]}
    body = []
    for d in DR:
        cells = [f"{100 * get(b, d, 'accept'):.1f}" for b in ("teacher_pure_t1", "original_draft", "exact_spec_original_gamma4")]
        cells += [f"{100 * st.mean(get(b, d, 'accept') for b in SB[k]):.1f}" for k in ("off", "on")]
        body.append(f"{SH[d]} & {get('teacher_pure_t1', d, 'fkl'):.3f} & {get('teacher_pure_t1', d, 'rkl'):.3f} & "
                    f"{100 * get('teacher_pure_t1', d, 'agree'):.1f} & " + " & ".join(cells) + " \\\\")
    write("t3_align.tex", "lrrrrrrrr",
          "& \\multicolumn{3}{c}{Pure target bank} & \\multicolumn{5}{c}{Expected acceptance $1-\\operatorname{TV}$ (\\%) on each bank} \\\\ "
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-9} Draft & Forward KL & Reverse KL & Greedy (\\%) & Target & Original draft & Speculative & Off students & On students", body)

    banks = ["teacher_pure_t1", "teacher", "original_draft", "exact_spec_original_gamma4"] + SB["off"] + SB["on"]
    BL = {"teacher_pure_t1": "Pure target", "teacher": "Supplied target", "original_draft": "Original draft", "exact_spec_original_gamma4": "Speculative",
          "student_off_policy_6304": "Off 6304", "student_off_policy_6305": "Off 6305",
          "student_on_policy_6304": "On 6304", "student_on_policy_6305": "On 6305"}
    body = []
    for b in banks:
        # Show Fwd KL / Rev KL / 1-TV (1-64 / 65-192) compactly: Fwd/Rev KL at 1-64 plus 1-TV at 1-64 / 65-192
        cells = []
        for d in DR:
            fkl = get(b, d, "fkl")
            rkl = get(b, d, "rkl")
            a1 = 100 * get(b, d, "accept")
            a2 = 100 * get(b, d, "accept", span="65-192")
            cells.append(f"{fkl:.2f} / {rkl:.2f} / {a1:.1f} ({a2:.1f})")
        body.append(f"{BL[b]} & " + " & ".join(cells) + " \\\\")
    write("t3_align_banks.tex", "llllll", "Bank & " + " & ".join(SH[d] for d in DR), body)

    body = []
    for dom in ("math", "familiar", "shifted"):
        for bn in ("1-16", "17-32", "33-64", "65-192"):
            if (("teacher_pure_t1", "original", "bin", dom, bn)) in al:
                body.append(f"{dom.capitalize()} & {bn} & {al[('teacher_pure_t1', 'original', 'bin', dom, bn)]['n']} & " +
                            " & ".join(f"{100 * get('teacher_pure_t1', d, 'accept', 'bin', dom, bn):.1f}" for d in DR) + " \\\\")
    write("t3_align_bins.tex", "llrrrrrr", "Domain & Positions & Prefixes & " + " & ".join(SH[d] for d in DR), body)


def tex(s, n, tail=False):
    s = " ".join(s.split())
    if tail and len(s) > n:
        sub = s[-n:]
        if " " in sub:
            sub = sub.split(" ", 1)[1]
        s = "..." + sub
    elif not tail and len(s) > n:
        s = s[:n]
    s = s.replace("->", " $\\to$ ")
    for a, b in (("\\", "/"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "("), ("}", ")"), ("^", ""), ("~", "")):
        if a == "$" and "$\\to$" in s:
            continue
        s = s.replace(a, b)
    return s


def tex_clean(raw, n, tail=False):
    s = " ".join(raw.split())
    if tail and len(s) > n:
        sub = s[-n:]
        if " " in sub:
            sub = sub.split(" ", 1)[1]
        s = "\\dots " + sub
    elif not tail and len(s) > n:
        s = s[:n]
    # protect placeholder for arrow and dots
    s = s.replace("\\dots ", "DOTSTOK ").replace("->", " ARROWTOK ")
    for a, b in (("\\", "/"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "("), ("}", ")"), ("^", ""), ("~", "")):
        s = s.replace(a, b)
    return s.replace("DOTSTOK ", "\\dots ").replace("ARROWTOK", "$\\to$")


dis = json.load(open(R / "align" / "disagreements.json"))
by = {}
for r in dis:
    by.setdefault((r["prompt_id"], r["position"]), {})[r["model"]] = r
body = []
for (pid, pos), m in sorted(by.items()):
    def top(k):
        t, p = m[k]["top5"][0]
        return f"``{tex_clean(t, 10)}'' {float(p):.2f}"
    body.append(f"{pid.replace('SHORT-', '')} & {pos} & {top('target')} & {top('original')} & {top('off_policy_6304')} & {top('on_policy_6304')} \\\\")
write("t3_disagree.tex", "lrllll", "Prompt & Position & Target & Original & Off-policy 6304 & On-policy 6304", body)

qual = [json.loads(l) for l in open(R / "quality" / "quality.jsonl")]
body = []
for pid in ("GSM8K-0000", "GSM8K-0001", "SHORT-familiar-0000", "SHORT-shifted-0000"):
    for d in ("original", "off_policy_6304", "on_policy_6304"):
        r = next(x for x in qual if x["id"] == pid and x["draft"] == d and x["rep"] == 0)
        mark = "Correct." if r["correct"] else ("Truncated." if r["truncated"] else "Wrong.")
        out_str = tex_clean(r["text"], 70, tail=(r["domain"] == "math"))
        body.append(f"{pid.replace('SHORT-', '')} & {LAB[d]} & {out_str} & {mark} \\\\")
write("t3_cont.tex", "llp{6.2cm}l", "Prompt & Draft & Output (math shows the trailing words) & Outcome", body)
print("Task 3 tables written:", sorted(p.name for p in T.glob("t3_*.tex")))

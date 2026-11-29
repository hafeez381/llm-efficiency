"""C27: distributions of every draft against the target on the same saved prefixes of every bank.

One target forward and one forward per draft over prompt + longest saved prefix per (bank, prompt); the
next-token distributions are read at each saved position. Also the target-versus-speculative consistency check
and the top-5 tokens at six prefixes fixed by ID before any result.
"""
import argparse, csv, gzip, json, pathlib

import torch

from common.bootstrap import mean_stat, paired
from common.io import read_jsonl, write_json
from .common import DRAFTS, TARGET, bin_of, chat_ids, divergences, eval_prompts, load_model, load_tokenizer
from .drafts import merged

BANKS = ("teacher", "original_draft", "exact_spec_original_gamma4") + tuple(f"student_{d}" for d in DRAFTS[1:])
CASES = ("GSM8K-0000", "GSM8K-0001", "SHORT-familiar-0000", "SHORT-familiar-0001")  # + the first two shifted IDs


def load_banks(bank_dir, course_bank):
    rows = [r for r in read_jsonl(course_bank)]
    for f in sorted(pathlib.Path(bank_dir).glob("bank_*.jsonl.gz")):
        rows += read_jsonl(f)
    groups = {}
    for r in rows:
        groups.setdefault((r["bank"], r["prompt_id"]), []).append(r)
    return groups


def run(bank_dir, course_bank, out, limit=None):
    tok = load_tokenizer()
    prompts = {x["id"]: x for x in eval_prompts()}
    shifted = sorted(i for i in prompts if prompts[i]["domain"] == "shifted")[:2]
    cases = set(CASES) | set(shifted)
    groups = load_banks(bank_dir, course_bank)
    target = load_model(TARGET)
    drafts = {d: merged(d)[0] for d in DRAFTS}
    rows, nll, top = [], {}, []
    keys = sorted(groups)[:limit] if limit else sorted(groups)
    for n, (bank, pid) in enumerate(keys):
        g = sorted(groups[(bank, pid)], key=lambda r: r["position"])
        assert all(r.get("prompt", prompts[pid]["prompt"]) == prompts[pid]["prompt"] for r in g), f"prompt text differs for {pid}"
        longest = g[-1]["response_prefix_token_ids"]
        for r in g:                                               # banks store prefixes of one sampled response
            assert longest[:len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"]
        ids = chat_ids(tok, prompts[pid]["prompt"])
        x = torch.tensor([ids + longest], device="cuda")
        at = torch.tensor([len(ids) + r["position"] - 2 for r in g], device="cuda")  # logits predicting response token `position`
        with torch.no_grad():
            lt = torch.log_softmax(target(input_ids=x).logits[0].float(), -1)
            if longest:                                           # target NLL of the sampled prefix (consistency check)
                tgt = torch.tensor(longest, device="cuda")
                nll[(bank, pid)] = -lt[len(ids) - 1:len(ids) - 1 + len(longest)].gather(1, tgt[:, None]).mean().item()
            lp = lt[at]
            for d, m in drafts.items():
                lq = torch.log_softmax(m(input_ids=x).logits[0].float(), -1)[at]
                fkl, rkl, tv, ag = (v.tolist() for v in divergences(lp, lq))
                for i, r in enumerate(g):
                    rows.append((bank, pid, prompts[pid]["domain"], r["position"], bin_of(r["position"]), d,
                                 fkl[i], rkl[i], tv[i], ag[i]))
                if bank == "teacher" and pid in cases:            # first saved position in [17, 32], fixed by rule
                    i = next((k for k, r in enumerate(g) if 17 <= r["position"] <= 32), 0)
                    for who, dist in (("target", lp[i]), (d, lq[i])):
                        pr, ix = dist.exp().topk(5)
                        top.append(dict(prompt_id=pid, position=g[i]["position"], model=who,
                                        prefix=tok.decode(longest[:g[i]["position"] - 1])[-120:],
                                        top5=[(tok.decode([t]), round(p, 4)) for t, p in zip(ix.tolist(), pr.tolist())]))
        if (n + 1) % 50 == 0:
            print("aligned", n + 1, "/", len(keys), flush=True)
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "align_rows.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["bank", "prompt_id", "domain", "position", "bin", "draft", "fkl", "rkl", "tv", "agree"]); w.writerows(rows)
    write_json(out / "disagreements.json", top)
    # Consistency: teacher bank vs exact-speculative bank on the same prompts, paired over prompts.
    cons, spec = {}, "exact_spec_original_gamma4"
    per = {}
    for bank, pid, dom, pos, bn, d, fkl, rkl, tv, ag in rows:
        if pos <= 64:
            per.setdefault((d, bank, pid), []).append(1 - tv)
    for ref in ("teacher", "teacher_pure_t1"):           # exact-speculative minus target-only, paired by prompt
        both = sorted(p for (b, p) in nll if b == ref and (spec, p) in nll)
        if not both:
            continue
        c = dict(n_prompts=len(both), target_nll=paired(mean_stat([nll[(spec, p)] for p in both]),
                                                        mean_stat([nll[(ref, p)] for p in both]), len(both)))
        for d in DRAFTS:
            m = lambda b: [sum(per[(d, b, p)]) / len(per[(d, b, p)]) for p in both]
            c[f"one_minus_tv_{d}"] = paired(mean_stat(m(spec)), mean_stat(m(ref)), len(both))
        cons[ref] = c
    write_json(out / "consistency.json", cons)
    print("consistency", json.dumps(cons)[:400], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banks", default="results/task3/banks")
    ap.add_argument("--course-bank", default="data/course/data/prefix_banks/prefix_banks_locked.jsonl.gz")
    ap.add_argument("--out", default="results/task3/align")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    run(a.banks, a.course_bank, a.out, a.limit)


if __name__ == "__main__":
    main()

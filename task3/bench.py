"""C24/C28: exact speculative sampling against adjacent target-only sampling on the 120 held-out prompts (D17).

One session per gamma. Drafts run in DRAFTS order for repetition 0 and reversed for repetition 1. Within a
condition each prompt runs target-only and speculative back to back with the same seed, alternating which goes
first (ABBA). Also: isolated single-step costs (c, v_gamma), the fixed-64 diagnostic, and (gamma 4) the merged
versus unmerged check and the unmerged-wrapper timing.
"""
import argparse, hashlib, json, pathlib, time

import torch

from common.env import capture
from common.io import write_json
from common.timing import time_fn
from .common import DRAFTS, EOS, SPEED_CAP, TARGET, chat_ids, eval_prompts, load_model, load_tokenizer, train_prompts
from .drafts import merged, unmerged
from .specdec import HFLM, generate


def pseed(pid, r):
    return int(hashlib.sha256(f"{pid}:{r}".encode()).hexdigest(), 16) % 2**31


def run_arm(target, draft, ids, seed, gamma, eos):
    torch.cuda.reset_peak_memory_stats()
    rounds = []
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out, st = generate(HFLM(target), ids, SPEED_CAP, seed, draft=HFLM(draft) if draft is not None else None,
                       gamma=gamma, eos=eos, cuda=True, rounds=rounds)
    torch.cuda.synchronize()
    st.update(total_s=time.perf_counter() - t0, tokens=len(out), out=out, peak_GB=torch.cuda.max_memory_allocated() / 1e9,
              accepted_prefix=[k["accepted"] for k in rounds if k["proposed"] > 0])
    return st


def condition(target, draft, name, gamma, rep, prompts, tok, fh, eos=EOS, tag="main"):
    for i, x in enumerate(prompts):
        ids, seed = chat_ids(tok, x["prompt"]), pseed(x["id"], rep)
        order = ("target", "spec") if i % 2 == 0 else ("spec", "target")
        res = {}
        for arm in order:
            res[arm] = run_arm(target, draft if arm == "spec" else None, ids, seed, gamma if arm == "spec" else 0, eos)
        fh.write(json.dumps(dict(tag=tag, draft=name, gamma=gamma, rep=rep, id=x["id"], domain=x["domain"], first=order[0],
                                 prompt_tokens=len(ids), spec=res["spec"], target=res["target"])) + "\n")
    fh.flush()


@torch.no_grad()
def isolated(target, drafts, gamma, tok):
    """Single-step decode of target and each draft, and the target verification of gamma+1 tokens, after prefill."""
    out = {}
    g = torch.Generator().manual_seed(6304)
    for L in (64, 256, 1024):
        ids = torch.randint(1000, 30000, (L,), generator=g).tolist()
        row = {}
        for who, m, n in [("target_step", target, 1), ("target_verify", target, gamma + 1)] + \
                         [(f"draft_step_{d}", dm, 1) for d, dm in drafts.items()]:
            lm = HFLM(m); lm.reset(); lm.forward(ids)
            def step():
                lm.forward(ids[:n]); lm.crop(L)
            row[who] = time_fn(step, warmup=3, reps=10)
        out[L] = row
    return out


@torch.no_grad()
def merge_check(target_tok, prompts, out):
    """Merged FP16 draft against the unmerged PEFT wrapper on the same 8 prompts, per trained draft."""
    res = {}
    for d in DRAFTS[1:]:
        m, secs = merged(d)
        u = unmerged(d)
        diffs, agree = [], []
        for x in prompts[:8]:
            ids = torch.tensor([chat_ids(target_tok, x["prompt"])], device="cuda")
            a, b = m(input_ids=ids).logits[0].float(), u(input_ids=ids).logits[0].float()
            diffs.append((a - b).abs().max().item()); agree.append((a.argmax(-1) == b.argmax(-1)).float().mean().item())
        res[d] = dict(merge_s=secs, max_abs_logit_diff=max(diffs), argmax_agreement=min(agree))
        del m, u; torch.cuda.empty_cache()
    write_json(out, res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=int, required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--out", default="results/task3/spec")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    smoke = a.mode == "smoke"
    capture(f"task3_bench_g{a.gamma}_{a.mode}")
    t0 = time.perf_counter()
    tok = load_tokenizer()
    target = load_model(TARGET)
    drafts = {d: merged(d)[0] for d in DRAFTS}
    setup = dict(load_s=time.perf_counter() - t0)
    prompts = eval_prompts()
    if smoke:
        prompts = prompts[:3] + prompts[60:63]
    warm = chat_ids(tok, train_prompts()[0]["prompt"])                # warm-up on a training prompt, not timed
    t0 = time.perf_counter()
    for d in drafts.values():
        generate(HFLM(target), warm, 16, 0, draft=HFLM(d), gamma=a.gamma, eos=EOS, cuda=True)
    generate(HFLM(target), warm, 16, 0, eos=EOS, cuda=True)
    setup["warmup_s"] = time.perf_counter() - t0
    write_json(out / f"isolated_g{a.gamma}.json", dict(setup=setup, costs=isolated(target, drafts, a.gamma, tok)))
    with open(out / f"runs_g{a.gamma}.jsonl", "a") as fh:
        for rep in (0, 1):
            for d in (DRAFTS if rep == 0 else DRAFTS[::-1]):
                print("condition", d, a.gamma, rep, flush=True)
                condition(target, drafts[d], d, a.gamma, rep, prompts, tok, fh)
        fixed = [x for x in prompts if x["domain"] == "math"][:24]       # fixed-64 throughput, EOS ignored for timing only
        for d in DRAFTS:
            condition(target, drafts[d], d, a.gamma, 0, fixed, tok, fh, eos=(), tag="fixed64")
        if a.gamma == 4:
            del drafts; torch.cuda.empty_cache()
            name = DRAFTS[1]
            condition(target, unmerged(name), name, a.gamma, 0, prompts, tok, fh, tag="unmerged")
    if a.gamma == 4:
        merge_check(tok, prompts, out / "merge_check.json")
    print("bench done", a.gamma, flush=True)


if __name__ == "__main__":
    main()

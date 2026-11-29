"""Prefix banks beyond the course's teacher and original-draft banks (S17).

exact_spec: the target sampled through our exact sampler with the original draft at gamma = 4.
student_<name>: each merged trained student's own temperature-1 rollouts, with the producing checkpoint recorded.
Also the C23 real-model checks: split-prefill equivalence and cache lengths after every round.
"""
import argparse, gzip, json, pathlib, time

import torch

from common.io import write_json
from .common import DRAFT, DRAFTS, EOS, TARGET, assert_same_tokenization, bank_positions, chat_ids, eval_prompts, \
    load_model, load_tokenizer
from .distill import batch_generate
from .drafts import merged
from .specdec import HFLM, generate

COURSE_BANK = pathlib.Path("data/course/data/prefix_banks/prefix_banks_locked.jsonl.gz")


def rows_for(pid, domain, bank, seq, seed, producer):
    return [dict(prompt_id=pid, domain=domain, bank=bank, position=p, response_prefix_token_ids=seq[:p - 1],
                 source_length=len(seq), source_generation_seed=seed, producer=producer)
            for p in bank_positions(pid, bank, len(seq))]


def save(path, rows):
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@torch.no_grad()
def real_checks(target, draft, tok, prompts, out):
    """Split-prefill equivalence and the round log of a few speculative runs on the real models."""
    res = []
    for x in prompts[:8]:
        ids = chat_ids(tok, x["prompt"])
        seq, _ = generate(HFLM(target), ids, 24, 1, cuda=True)
        full = target(input_ids=torch.tensor([ids + seq], device="cuda")).logits[0, len(ids) - 1:].float()
        lm = HFLM(target); lm.reset()
        step = [lm.forward(ids)[-1]] + [lm.forward([t])[-1] for t in seq]
        step = torch.stack(step)
        res.append(dict(id=x["id"], max_abs=(full - step).abs().max().item(), max_logit=full.abs().max().item(),
                        argmax_agree=(full.argmax(-1) == step.argmax(-1)).float().mean().item()))
    rounds, cases = [], dict(one_token_rounds=0, full_accept_with_bonus=0, cap_cut_rounds=0, eos_in_proposal=0)
    for i, x in enumerate(prompts[:12]):
        r = []
        generate(HFLM(target), chat_ids(tok, x["prompt"]), 64, 100 + i, draft=HFLM(draft), gamma=4, eos=EOS, cuda=True, rounds=r)
        for k in r:                                                   # the cache-length assertion runs inside every round
            cases["one_token_rounds"] += k["accepted"] == 0 and k["proposed"] > 0
            cases["full_accept_with_bonus"] += k["accepted"] == k["proposed"] > 0 and k["emitted"] == k["proposed"] + 1
            cases["cap_cut_rounds"] += k["cap_cut"]
            cases["eos_in_proposal"] += k["eos_proposed"]
        rounds += r
    write_json(out, dict(split_prefill=res, rounds=len(rounds), **cases))
    print("real checks", max(r["max_abs"] for r in res), min(r["argmax_agree"] for r in res), cases, flush=True)


def exact_spec_bank(out, limit=None):
    tok = load_tokenizer()
    prompts = eval_prompts()[:limit]
    assert_same_tokenization(tok, load_tokenizer(), [x["prompt"] for x in prompts[:3]])
    target, draft = load_model(TARGET), load_model(DRAFT)
    real_checks(target, draft, tok, prompts, out / "sampler_real_checks.json")
    rows, t0 = [], time.perf_counter()
    for j, x in enumerate(prompts):
        seed = 6304 + 10007 * j + 456
        seq, st = generate(HFLM(target), chat_ids(tok, x["prompt"]), 192, seed, draft=HFLM(draft), gamma=4, eos=EOS, cuda=True)
        rows += rows_for(x["id"], x["domain"], "exact_spec_original_gamma4", seq, seed, "target via exact sampler, original draft, gamma 4")
        if (j + 1) % 20 == 0:
            print("exact_spec", j + 1, flush=True)
    save(out / "bank_exact_spec.jsonl.gz", rows)
    write_json(out / "bank_exact_spec_meta.json", dict(seconds=time.perf_counter() - t0, prompts=len(prompts)))


def teacher_pure_bank(out, limit=None):
    """The target alone through our sampler (gamma 0) at the course's teacher seeds: pure temperature-1 sampling.

    The course bank goes through HF generate, which also applies the checkpoint's default repetition penalty (1.1).
    """
    tok = load_tokenizer()
    prompts = eval_prompts()[:limit]
    target = load_model(TARGET)
    rows = []
    for j, x in enumerate(prompts):
        seed = 6304 + 10007 * j
        seq, _ = generate(HFLM(target), chat_ids(tok, x["prompt"]), 192, seed, eos=EOS, cuda=True)
        rows += rows_for(x["id"], x["domain"], "teacher_pure_t1", seq, seed, "target via our sampler, gamma 0")
    save(out / "bank_teacher_pure.jsonl.gz", rows)


def student_banks(out, limit=None):
    tok = load_tokenizer()
    prompts = eval_prompts()[:limit]
    items = [dict(id=x["id"], kind=x["kind"], ids=chat_ids(tok, x["prompt"])) for x in prompts]
    for x in items:                                                   # banks use the long-response cap for every prompt
        x["kind"] = "math"
    dom = {x["id"]: x["domain"] for x in prompts}
    for k, name in enumerate(DRAFTS[1:]):
        model, _ = merged(name)
        seed = 6304 + 789 + k
        gen = batch_generate(model, tok, items, seed)
        rows = []
        for x in prompts:
            rows += rows_for(x["id"], dom[x["id"]], f"student_{name}", gen[x["id"]][0], seed, f"merged {name} adapter")
        save(out / f"bank_student_{name}.jsonl.gz", rows)
        del model; torch.cuda.empty_cache()
        print("student bank", name, len(rows), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["exact_spec", "students", "teacher_pure"], required=True)
    ap.add_argument("--out", default="results/task3/banks")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    {"exact_spec": exact_spec_bank, "students": student_banks, "teacher_pure": teacher_pure_bank}[a.what](out, a.limit)


if __name__ == "__main__":
    main()

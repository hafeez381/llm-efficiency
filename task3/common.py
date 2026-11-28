"""Task 3 shared pieces: prompts, chat encoding, model loading, metrics on distributions."""
import random

import torch

from common.env import revision
from common.guards import assert_disjoint, assert_locked_data, check
from common.io import COURSE, read_jsonl

TARGET, DRAFT = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
EOS = (151645, 151643)                                  # <|im_end|>, <|endoftext|>
SEEDS, METHODS = (6304, 6305), ("off_policy", "on_policy")
QUOTA = {"math": 30_000, "short": 10_000}
CAP = {"math": 192, "short": 32}
QUALITY_CAP = {"math": 512, "short": 32}
SPEED_CAP, UPDATE_TOKENS, GAMMAS = 64, 256, (2, 4)
BINS = ((1, 16), (17, 32), (33, 64), (65, 192))
DRAFTS = ("original",) + tuple(f"{m}_{s}" for m in METHODS for s in SEEDS)


def _gsm(split):
    rows = read_jsonl(assert_locked_data(f"data/public_locked/gsm8k_{split}_locked.jsonl.gz"))
    return [(int(r["order"]), r["example"]) for r in rows]


def eval_prompts():
    """The 120 held-out prompts: 60 GSM8K test (math) and 60 short-form test (familiar / shifted)."""
    out = [dict(id=f"GSM8K-{o:04d}", prompt=ex["question"], domain="math", kind="math", answer=ex["answer"])
           for o, ex in sorted(_gsm("test"), key=lambda t: t[0])]
    out += [dict(id=x["id"], prompt=x["input"], domain=x["split"], kind="short", answer=x["answer"])
            for x in read_jsonl(COURSE / "data/short_form/short_test.jsonl")]
    check(len(out) == 120, "expected 120 held-out prompts")
    return out


def train_prompts():
    """The 800-prompt distillation pool: 500 GSM8K train questions and 300 short-form train examples."""
    out = [dict(id=f"GSM8K-train-{o:04d}", prompt=ex["question"], kind="math")
           for o, ex in sorted(_gsm("train"), key=lambda t: t[0])]
    out += [dict(id=x["id"], prompt=x["input"], kind="short") for x in read_jsonl(COURSE / "data/short_form/short_train.jsonl")]
    check(len(out) == 800, "expected 800 training prompts")
    assert_no_eval_in_training(out)
    return out


def assert_no_eval_in_training(train):
    ev = eval_prompts()
    assert_disjoint("task3 train/eval ids", {x["id"] for x in train}, {x["id"] for x in ev})
    assert_disjoint("task3 train/eval prompt text", {x["prompt"] for x in train}, {x["prompt"] for x in ev})


def chat_ids(tok, prompt):
    """One shared non-thinking chat format (the template's default system turn) for every model and condition."""
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TARGET, revision=revision("model_target"))


def load_model(name, device="cuda", dtype=torch.float16):
    from transformers import AutoModelForCausalLM
    key = "model_target" if name == TARGET else "model_draft"
    m = AutoModelForCausalLM.from_pretrained(name, revision=revision(key), torch_dtype=dtype, attn_implementation="sdpa")
    return m.to(device).eval()


def assert_same_tokenization(tok_a, tok_b, prompts):
    for p in prompts:
        check(chat_ids(tok_a, p) == chat_ids(tok_b, p), f"target/draft chat ids differ for {p[:40]!r}")


def bank_positions(pid, bank, length):
    """The course scheme: up to 8/8/16/16 positions from the four bins, seeded by prompt and bank name."""
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{bank}")
    pos = []
    for lo, hi, n in ((1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)):
        cand = list(range(lo, min(hi, length) + 1))
        pos.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return pos


def divergences(logp, logq):
    """Per-row forward KL(p||q), reverse KL(q||p), TV, greedy agreement, from FP32 log-probabilities [N, V]."""
    p, q = logp.exp(), logq.exp()
    fkl = (p * (logp - logq)).sum(-1)
    rkl = (q * (logq - logp)).sum(-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    agree = (logp.argmax(-1) == logq.argmax(-1)).float()
    return fkl, rkl, tv, agree


def bin_of(pos):
    return next(f"{lo}-{hi}" for lo, hi in BINS if lo <= pos <= hi)

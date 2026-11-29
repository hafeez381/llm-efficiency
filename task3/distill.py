"""C25/C26: off-policy and on-policy forward-KL distillation of the 0.5B draft into LoRA adapters (D16, S14, S15).

Each response is one microbatch with one backward pass. The optimizer steps after the response that brings the
accumulated teacher-scored tokens to >= 256, and gradients are divided by that update's actual token count.
"""
import argparse, hashlib, json, pathlib, random, time

import torch

from common.env import capture
from common.guards import check
from common.io import write_json
from .common import CAP, DRAFT, EOS, QUOTA, TARGET, UPDATE_TOKENS, assert_same_tokenization, chat_ids, load_model, \
    load_tokenizer, train_prompts

LORA = dict(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
TRAINABLE = 1_081_344


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def adapter_sha(model):
    h = hashlib.sha256()
    for n, p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(n.encode()); h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def cut_at_eos(seq):
    for i, t in enumerate(seq):
        if t in EOS:
            return seq[:i + 1], "eos"
    return seq, "cap"


@torch.no_grad()
def batch_generate(model, tok, items, seed, batch=32, caps=CAP):
    """Temperature-1 sampling for many prompts at once (left padding). Returns {id: (response ids, termination)}."""
    torch.manual_seed(seed)
    out = {}
    for kind in ("math", "short"):
        group = sorted([x for x in items if x["kind"] == kind], key=lambda x: len(x["ids"]))
        for i in range(0, len(group), batch):
            chunk = group[i:i + batch]
            L = max(len(x["ids"]) for x in chunk)
            ids = torch.tensor([[EOS[1]] * (L - len(x["ids"])) + x["ids"] for x in chunk], device=model.device)
            mask = torch.tensor([[0] * (L - len(x["ids"])) + [1] * len(x["ids"]) for x in chunk], device=model.device)
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=caps[kind], do_sample=True,
                                 temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0, pad_token_id=EOS[1])
            for x, row in zip(chunk, gen[:, L:].tolist()):
                out[x["id"]] = cut_at_eos(row)
    return out


def kl_sum(t_logits, s_logits):
    """Sum over positions of forward KL(p_T || q_phi) over the full vocabulary, in FP32."""
    lp, lq = torch.log_softmax(t_logits.float(), -1), torch.log_softmax(s_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def hand_kl(t_logits, s_logits):
    """Independent float64 computation from probabilities, for the D16 step-0 check."""
    p, q = torch.softmax(t_logits.double(), -1), torch.softmax(s_logits.double(), -1)
    m = p > 0
    return torch.where(m, p * (p.clamp_min(1e-300).log() - q.clamp_min(1e-300).log()), torch.zeros_like(p)).sum(-1)


def schedule(seed, prompts):
    """S15: one seeded permutation per category, cycled; the category with the smaller filled fraction goes next."""
    perms = {}
    for kind in ("math", "short"):
        ids = [x["id"] for x in prompts if x["kind"] == kind]
        random.Random(f"PA4-distill:{seed}:{kind}").shuffle(ids)
        perms[kind] = ids
    return perms


def train(method, seed, out, quota, pool_limit=None, device="cuda"):
    out = pathlib.Path(out) / f"{method}_{seed}"
    if (out / "costs.json").exists():
        print("done", out); return
    out.mkdir(parents=True, exist_ok=True)
    cuda = device == "cuda"
    dtype = torch.float16 if cuda else torch.float32
    tok = load_tokenizer()
    prompts = train_prompts()
    if pool_limit:
        prompts = [x for x in prompts if x["kind"] == "math"][:pool_limit] + [x for x in prompts if x["kind"] == "short"][:pool_limit]
    for x in prompts:
        x["ids"] = chat_ids(tok, x["prompt"])
    by_id = {x["id"]: x for x in prompts}
    assert_same_tokenization(tok, load_tokenizer(), [x["prompt"] for x in prompts[:3]])
    teacher = load_model(TARGET if cuda else DRAFT, device, dtype)           # CPU smoke uses the 0.5B as teacher
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)                                                # LoRA init seed = run seed (both methods)
    student = get_peft_model(load_model(DRAFT, device, dtype), LoraConfig(task_type="CAUSAL_LM", **LORA))
    trainable = [p for p in student.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in student.parameters())
    check(n_train == TRAINABLE, f"trainable params {n_train} != {TRAINABLE}")
    check(all(p.dtype == torch.float32 for p in trainable), "adapters must be FP32")
    init_sha = adapter_sha(student)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 12, enabled=cuda)
    cost = dict(teacher_generation_s=0.0, teacher_scoring_s=0.0, student_rollout_s=0.0, student_update_s=0.0)
    pool = {}
    if method == "off_policy":                                             # frozen teacher-response collection
        sync(); t0 = time.perf_counter()
        pool = batch_generate(teacher, tok, prompts, seed)
        sync(); cost["teacher_generation_s"] = time.perf_counter() - t0
        with open(out / "teacher_pool.jsonl", "w") as f:
            for pid, (resp, term) in pool.items():
                f.write(json.dumps(dict(id=pid, rollout_seed=seed, response_ids=resp, termination=term)) + "\n")
    perms, cursor = schedule(seed, prompts), {"math": 0, "short": 0}
    filled, acc_tokens, acc_kl, n_pres, step, skipped = {"math": 0, "short": 0}, 0, 0.0, 0, 0, 0
    pres_log, upd_log = open(out / "presentations.jsonl", "w"), open(out / "updates.jsonl", "w")
    t_start = time.perf_counter()
    while filled["math"] < quota["math"] or filled["short"] < quota["short"]:
        frac = {k: filled[k] / quota[k] for k in filled}
        kind = "math" if frac["math"] <= frac["short"] and filled["math"] < quota["math"] else "short"
        pid = perms[kind][cursor[kind] % len(perms[kind])]
        cursor[kind] += 1
        x = by_id[pid]
        rollout_seed = seed * 1_000_003 + n_pres
        sync(); t0 = time.perf_counter()
        if method == "off_policy":
            resp, term = pool[pid]
        else:                                                              # current student, no gradient through sampling
            student.eval(); torch.manual_seed(rollout_seed)
            with torch.no_grad():
                ids = torch.tensor([x["ids"]], device=device)
                g = student.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=CAP[kind],
                                     do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0, pad_token_id=EOS[1])
            resp, term = cut_at_eos(g[0, len(x["ids"]):].tolist())
            sync(); cost["student_rollout_s"] += time.perf_counter() - t0
        n = min(len(resp), quota[kind] - filled[kind])
        scored = resp[:n]
        full = torch.tensor([x["ids"] + scored], device=device)
        lo = len(x["ids"]) - 1
        sync(); t0 = time.perf_counter()
        with torch.no_grad():
            t_log = teacher(input_ids=full).logits[0, lo:lo + n]
        sync(); cost["teacher_scoring_s"] += time.perf_counter() - t0
        student.train()
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            s_log = student(input_ids=full).logits[0, lo:lo + n]
        kl = kl_sum(t_log, s_log)
        if n_pres == 0:                                                    # D16 gate: step-0 hand check
            hk = hand_kl(t_log, s_log)
            check((kl.double() - hk).abs().max().item() < 1e-4, "step-0 KL differs from the hand computation")
            write_json(out / "kl_hand_check.json", dict(max_abs_diff=(kl.double() - hk).abs().max().item(), n=n))
        check(kl.min().item() > -1e-5, "negative KL")
        scaler.scale(kl.sum() / UPDATE_TOKENS).backward()             # fixed divisor keeps FP16 grads small
        sync(); cost["student_update_s"] += time.perf_counter() - t0
        filled[kind] += n; acc_tokens += n; acc_kl += kl.sum().item(); n_pres += 1
        pres_log.write(json.dumps(dict(i=n_pres, id=pid, kind=kind, rollout_seed=rollout_seed if method == "on_policy" else seed,
                                       response_ids=resp, termination=term, scored=n, quota_truncated=n < len(resp),
                                       kl_mean=kl.mean().item())) + "\n")
        done = filled["math"] >= quota["math"] and filled["short"] >= quota["short"]
        if acc_tokens >= UPDATE_TOKENS or done:
            t0 = time.perf_counter()
            scaler.unscale_(opt)
            for p in trainable:
                if p.grad is not None:
                    p.grad *= UPDATE_TOKENS / acc_tokens               # = sum of KL / this update's scored tokens (S14)
            gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
            before = scaler.get_scale()
            scaler.step(opt); scaler.update()
            skip = cuda and scaler.get_scale() < before
            skipped += skip; step += 1
            opt.zero_grad(set_to_none=True)
            sync(); cost["student_update_s"] += time.perf_counter() - t0
            upd_log.write(json.dumps(dict(step=step, tokens=acc_tokens, loss=acc_kl / acc_tokens, lr=3e-4, grad_norm=gn, skipped=bool(skip),
                                          scale=scaler.get_scale() if cuda else 1.0, math=filled["math"], short=filled["short"],
                                          presentations=n_pres, elapsed_s=time.perf_counter() - t_start)) + "\n")
            acc_tokens, acc_kl = 0, 0.0
        if n_pres % 100 == 0:
            print(method, seed, n_pres, filled, step, flush=True)
    pres_log.close(); upd_log.close()
    student.save_pretrained(out / "adapter")
    cost.update(train_wall_s=time.perf_counter() - t_start, updates=step, skipped_updates=int(skipped), presentations=n_pres,
                scored=filled, init_adapter_sha=init_sha, final_adapter_sha=adapter_sha(student),
                trainable_params=n_train, total_params=n_total, peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9 if cuda else None)
    write_json(out / "costs.json", cost)
    print("done", method, seed, cost, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["off_policy", "on_policy"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], default="full")
    ap.add_argument("--out", default="results/task3/train")
    a = ap.parse_args()
    if a.mode == "smoke":
        train(a.method, a.seed, a.out, {"math": 300, "short": 60}, pool_limit=6, device="cuda" if torch.cuda.is_available() else "cpu")
    else:
        capture(f"task3_train_{a.method}_{a.seed}")
        train(a.method, a.seed, a.out, QUOTA)


if __name__ == "__main__":
    main()

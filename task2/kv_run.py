"""C18-C22: full-precision reference, two eviction rules, two INT4 layouts and the hybrid on identical prompts."""
import argparse
import math
import pathlib
import re
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from common import env
from common.guards import assert_locked_data, check
from common.io import append_jsonl, read_json, read_jsonl, write_json
from task2 import kv_methods as M

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW = 16
SPLIT_TOL = 0.125     # 8 FP16 spacings at logit magnitude 16; the argmax must also match
ALIGNED = [f"KV-{n}-{pos}-8-00" for n in (2048, 4096) for pos in ("start", "middle", "end")]


def cases():
    return read_jsonl(assert_locked_data("data/kv_retrieval/kv_retrieval_cases.jsonl.gz"))


def load(smoke):
    name = "Qwen/Qwen2.5-0.5B" if smoke else MODEL
    rev = None if smoke else env.revision("model_target")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.float16 if dev == "cuda" else torch.float32,
                                                 attn_implementation="sdpa").to(dev).eval()
    return model, tok


def encode(tok, case, shorten=False):
    """Token ids, the context/suffix boundary at QUESTION_BEGIN (S11) and evidence token positions."""
    user = case["user_text"]
    ev = (case["evidence_char_start"], case["evidence_char_end"])
    if shorten:     # CPU smoke only: keep the evidence line, a few neighbours and the question
        q = user.index("QUESTION_BEGIN")
        head = user[max(0, ev[0] - 1500):ev[1] + 1500]
        user, ev = head + "\n" + user[q:], (head.index(case["evidence_text"]), head.index(case["evidence_text"]) + len(case["evidence_text"]))
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    cut = text.index("QUESTION_BEGIN")
    boundary = next(i for i, (a, _) in enumerate(offs) if a >= cut)
    base = text.index(user)
    lo, hi = base + ev[0], base + ev[1]
    evidence = [i for i, (a, b) in enumerate(offs) if b > lo and a < hi]
    check(evidence and evidence[-1] < boundary, "evidence span must lie inside the context")
    return ids, boundary, evidence


def forward(model, ids, cache, original_start):
    """One call on an (edited) cache: position_ids are original positions (RoPE), cache_position physical."""
    dev = model.device
    ids = torch.tensor([ids], device=dev)
    n = ids.shape[1]
    phys = cache.get_seq_length()
    out = model(input_ids=ids, past_key_values=cache, use_cache=True,
                position_ids=torch.arange(original_start, original_start + n, device=dev)[None],
                cache_position=torch.arange(phys, phys + n, device=dev))
    return out.logits[0].float()


def make_cache(K, V):
    cache = DynamicCache()
    for i, (k, v) in enumerate(zip(K, V)):
        cache.update(k, v, i)
    return cache


@torch.no_grad()
def prefill(model, context):
    cache = DynamicCache()
    model(input_ids=torch.tensor([context], device=model.device), past_key_values=cache, use_cache=True, logits_to_keep=1)
    return [l.keys for l in cache.layers], [l.values for l in cache.layers]


def rotate_queries(model, q, start):
    pos = torch.arange(start, start + q.shape[2], device=q.device)[None]
    cos, sin = model.model.rotary_emb(q[:, 0], pos)
    return apply_rotary_pos_emb(q, q, cos, sin)[0]


@torch.no_grad()
def score_context(model, K, V, suffix, return_attn=False):
    """D13: attention mass the question-suffix queries put on each context position, over all heads and layers."""
    L = K[0].shape[2]
    cfg = model.config
    d = cfg.hidden_size // cfg.num_attention_heads
    grabbed, hooks = [], []
    for layer in model.model.layers:
        hooks.append(layer.self_attn.q_proj.register_forward_hook(lambda m, i, o: grabbed.append(o)))
    cache = make_cache([k for k in K], [v for v in V])
    forward(model, suffix, cache, L)
    for h in hooks:
        h.remove()
    S = len(suffix)
    allow = torch.ones(S, L + S, dtype=torch.bool, device=model.device).tril(diagonal=L)
    reps = cfg.num_attention_heads // cfg.num_key_value_heads
    scores, attns = torch.zeros(L, device=model.device), []
    for i, q in enumerate(grabbed):
        q = q.view(1, S, cfg.num_attention_heads, d).transpose(1, 2)
        q = rotate_queries(model, q, L).float()
        k = cache.layers[i].keys.repeat_interleave(reps, dim=1).float()
        a = torch.softmax((q @ k.transpose(-1, -2) / math.sqrt(d)).masked_fill(~allow, float("-inf")), -1)
        scores += a[..., :L].sum((0, 1, 2))
        if return_attn:
            attns.append(a)
    return (scores.cpu(), attns) if return_attn else scores.cpu()


@torch.no_grad()
def eager_attentions(model, K, V, suffix, L):
    model.set_attn_implementation("eager")
    pos = torch.arange(L, L + len(suffix), device=model.device)
    att = model(input_ids=torch.tensor([suffix], device=model.device), past_key_values=make_cache(K, V), use_cache=True,
                output_attentions=True, position_ids=pos[None], cache_position=pos).attentions
    model.set_attn_implementation("sdpa")
    return att


@torch.no_grad()
def verify_scoring(model, context, suffix):
    """D13 gate: hooked FP32 attention against the eager implementation, both on an FP32 copy of the weights.
    (FP16 eager forms QK^T in FP16, where large sink scores can overflow; that count is recorded too.)"""
    L, dtype = len(context), model.dtype
    K, V = prefill(model, context)
    nonfinite_fp16 = sum(int((~torch.isfinite(a)).sum()) for a in eager_attentions(model, K, V, suffix, L))
    rot = model.model.rotary_emb
    buffers = {n: getattr(rot, n).clone() for n in ("inv_freq", "original_inv_freq") if hasattr(rot, n)}
    ids = torch.tensor([context[:64]], device=model.device)
    before = model(input_ids=ids).logits
    model.float()
    for n, v in buffers.items():
        setattr(rot, n, v.clone())
    K, V = prefill(model, context)
    _, mine = score_context(model, K, V, suffix, return_attn=True)
    diff = max((a - b.float()).abs().max().item() for a, b in zip(mine, eager_attentions(model, K, V, suffix, L)))
    model.to(dtype)
    for n, v in buffers.items():
        setattr(rot, n, v.clone())
    check(torch.equal(before, model(input_ids=ids).logits), "FP32 round trip changed the model")
    return diff, nonfinite_fp16


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def generate(model, tok, cache, info, suffix, L):
    """Suffix forward then greedy decoding. Returns first-position logits, new token ids and times (ms)."""
    sync(); t0 = time.perf_counter()
    logits = forward(model, suffix, cache, L)
    M.compress_appended(cache, info)
    sync(); t1 = time.perf_counter()
    first, pos, new = logits[-1], L + len(suffix), []
    eos = set([tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")]))
    last = first
    for _ in range(MAX_NEW):
        t = int(last.argmax())
        if t in eos:
            break
        new.append(t)
        last = forward(model, [t], cache, pos)[-1]
        M.compress_appended(cache, info)
        pos += 1
    sync(); t2 = time.perf_counter()
    return first, new, (t1 - t0) * 1e3, (t2 - t1) * 1e3


@torch.no_grad()
def teacher_forced(model, cache, info, suffix, gold, L):
    """Log-probabilities at each gold-code position (S13)."""
    out = [forward(model, suffix, cache, L)[-1]]
    M.compress_appended(cache, info)
    pos = L + len(suffix)
    for t in gold[:-1]:
        out.append(forward(model, [t], cache, pos)[-1])
        M.compress_appended(cache, info)
        pos += 1
    return F.log_softmax(torch.stack(out), -1)


def kl(p_log, q_log):
    return (p_log.exp() * (p_log - q_log)).sum(-1)


@torch.no_grad()
def run_prompt(model, tok, case, nd, shorten=False):
    ids, boundary, evidence = encode(tok, case, shorten)
    context, suffix = ids[:boundary], ids[boundary:]
    L = len(context)
    dev = model.device
    prefill(model, context)                       # warm-up for this shape, so the timed pass is not cold
    sync(); t0 = time.perf_counter()
    K, V = prefill(model, context)
    sync(); prefill_ms = (time.perf_counter() - t0) * 1e3
    prefill_peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    sync(); t0 = time.perf_counter()
    scores = score_context(model, K, V, suffix)
    sync(); score_ms = (time.perf_counter() - t0) * 1e3
    check(bool(torch.isfinite(scores).all()), f"non-finite attention scores on {case['id']}")
    K_cpu, V_cpu = [k.cpu() for k in K], [v.cpu() for v in V]
    del K, V
    gold = tok(case["code"], add_special_tokens=False)["input_ids"]
    rows, ref, kept_sets = [], None, {}
    for method in M.METHODS:
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        Kg, Vg = [k.to(dev) for k in K_cpu], [v.to(dev) for v in V_cpu]
        sync(); t0 = time.perf_counter()
        Kc, Vc, info = M.compress(method, Kg, Vg, scores, nd)
        sync(); compress_ms = (time.perf_counter() - t0) * 1e3
        del Kg, Vg
        if method != "fp16":
            check(info["bytes"] <= info["budget"], f"assert_kv_budget: {method} {info['bytes']} > {info['budget']}")
        K2, V2 = [k.clone() for k in Kc], [v.clone() for v in Vc]     # a second copy for teacher forcing
        info2 = dict(info)
        cache = make_cache(Kc, Vc)
        del Kc, Vc
        first, new, suffix_ms, decode_ms = generate(model, tok, cache, info, suffix, L)
        live_bytes = cache.get_seq_length() * 4 * nd
        del cache
        logp = teacher_forced(model, make_cache(K2, V2), info2, suffix, gold, L)
        del K2, V2
        peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        first_logp = F.log_softmax(first, -1)
        if method == "fp16":
            ref = (first_logp, logp)
        text = tok.decode(new)
        found = re.search(r"\d{5}", text)
        kept = info["kept_fp16"]
        if method in ("sink_recent", "question", "hybrid"):
            kept_sets[method] = kept.tolist()
        decode_extra = (len(suffix) + len(new)) * 4 * nd
        rows.append({
            "id": case["id"], "method": method, "target_tokens": case["target_tokens"], "position": case["position"],
            "distractors": case["distractors"], "total_tokens": len(ids), "context_tokens": L, "suffix_tokens": len(suffix),
            "output": text, "answer": found.group(0) if found else None, "correct": bool(found and found.group(0) == case["code"]),
            "gold_nll": float(-logp[torch.arange(len(gold)), torch.tensor(gold, device=logp.device)].mean()),
            "kl_first": float(kl(ref[0], first_logp)), "kl_teacher": float(kl(ref[1], logp).mean()),
            "finite": bool(torch.isfinite(first).all()),
            "recon_rel_K": info.get("recon_rel", {}).get("K"), "recon_rel_V": info.get("recon_rel", {}).get("V"),
            "evidence_retained": None if kept is None or method == "fp16" else len(set(evidence) & set(kept.tolist())) / len(evidence),
            "kept_fp16": None if kept is None else int(len(kept)), "int2_positions": info["int2_positions"],
            "bytes": info["bytes"], "budget": info["budget"], "fp16_bytes": 4 * nd * L, "fraction_of_fp16": info["bytes"] / (4 * nd * L),
            "decode_extra_bytes": decode_extra, "live_total_bytes": info["bytes"] + decode_extra, "allocated_cache_bytes": live_bytes,
            "prefill_ms": prefill_ms, "score_ms": score_ms if method in ("question", "hybrid") else 0.0, "compress_ms": compress_ms,
            "suffix_ms": suffix_ms, "decode_ms": decode_ms, "new_tokens": len(new), "peak_allocated": peak, "prefill_peak": prefill_peak,
            "created_unix": time.time()})
    masks = None
    if case["id"] in ALIGNED:
        masks = {"id": case["id"], "evidence_tokens": evidence, "context_tokens": L, "evidence_text": case["evidence_text"], "kept": kept_sets}
    return rows, masks


@torch.no_grad()
def validate_reference(model, tok, cs, nd, shorten, out):
    """C18 gates: split prefill/decode equals full forward; 100% retention through the editing code
    reproduces ordinary generation."""
    split, same = [], []
    for case in cs[:8]:
        ids, boundary, _ = encode(tok, case, shorten)
        full = model(input_ids=torch.tensor([ids], device=model.device), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        K, V = prefill(model, ids[:boundary])
        got = forward(model, ids[boundary:], make_cache(K, V), boundary)[-1]
        split.append({"id": case["id"], "max_abs": (full - got).abs().max().item(), "logit_scale": full.abs().max().item(), "argmax_equal": int(full.argmax()) == int(got.argmax())})
    ids, boundary, _ = encode(tok, cs[0], True)
    gate, nonfinite_fp16 = verify_scoring(model, ids[:boundary], ids[boundary:])
    # Both gates run before the 180-prompt loop so a failure costs minutes, not an hour.
    print("split max", max(s["max_abs"] for s in split), "scoring diff", gate, "fp16 eager non-finite", nonfinite_fp16, flush=True)
    check(all(s["argmax_equal"] and s["max_abs"] <= SPLIT_TOL for s in split), f"split prefill differs from full forward: {split}")
    check(gate <= 1e-3, f"D13 gate: hooked attention differs from eager by {gate}")
    for case in cs:
        ids, boundary, _ = encode(tok, case, shorten)
        gen = model.generate(torch.tensor([ids], device=model.device), max_new_tokens=MAX_NEW, do_sample=False,
                             pad_token_id=tok.eos_token_id)[0, len(ids):].tolist()
        K, V = prefill(model, ids[:boundary])
        idx = torch.arange(boundary, device=model.device)                  # retain 100% through index_select
        cache = make_cache([k.index_select(2, idx) for k in K], [v.index_select(2, idx) for v in V])
        _, mine, _, _ = generate(model, tok, cache, {"append_from": None}, ids[boundary:], boundary)
        gen = [t for t in gen]
        n = len(mine)
        same.append({"id": case["id"], "identical": gen[:n] == mine and (n == MAX_NEW or gen[n] in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")))})
    res = {"split_vs_full": split, "full_retention_identical": sum(s["identical"] for s in same), "full_retention_n": len(same),
           "mismatched": [s["id"] for s in same if not s["identical"]], "scoring_vs_eager_max_abs": gate,
           "fp16_eager_nonfinite": nonfinite_fp16, "split_tolerance": SPLIT_TOL}
    write_json(out / "validation.json", res)
    print("validation", res["full_retention_identical"], "/", res["full_retention_n"], "scoring diff", gate, flush=True)
    check(not res["mismatched"], f"100% retention changed the greedy output on {res['mismatched']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--out", default="results/task2/kv")
    a = ap.parse_args()
    smoke = a.mode == "smoke"
    out = pathlib.Path(a.out)
    model, tok = load(smoke)
    cfg = model.config
    nd = cfg.num_hidden_layers * cfg.num_key_value_heads * (cfg.hidden_size // cfg.num_attention_heads)
    env.capture(f"task2_kv_{a.mode}", model=cfg._name_or_path, dtype=str(model.dtype), attn=cfg._attn_implementation, nd=nd)
    cs = cases()
    if smoke:
        cs = [c for c in cs if c["id"] in ALIGNED][:2]
    if not (out / "validation.json").exists():
        validate_reference(model, tok, cs, nd, smoke, out)
    done = {r["id"] for r in read_jsonl(out / "main.jsonl")} if (out / "main.jsonl").exists() else set()
    for n, case in enumerate(cs):
        if case["id"] in done:
            continue
        rows, masks = run_prompt(model, tok, case, nd, smoke)
        for r in rows:
            append_jsonl(out / "main.jsonl", r)
        if masks:
            append_jsonl(out / "aligned_masks.jsonl", masks)
        print(n + 1, "/", len(cs), case["id"], {r["method"]: int(r["correct"]) for r in rows}, flush=True)


if __name__ == "__main__":
    main()

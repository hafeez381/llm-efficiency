"""The one evaluation path every Task 1 condition uses (D7): perplexity windows, HellaSwag, calibration NLL."""
import math, torch
import torch.nn.functional as F


def _batches(seqs, bs):
    for i in range(0, len(seqs), bs):
        yield seqs[i:i + bs]


@torch.no_grad()
def token_nll(model, seqs, bs=8):
    """Summed NLL of tokens 1..n-1 for each sequence (no state across sequences, first token not scored)."""
    device, out = model.device, []
    for batch in _batches(seqs, bs):
        L = max(len(s) for s in batch)
        ids = torch.zeros(len(batch), L, dtype=torch.long)
        mask = torch.zeros(len(batch), L, dtype=torch.long)
        for j, s in enumerate(batch):
            ids[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1
        ids, mask = ids.to(device), mask.to(device)
        logits = model(input_ids=ids, attention_mask=mask).logits
        for j, seq in enumerate(batch):   # one sequence at a time keeps FP32 log-softmax small
            n = len(seq)
            lp = F.log_softmax(logits[j, :n - 1].float(), -1).gather(-1, ids[j, 1:n, None])[:, 0]
            out.append((-lp.sum().item(), n - 1))
    return out


def ppl(model, rows, bs=8):
    """Perplexity on locked windows. Each row's token_ids[0] is context only (score_target_offsets [1, n+1])."""
    for r in rows:
        assert r["score_target_offsets"] == [1, len(r["token_ids"])], "unexpected window layout"
    per = token_nll(model, [r["token_ids"] for r in rows], bs)
    nll, n = sum(p[0] for p in per), sum(p[1] for p in per)
    return {"N": n, "mean_nll": nll / n, "ppl": math.exp(nll / n), "per_window": per}


def calib_nll(model, seqs, bs=8):
    per = token_nll(model, seqs, bs)
    return sum(p[0] for p in per) / sum(p[1] for p in per)


@torch.no_grad()
def hellaswag(model, tok, examples, bs=16):
    """Per-example log-likelihood of each ending; acc and acc_norm (character-length normalized)."""
    items = []
    for ex in examples:
        c = tok(ex["ctx"])["input_ids"]
        for k, e in enumerate(ex["endings"]):
            whole = tok(ex["ctx"] + " " + e)["input_ids"]
            items.append((ex["order"], k, whole, len(c)))
    ll, device = {}, model.device
    for batch in _batches(items, bs):
        L = max(len(w) for _, _, w, _ in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, (_, _, w, _) in enumerate(batch):
            ids[j, :len(w)] = torch.tensor(w); mask[j, :len(w)] = 1
        ids = ids.to(device)
        logits = model(input_ids=ids, attention_mask=mask.to(device)).logits
        for j, (o, k, w, nc) in enumerate(batch):
            lp = F.log_softmax(logits[j, nc - 1:len(w) - 1].float(), -1)
            ll[(o, k)] = lp.gather(-1, ids[j, nc:len(w), None]).sum().item()
    rows, acc, accn = [], 0, 0
    for ex in examples:
        s = [ll[(ex["order"], k)] for k in range(4)]
        sn = [s[k] / len(ex["endings"][k]) for k in range(4)]
        p, pn = max(range(4), key=s.__getitem__), max(range(4), key=sn.__getitem__)
        acc += p == ex["label"]; accn += pn == ex["label"]
        rows.append({"order": ex["order"], "label": ex["label"], "ll": s, "chars": [len(e) for e in ex["endings"]], "pred": p, "pred_norm": pn})
    return {"n": len(examples), "acc": acc / len(examples), "acc_norm": accn / len(examples), "per_example": rows}

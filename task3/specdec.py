"""Exact speculative sampling (Leviathan et al. 2023, eq. 8 of the assignment) with cache rollback.

Both models sit behind a small interface (forward over new tokens, cache length, crop), so the toy Markov
test and the real Qwen models run the identical accept / residual / bonus code. Invariant after every round:
each cache holds exactly the returned sequence minus its last token (the target's always, the draft's at most).
"""
import time

import torch


class HFLM:
    """A causal LM with a DynamicCache. forward(ids) appends ids and returns FP32 logits for each new position."""

    def __init__(self, model):
        self.m, self.cache = model, None

    def reset(self):
        from transformers import DynamicCache
        self.cache = DynamicCache()

    def length(self):
        return self.cache.get_seq_length()

    @torch.no_grad()
    def forward(self, ids):
        x = torch.tensor([ids], device=self.m.device)
        return self.m(input_ids=x, past_key_values=self.cache, use_cache=True).logits[0].float()

    def crop(self, n):
        self.cache.crop(n)


class TableLM:
    """A Markov 'model' with next-token table T[v] = p(. | last token v); same interface as HFLM."""

    def __init__(self, table):
        self.logT, self.ids = table.clamp_min(1e-30).log(), []

    def reset(self):
        self.ids = []

    def length(self):
        return len(self.ids)

    def forward(self, ids):
        self.ids += list(ids)
        return self.logT[torch.tensor(ids)]

    def crop(self, n):
        del self.ids[n:]


class Timer:
    """Synchronized per-phase timers (draft, verify, accept, cache, prefill)."""

    def __init__(self, cuda):
        self.cuda, self.t, self.acc = cuda, None, {}

    def start(self):
        if self.cuda:
            torch.cuda.synchronize()
        self.t = time.perf_counter()

    def lap(self, name):
        if self.cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.acc[name] = self.acc.get(name, 0.0) + now - self.t
        self.t = now


def _sample(probs, u):
    """Inverse-CDF draw from an unnormalized probability vector with a given uniform u in [0, 1)."""
    cs = probs.cumsum(0)
    i = int(torch.searchsorted(cs, (u * cs[-1]).reshape(1)).item())
    return min(i, probs.numel() - 1)


def generate(target, prompt, max_new, seed, draft=None, gamma=0, eos=(), residual="positive", cuda=False, rounds=None):
    """Sample up to max_new tokens from the target's temperature-1 distribution.

    draft=None or gamma=0 gives plain target sampling, one target pass per token (the target-only baseline).
    residual="target" is the deliberately wrong sampler of the negative control (rejected tokens drawn from p).
    Returns the emitted tokens, per-phase times and counts; per-round records are appended to `rounds`.
    """
    g = torch.Generator().manual_seed(seed)
    U = lambda: torch.rand((), generator=g).item()
    eos = set(eos)
    tm = Timer(cuda)
    tm.start()
    target.reset()
    if len(prompt) > 1:
        target.forward(prompt[:-1])
    if draft is not None:
        draft.reset()
        if len(prompt) > 1:
            draft.forward(prompt[:-1])
    tm.lap("prefill")
    seq, out = list(prompt), []
    st = dict(rounds=0, proposed=0, examined=0, accepted=0, draft_forwards=0, target_passes=0, eos=False)
    while len(out) < max_new:
        remaining = max_new - len(out)
        g_eff = min(gamma, remaining - 1) if draft is not None else 0
        props, qs = [], []
        if g_eff > 0:                                    # draft proposal passes
            feed = seq[draft.length():]
            for _ in range(g_eff):
                q = torch.softmax(draft.forward(feed)[-1], -1)
                x = _sample(q, U())
                props.append(x); qs.append(q); feed = [x]
                if x in eos:                             # a proposal never continues past EOS
                    break
            st["draft_forwards"] += len(props)
        tm.lap("draft")
        P = torch.softmax(target.forward(seq[target.length():] + props)[-(len(props) + 1):], -1)  # one verification
        st["target_passes"] += 1
        tm.lap("verify")
        emitted, n_acc, stopped = [], 0, False
        for j, x in enumerate(props):                    # sequential accept tests, eq. (8)
            st["examined"] += 1
            if U() * qs[j][x].item() < P[j, x].item():
                emitted.append(x); n_acc += 1
                if x in eos:
                    stopped = True
                    break
            else:
                r = (P[j] - qs[j]).clamp_min(0) if residual == "positive" else P[j]
                emitted.append(_sample(r if r.sum() > 0 else P[j], U()))
                stopped = True
                break
        if not stopped:                                  # every proposal accepted: bonus token from the target
            emitted.append(_sample(P[len(props)], U()))
        tm.lap("accept")
        seq += emitted; out += emitted
        target.crop(len(seq) - 1)                        # rollback / advancement to the returned sequence
        if draft is not None:
            draft.crop(min(draft.length(), len(seq) - 1))
        tm.lap("cache")
        assert target.length() == len(seq) - 1 and (draft is None or draft.length() <= len(seq) - 1)
        st["rounds"] += 1; st["proposed"] += len(props); st["accepted"] += n_acc
        if rounds is not None:
            rounds.append(dict(proposed=len(props), examined=min(len(props), n_acc + (n_acc < len(props))),
                               accepted=n_acc, emitted=len(emitted), cap_cut=g_eff < gamma and draft is not None,
                               eos_proposed=any(x in eos for x in props)))
        if emitted[-1] in eos:
            st["eos"] = True
            break
    st["truncated"] = not st["eos"] and len(out) >= max_new
    st["times"] = tm.acc
    return out, st

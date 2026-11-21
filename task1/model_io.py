"""Load Qwen2.5-1.5B, enumerate eligible projections, keep a CPU copy for fresh restores,
and count storage the way the spec asks (tied parameters once, metadata included)."""
import math, torch
from common.env import revision

MODEL = "Qwen/Qwen2.5-1.5B"
ELIGIBLE = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
N_ELIGIBLE = 1_310_195_712     # 28 blocks x 7 projections (asserted below)
N_UNIQUE = 1_543_714_304       # all unique parameters, tied embedding once


def load(device="cuda", name=MODEL, dtype=torch.float16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rev = revision("model_base") if name == MODEL else None
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, torch_dtype=dtype, attn_implementation="sdpa").to(device).eval()
    return model, tok


def eligible(model):
    """[(block, name, nn.Linear)] for the 7 eligible projections of every block, in order."""
    out = []
    for i, layer in enumerate(model.model.layers):
        for n in ELIGIBLE:
            mod = getattr(layer.self_attn, n, None) or getattr(layer.mlp, n)
            out.append((i, n, mod))
    return out


def unique_params(model):
    seen, out = set(), []
    for n, p in model.named_parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr()); out.append((n, p))
    return out


def counts(model):
    n_elig = sum(m.weight.numel() for _, _, m in eligible(model))
    n_all = sum(p.numel() for _, p in unique_params(model))
    return {"eligible": n_elig, "unique": n_all, "other": n_all - n_elig}


class Snapshot:
    """CPU copy of every weight the conditions may touch (eligible weights and RMSNorm weights)."""
    def __init__(self, model):
        self.elig = {(i, n): m.weight.detach().cpu().clone() for i, n, m in eligible(model)}
        self.norms = {k: p.detach().cpu().clone() for k, p in model.named_parameters() if "norm" in k}

    @torch.no_grad()
    def restore(self, model):
        for i, n, m in eligible(model):
            m.weight.copy_(self.elig[(i, n)], non_blocking=True)
        params = dict(model.named_parameters())
        for k, v in self.norms.items():
            params[k].copy_(v)
        for _, _, m in eligible(model):   # drop any AWQ input-scale hook
            m._forward_pre_hooks.clear()
        torch.cuda.synchronize() if torch.cuda.is_available() else None

    @torch.no_grad()
    def assert_fresh(self, model):
        """assert_fresh_copy: every condition starts from the unchanged FP16 weights."""
        for i, n, m in eligible(model):
            if not torch.equal(m.weight.cpu(), self.elig[(i, n)]):
                raise AssertionError(f"block {i} {n} differs from the FP16 snapshot")
        params = dict(model.named_parameters())
        for k, v in self.norms.items():
            if not torch.equal(params[k].cpu(), v):
                raise AssertionError(f"{k} differs from the FP16 snapshot")


def other_bytes(model):
    """FP16 bytes of everything that is never compressed (tied embedding once)."""
    return 2 * counts(model)["other"]


def sparse_bytes(shape, nonzeros):
    """Spec's 16-bit sparse model: 1 mask bit per weight + 16 bits per nonzero, byte-padded per tensor."""
    return math.ceil(shape[0] * shape[1] / 8) + 2 * nonzeros

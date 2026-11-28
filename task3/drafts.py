"""Drafts by name: 'original', or an adapter merged in FP32 into a fresh 0.5B backbone and cast to FP16 (C28)."""
import pathlib, time

import torch

from .common import DRAFT, load_model

TRAIN = pathlib.Path("results/task3/train")


def merged(name, device="cuda"):
    """Returns (FP16 model, merge seconds). The merge never touches the original backbone used elsewhere."""
    if name == "original":
        return load_model(DRAFT, device), 0.0
    from peft import PeftModel
    t0 = time.perf_counter()
    base = load_model(DRAFT, "cpu", torch.float32)
    m = PeftModel.from_pretrained(base, str(TRAIN / name / "adapter")).merge_and_unload()
    m = m.half().to(device).eval()
    return m, time.perf_counter() - t0


def unmerged(name, device="cuda"):
    """The PEFT wrapper over the FP16 backbone with FP32 adapters (timed once, not the primary comparison)."""
    from peft import PeftModel
    return PeftModel.from_pretrained(load_model(DRAFT, device), str(TRAIN / name / "adapter")).eval()

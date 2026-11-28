"""Run the course's prefix-bank generator unchanged except for one compatibility shim.

The course script passes `generator=` to `model.generate`, which transformers 4.57.1 rejects as an unused model
kwarg. The shim removes it and seeds the CUDA RNG with that generator's seed (6304 + 10007 j, +123 for the draft),
so each prompt keeps its documented seed. The bank is then copied into results/ for the record.
"""
import argparse, os, shutil, sys

import torch
import transformers

from common.io import COURSE

sys.path.insert(0, str(COURSE / "scripts"))
import setup_data  # noqa: E402

_orig = transformers.GenerationMixin.generate


def _generate(self, *args, generator=None, **kw):
    if generator is not None:
        torch.manual_seed(generator.initial_seed())
    return _orig(self, *args, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="results/task3/banks")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    transformers.GenerationMixin.generate = _generate
    setup_data.prefix_banks(setup_data.revisions(False), overwrite=True, limit=a.limit)
    dest = setup_data.BANK / "prefix_banks_locked.jsonl.gz"
    shutil.copy(dest, f"{a.out}/course_prefix_banks_locked.jsonl.gz")
    print("course banks at", dest, flush=True)


if __name__ == "__main__":
    main()

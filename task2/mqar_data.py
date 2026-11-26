"""Training stream from the course generator; development and test from the frozen files."""
import functools
import sys

import torch

from common.guards import assert_locked_data, check
from common.io import COURSE, read_jsonl

sys.path.insert(0, str(COURSE / "scripts"))
from mqar_generator import make_example, validate  # noqa: E402

KS, REGIMES = (4, 8, 16), ("near", "far", "mixed")


def collate(rows):
    return {k: torch.tensor([r[k] for r in rows]) for k in ("tokens", "query_positions", "answer_ids",
                                                          "source_positions", "distances")}


def train_batch(seed, K, regime, update, batch=32):
    """Index i = (seed - 6304) * 144,000 + 32u + b: every operator sees identical batches (S7)."""
    start = (seed - 6304) * 144_000 + batch * update
    return collate([make_example("train", K, regime, start + b) for b in range(batch)])


@functools.lru_cache(maxsize=None)
def frozen(split):
    check(split in ("development", "test"), f"assert_mqar_frozen: unknown split {split}")
    rows = read_jsonl(assert_locked_data(f"data/mqar/mqar_{split}.jsonl.gz"))
    for r in rows:
        validate(r)
    return {(K, g): collate([r for r in rows if r["K"] == K and r["regime"] == g]) for K in KS for g in REGIMES}

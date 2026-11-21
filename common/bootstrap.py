"""Paired percentile bootstrap over a shared unit index (examples, windows or prompts).

Working doc S2: 10,000 resamples, seed 6304, for every task (Task 2 needs >= 2,000).
`stat` maps an index array to the statistic of one arm, so pooled statistics such as
perplexity (sum NLL / sum tokens, then exp) are recomputed per resample, as the spec requires.
"""
import numpy as np


def paired(stat_a, stat_b, n_units, resamples=10_000, seed=6304):
    rng = np.random.default_rng(seed)
    full = np.arange(n_units)
    point = stat_a(full) - stat_b(full)
    diffs = np.empty(resamples)
    for r in range(resamples):
        idx = rng.integers(0, n_units, n_units)
        diffs[r] = stat_a(idx) - stat_b(idx)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci95": [float(lo), float(hi)], "resamples": resamples, "seed": seed, "n_units": n_units}


def mean_stat(values):
    v = np.asarray(values, dtype=float)
    return lambda idx: v[idx].mean()


def ppl_stat(nll_sums, n_tokens):
    """Pooled perplexity over resampled whole windows."""
    s, n = np.asarray(nll_sums, float), np.asarray(n_tokens, float)
    return lambda idx: float(np.exp(s[idx].sum() / n[idx].sum()))

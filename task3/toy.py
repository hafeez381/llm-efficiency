"""C23: Pearson chi-square test of the sampler on a three-symbol Markov toy (27 joint length-3 sequences)."""
import argparse, itertools

import torch
from scipy.stats import chisquare

from common.io import write_json
from .specdec import TableLM, generate

BOS = 3                                            # the 'prompt' token; symbols are 0, 1, 2
P = torch.tensor([[0.60, 0.30, 0.10, 0], [0.05, 0.25, 0.70, 0], [0.40, 0.05, 0.55, 0], [0.50, 0.30, 0.20, 0]], dtype=torch.float64)
Q = torch.tensor([[0.20, 0.30, 0.50, 0], [0.60, 0.30, 0.10, 0], [0.30, 0.40, 0.30, 0], [0.10, 0.20, 0.70, 0]], dtype=torch.float64)


def joint(T):
    """Exact law of the first three symbols after BOS."""
    T = T.double()
    return {s: (T[BOS, s[0]] * T[s[0], s[1]] * T[s[1], s[2]]).item() for s in itertools.product(range(3), repeat=3)}


def run(n, residual, gamma=2, seed0=0):
    counts = {s: 0 for s in itertools.product(range(3), repeat=3)}
    tgt, dr = TableLM(P), TableLM(Q)
    for i in range(n):
        out, _ = generate(tgt, [BOS], 3, seed0 + i, draft=dr, gamma=gamma, residual=residual)
        counts[tuple(out)] += 1
    law = joint(P)
    keys = sorted(counts)
    obs = [counts[k] for k in keys]
    z = sum(law.values())                         # equals 1 up to float rounding
    exp = [n * law[k] / z for k in keys]
    stat, p = chisquare(obs, exp)
    return dict(residual=residual, n=n, gamma=gamma, chi2=float(stat), dof=len(keys) - 1, p=float(p),
                min_expected=min(exp), table=[dict(seq="".join(map(str, k)), joint=law[k], observed=o, expected=e)
                                              for k, o, e in zip(keys, obs, exp)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--out", default="results/task3/chi2.json")
    a = ap.parse_args()
    good, bad = run(a.n, "positive"), run(a.n, "target")
    res = dict(correct=good, wrong_residual=bad, gate=good["p"] >= 0.01 and bad["p"] < 0.01)
    write_json(a.out, res)
    print(f"correct p={good['p']:.4f} chi2={good['chi2']:.1f}  wrong p={bad['p']:.3g} chi2={bad['chi2']:.1f}  gate={res['gate']}")
    assert res["gate"], "D15 gate failed"


if __name__ == "__main__":
    main()

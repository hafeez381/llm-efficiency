"""D4: exact multiple-choice knapsack over blocks. Minimize summed probe dNLL subject to packed bytes."""
import math


def dp_allocate(delta, block_bytes, budget, fixed, unit=4096):
    """delta[l][b], block_bytes[l][b] for b in bits; returns ({l: b}, predicted sum delta, total bytes)."""
    L = len(delta); bits = sorted(delta[0])
    cap = (budget - fixed) // unit
    INF = float("inf")
    best = {0: (0.0, [])}
    for l in range(L):
        nxt = {}
        for used, (cost, choice) in best.items():
            for b in bits:
                u = used + math.ceil(block_bytes[l][b] / unit)
                if u > cap:
                    continue
                c = cost + delta[l][b]
                if c < nxt.get(u, (INF,))[0]:
                    nxt[u] = (c, choice + [b])
        best = {}
        for u, v in sorted(nxt.items()):   # keep only Pareto states: fewer units must mean higher cost
            if not best or v[0] < min(x[0] for x in best.values()):
                best[u] = v
    assert best, "no allocation fits the budget"
    cost, choice = min(best.values(), key=lambda x: x[0])
    total = fixed + sum(block_bytes[l][b] for l, b in enumerate(choice))
    assert total <= budget
    return choice, cost, total

"""Small-canvas reference for the order-only proposal. Does not run a model.

Input prior: normalized full-support probabilities over pairs of free positions
on one canvas. Inputs e and lexical are aligned with physical positions.
Committed content has lexical value 1, other committed tokens have value 0.
The first committed stop is at boundary, or boundary is the canvas length.
"""

from itertools import combinations, product
from math import fsum, isclose, log, log1p, prod
from random import Random


def binary_kl(x, p):
    if x == p:
        return 0.0
    return x * log(x / p) + (1 - x) * (log1p(-x) - log1p(-p))


def project(prior, e, lexical, boundary, epsilon):
    """Return new pair probabilities, one-step exposure, selected event and pressure."""
    assert 0 <= boundary <= len(e) == len(lexical) and epsilon >= 0
    assert all(0 <= a <= 1 and 0 <= b <= 1 - a + 1e-12 for a, b in zip(e, lexical))
    assert all(v > 0 for v in prior.values()) and isclose(
        fsum(prior.values()), 1.0, abs_tol=1e-12
    )
    free = sorted({j for pair in prior for j in pair})
    assert set(prior) == set(combinations(free, 2))
    suffix = [0.0] * len(e)
    total = 0.0
    for j in reversed(range(boundary)):
        suffix[j] = total
        total += lexical[j]
    r = {
        (i, j): (e[i] * suffix[i] + (1 - e[i]) * e[j] * suffix[j]) / max(1.0, total)
        for i, j in prior
    }
    base = fsum(prior[s] * r[s] for s in prior)
    active = {
        s
        for s in prior
        if s[0] == 0 and free[1] < boundary and s[1] > free[1] and r[s] <= base
    }
    p = fsum(prior[s] for s in active)
    w = fsum(
        prior[s] * (1 - prod(1 - e[j] for j in s if j < boundary))
        for s in prior
        if 0 not in s
    )
    strength = lexical[0] * w
    if not (0 < p < 1 and strength > 0 and epsilon > 0):
        return prior.copy(), r, active, w
    target = p + (1 - p) * strength / (1 + strength)
    if target >= 1:  # no representable interior increase
        return prior.copy(), r, active, w
    if binary_kl(target, p) > epsilon:
        lo, hi = p, target
        for _ in range(60):
            mid = (lo + hi) / 2
            if binary_kl(mid, p) <= epsilon:
                lo = mid
            else:
                hi = mid
        target = lo
    q = {
        s: v * (target / p if s in active else (1 - target) / (1 - p))
        for s, v in prior.items()
    }
    return q, r, active, w


def verify():
    def close(x, y):
        return isclose(x, y, rel_tol=1e-10, abs_tol=1e-12)

    rng = Random(42)
    count = changed = 0
    for n in range(2, 9):
        for boundary in range(n + 1):
            for mode in (
                "mixed",
                "no_stop",
                "all_stop",
                "no_lexical",
                "uniform",
                "zero_budget",
            ):
                for _ in range(10):
                    free = [
                        i for i in range(n) if i != boundary and rng.random() < 0.87
                    ]
                    if len(free) < 2:
                        continue
                    e = [float(i == boundary) for i in range(n)]
                    lex = [
                        float(i != boundary and rng.random() < 0.5) for i in range(n)
                    ]
                    for i in free:
                        e[i] = (
                            0.0
                            if mode == "no_stop"
                            else 1.0
                            if mode == "all_stop"
                            else rng.random()
                        )
                        lex[i] = (
                            0.0 if mode == "no_lexical" else rng.random() * (1 - e[i])
                        )
                    raw = {
                        s: 1.0 if mode == "uniform" else 10 ** rng.uniform(-4, 2)
                        for s in combinations(free, 2)
                    }
                    p = {s: v / fsum(raw.values()) for s, v in raw.items()}
                    eps = 0.0 if mode == "zero_budget" else 0.05
                    q, r, good, w = project(p, e, lex, boundary, eps)
                    assert all(v > 0 for v in q.values()) and close(
                        fsum(q.values()), 1.0
                    )
                    for s in p:
                        # Enumerate all four independent stop/no-stop outcomes.
                        ref = 0.0
                        for flags in product((False, True), repeat=2):
                            chance = prod(
                                e[i] if f else 1 - e[i] for i, f in zip(s, flags)
                            )
                            b = min([boundary] + [i for i, f in zip(s, flags) if f])
                            ref += (
                                chance
                                * sum(lex[b + 1 : boundary])
                                / max(1.0, sum(lex[:boundary]))
                            )
                        assert close(r[s], ref)
                    assert fsum((q[s] - p[s]) * r[s] for s in p) <= 1e-12
                    assert fsum(q[s] * log(q[s] / p[s]) for s in p) <= eps + 1e-12
                    change = fsum(q[s] - p[s] for s in good)
                    assert close(change, 0.5 * fsum(abs(q[s] - p[s]) for s in p))
                    gain = fsum(q[s] - p[s] for s in p if 0 in s)
                    assert gain >= -1e-12
                    if not good or not w or not lex[0] or not eps:
                        assert q == p
                    if change > 1e-10:
                        changed += 1
                        assert gain > 0
                    count += 1
    assert changed
    print(
        f"PASS: {count} synthetic states, {changed} nontrivial projections. No model used."
    )


if __name__ == "__main__":
    verify()

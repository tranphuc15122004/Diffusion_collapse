"""python -m experiments.reach_dev.pool.next.warm.test_score      the formulas against enumeration, no saved run needed"""
import collections, itertools
import numpy as np
from experiments.reach_dev.pool.next.final.score import Cell
from experiments.reach_dev.pool.next.warm import score as S


def brute(w, g, k):
    """every outcome of k draws: probability and Unit"""
    w = np.array(w, float) / sum(w); return [(np.prod(w[list(c)]), [g[j] for j in c]) for c in itertools.product(range(len(w)), repeat=k)]


def main():
    rng = np.random.default_rng(3)
    for w, g in (((1, 3), (0, None)), ((2, 1, 1), (0, 0, 1)), ((1, 2, 3), (0, 1, 2)), ((1, 1), (None, None)), ((1, 1), (0, 0))):
        u = S.law(w, g, 5); B = [(p, S.batch(x, 5)) for p, x in brute(w, g, 8)]; assert abs(sum(p for p, _ in B) - 1) < 1e-9
        for k in ('n', 'a', 'two', 'v'): assert np.allclose(getattr(u, k), sum(p * np.asarray(getattr(b, k), float) for p, b in B), atol=1e-9), (w, g, k)
        t = S.law((3, 1, 2), (0, 1, None), 5); assert np.allclose(S.gap(u, t), sum(p * S.gap(b, t) for p, b in B), atol=1e-9) and np.allclose(S.gap(u, u)[[0, 2, 8, 10]], 0) and np.allclose(S.gap(u, t)[8], -S.gap(t, u)[8])
    a, b = S.batch([0, 0, 1] + [None] * 5, 4), S.batch([2, 2] + [None] * 6, 4); assert abs(S.gap(a, b)[8] - 2 / 3) < 1e-12 and a.v[2] == a.v[1] + a.v[4]
    for _ in range(200):  # the same numbers as the scorer of the paper
        X, Y = ([[None if x > 3 else int(x) for x in rng.integers(0, 6, 8)] for _ in range(3)] for _ in range(2)); g = S.across({k: S.batch(d, 4) for k, d in enumerate(X)}, {k: S.batch(d, 4) for k, d in enumerate(Y)}); c, d = Cell(X, 4), Cell(Y, 4); assert np.allclose(g[8], c.same(d)) and np.allclose(g[[0, 2, 3]], c.v - d.v)
    x = S.chosen(list(range(16)), [None if k % 5 == 0 else k / 4 for k in range(16)], 16, 'x', 64); assert all(u.v[2] == 8 for u in x.values()); e = S.chosen([0, 1, None, 0] * 4, [2.] * 16, 4, 'y', 64); assert np.allclose(e['uniform'].v, e['weighted'].v) and np.isclose(S.chosen([0] * 8 + [None] * 8, [5.] * 8 + [-5.] * 8, 1, 'z')['top'].v[0], 100)
    e = S.chosen([0] * 4 + [1] * 4 + [None] * 8, [0.] * 16, 2, 'w', 20000)['uniform'].v; assert abs(e[0] - 50) < .5
    A = [['Karl Malone'], ['A', 'As'], ['Brazil']]; assert [S.whole(t, A) for t in ('Moses Malone', 'karl malone.', 'The country is Brazil', 'Answer: Brazil', '', None, 'As')] == [None, 0, None, 2, None, None, 1]
    assert np.isnan(S.ratio([0, 0], [0, 0])[0]) and S.ci([1, 1, 1]) == [1, 1, 1]; print('SCORE TESTS PASSED')


if __name__ == '__main__': main()

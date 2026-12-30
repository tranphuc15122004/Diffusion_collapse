"""Exploration on the development questions (both halves had been opened before): other laws over the finished answers of the stored trees. Spellings of one answer are merged with branch.key, as in the locked TWIG.
p^a x odds^b for a few exponents, and `cover`: the law of eight independent draws that maximises the expected number of different right answers when the check's P(Yes) is taken at its word (no exponent)."""
import math, sys
import numpy as np
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.backward.bundle import STORED
from experiments.reach_dev.pool.next.branch import CAP, key
from experiments.reach_dev.pool.next.open.score_short import OLD
from experiments.reach_dev.pool.next.twoway.score import ci
clip = lambda v: max(-CAP, min(CAP, v))


def cover(c, k=8):
    """argmax of sum c (1 - (1 - q)^k) over the simplex: (1 - q)^(k - 1) = level / c where that is below one"""
    f = lambda t: np.maximum(0, 1 - np.exp((t - np.log(c)) / (k - 1))); lo, hi = np.log(c).min() - 60, np.log(c).max()
    for _ in range(70):
        t = (lo + hi) / 2; lo, hi = (t, hi) if f(t).sum() > 1 else (lo, t)
    q = f((lo + hi) / 2); return q / q.sum() if q.sum() > 0 else (c == c.max()) / (c == c.max()).sum()


LAWS = {f'p^{a} odds^{b}': (lambda p, o, a=a, b=b: p ** a * np.exp(b * o)) for a, b in ((1, 1), (1, 0), (1, .5), (1, 1.5), (1, 2), (.75, 1), (.5, 1), (.25, 1), (.5, .5), (.75, 1.5), (.5, 1.5), (.5, 2), (.25, 2), (0, 1))}
LAWS['p x P(Yes)'] = lambda p, o: p / (1 + np.exp(-o))
LAWS['cover P(Yes)'] = lambda p, o: cover(1 / (1 + np.exp(-o)))
LAWS['cover p x odds'] = lambda p, o: cover(p * np.exp(o))
for m in sys.argv[1:] or C.MODELS:
    V, base = {}, {}
    for h in 'AB':
        C.open_half(h); d = C.Data(STORED[h], m, set(C.GOLD)); base.update(zip(d.ids, d.base))
        for r in OLD:
            if r['model'] != m or r['data'] != h: continue
            i, M = r['id'], {}
            for j, x, used, _ in r['trees']['left']:
                t = r['say'][j].rstrip('.'); e = M.setdefault(key(t), [0., -99., t, -99.]); e[0] += math.exp(x)
                if x > e[3]: e[1], e[2], e[3] = clip(r['marks'][j]), t, x
            if not M: V[i] = {n: tuple(base[i])[:2] for n in LAWS}; continue
            p, o = np.array([e[0] for e in M.values()]), np.array([e[1] for e in M.values()]); g = [int(C.right(i, e[2])) for e in M.values()]; V[i] = {}
            for n, f in LAWS.items():
                q = f(p, o); q = q / q.sum(); mass = {}
                for a, b in zip(g, q):
                    if a >= 0: mass[a] = mass.get(a, 0.) + b
                w = np.minimum(np.array(list(mass.values()) or [0.]), 1); V[i][n] = 100 * w.sum(), (1 - (1 - w) ** 8).sum()
    ids = sorted(V); old = np.array([V[i]['p^1 odds^1'] for i in ids]); B = np.array([tuple(base[i])[:2] for i in ids]); print(f'== {m}, {len(ids)} questions: Acc, different right answers; difference from p x odds\n  SCOUT            {B[:, 0].mean():5.2f} {B[:, 1].mean():.3f}')
    for n in LAWS: x = np.array([V[i][n] for i in ids]); a, b = ci(x[:, 0] - old[:, 0]), ci(x[:, 1] - old[:, 1]); print(f'  {n:16s} {x[:, 0].mean():5.2f} {x[:, 1].mean():.3f}   {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]  {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]')

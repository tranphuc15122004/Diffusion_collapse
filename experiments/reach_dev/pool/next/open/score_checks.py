"""PREREG_LEAVES.md, addition 6: p x odds with other checks, on the stored trees of the development questions. Trees without a right answer count as zero for every law."""
import json, math, sys
import numpy as np
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.branch import CAP, key
from experiments.reach_dev.pool.next.open.score_short import OLD
from experiments.reach_dev.pool.next.twoway.score import ci
yes = lambda v: 1 / (1 + math.exp(-v)); clip = lambda v: max(-CAP, min(CAP, v)); mean = lambda *a: [sum(x) / len(x) for x in zip(*a)]
KINDS = dict(K1=lambda r: r['conditions'], K2=lambda r: mean(*r['list']), K3=lambda r: mean(r['conditions'], mean(*r['list'])), K4=lambda r: [a - b for a, b in zip(r['conditions'], r['blank'])], K5=lambda r: mean(r['conditions'], r['dialog']))
# thought of after the first numbers (addition 7): the chance of Yes in place of the odds
LAWS = {k: (f, lambda v: math.exp(clip(v))) for k, f in KINDS.items()}; LAWS.update({k + ' P': (KINDS[k], yes) for k in ('K1', 'K2', 'K3', 'K5')})
LAWS['K6 P'] = (lambda r: mean(r['conditions'], r['dialog'], mean(*r['list'])), yes); LAWS['K6'] = (LAWS['K6 P'][0], lambda v: math.exp(clip(v)))
for m in C.MODELS:
    try: R = {r['id']: r for r in map(json.loads, open(f'experiments/reach_dev/pool/next/open/out/0c_{m}.jsonl'))}
    except FileNotFoundError: continue
    V, half, rank, n = {}, {}, {k: [] for k in LAWS}, 0
    for r in OLD:
        if r['model'] != m: continue
        C.open_half(r['data']); say = list(dict.fromkeys(r['say'][j].rstrip('.') for j, *_ in r['trees']['left'])); i = r['id']
        if i not in C.GOLD or not say: continue
        g = {t: int(C.right(i, t)) for t in say}; n += 1
        if max(g.values()) < 0 or i not in R: continue
        p = {t: sum(math.exp(x) for j, x, *_ in r['trees']['left'] if r['say'][j].rstrip('.') == t) for t in say}; half[i] = r['data']; V[i] = []
        for k, (f, how) in LAWS.items():
            o = dict(zip(say, f(R[i]))); q = np.array([p[t] * how(o[t]) for t in say]); q /= q.sum(); w = {}
            for t, x in zip(say, q):
                if g[t] >= 0: w[g[t]] = w.get(g[t], 0.) + x
            w = np.minimum(np.array(list(w.values())), 1); V[i].append((100 * w.sum(), (1 - (1 - w) ** 8).sum()))
            a, b = [o[t] for t in say if g[t] >= 0], [o[t] for t in say if g[t] < 0]
            if b: rank[k].append(np.mean([(x > y) + .5 * (x == y) for x in a for y in b]))
    X, h = np.array([V[i] for i in V]), np.array([half[i] for i in V]); s = len(V) / n; print(f'== {m}: {len(V)} trees with a right answer read, of {n} trees. Means below are over these trees; the last columns are scaled to all trees')
    for j, k in enumerate(LAWS):
        d = X[:, j] - X[:, 0]; a, b = ci(d[:, 0]), ci(d[:, 1]); print(f'  {k:5s} ranks right {np.mean(rank[k]):.3f} | Acc {X[:, j, 0].mean():.2f} {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}] A {d[h == "A", 0].mean():+.2f} B {d[h == "B", 0].mean():+.2f} | answers {X[:, j, 1].mean():.3f} {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] | all trees {a[0] * s:+.2f} {b[0] * s:+.3f}')

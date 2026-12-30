"""PREREG_LEAVES.md, addition 7. python -m experiments.reach_dev.pool.next.open.score_canvas"""
import json, math
import numpy as np
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.backward.bundle import STORED
from experiments.reach_dev.pool.next.branch import CAP
from experiments.reach_dev.pool.next.open.score_short import O, laws, value
from experiments.reach_dev.pool.next.twoway.score import ci
clip = lambda v: max(-CAP, min(CAP, v)); rows = lambda f: [json.loads(l) for l in open(O + f)]
for m in C.MODELS:
    try: R = rows(f'0e_{m}.jsonl')
    except FileNotFoundError: continue
    print('==', m)
    for c in (16, 32, 128):
        X = []
        for r in R:
            if r['long'] and r['cells'] == c: e = sum(math.exp(l[1] + clip(l[2])) for l in r['leaves']); o = r['open'][0] * math.exp(-CAP); X.append((e / (e + o), sum(math.exp(l[1]) for l in r['leaves']), r['seconds'], r['id'], max(r['leaves'], key=lambda l: l[1] + clip(l[2]))[0] if r['leaves'] else ''))
        if X: q = np.array([x[0] for x in X]); print(f'  open prompts, {c:3d} cells ({len(X)}): share of q on finished scraps, mean {q.mean():.3f}, above .1: {(q > .1).sum()}, above .5: {(q > .5).sum()}; p of them {np.mean([x[1] for x in X]):.4f}; {np.mean([x[2] for x in X]):.1f} s |', [(x[3][-3:], round(x[0], 2), x[4][:22]) for x in sorted(X, reverse=True)[:5]])
    base = {}
    for h in 'AB': C.open_half(h); d = C.Data(STORED[h], m, set(C.GOLD)); base.update(zip(d.ids, d.base))
    def expected(r):  # an unfinished leaf counts as wrong here, for every canvas alike
        e = [(l[0].rstrip('.'), math.exp(l[1] + clip(l[2]))) for l in r['leaves'] if l[3]]; o = (r['open'][0] if 'open' in r else sum(math.exp(l[1]) for l in r['leaves'] if not l[3]) + r['cost']['lost']) * math.exp(-CAP); s = sum(x for _, x in e) + o; return value(r['id'], [(t, x / s) for t, x in e])
    new = {r['id']: r for r in R if not r['long'] and r['id'] in C.GOLD}
    try: old = {r['id']: r for r in rows(f'a1_{m}.jsonl') if r['cells'] == 64}
    except FileNotFoundError: old = {}
    ids = [i for i in new if i in old and i in base]
    if ids:
        a, b, s = (np.array([v for v in L]) for L in ([expected(old[i]) for i in ids], [expected(new[i]) for i in ids], [tuple(base[i])[:2] for i in ids])); x, y = ci(b[:, 0] - a[:, 0]), ci(b[:, 1] - a[:, 1])
        print(f'  short, {len(ids)} questions: SCOUT {s[:, 0].mean():.2f} {s[:, 1].mean():.3f} | 64 cells {a[:, 0].mean():.2f} {a[:, 1].mean():.3f} | 32 cells {b[:, 0].mean():.2f} {b[:, 1].mean():.3f}: {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}] {y[0]:+.3f} [{y[1]:+.3f}, {y[2]:+.3f}]; {np.mean([new[i]["seconds"] for i in ids]):.2f} s')

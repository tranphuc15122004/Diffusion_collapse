"""What a smaller tree would lose: the stored trees of all development questions (16 cells), cut after fewer rows. Exact expected values; finished answers only, p x odds."""
import json, math
import numpy as np
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.backward.bundle import STORED
from experiments.reach_dev.pool.next.open.score_short import OLD, laws, value
from experiments.reach_dev.pool.next.twoway.score import ci
for m in C.MODELS:
    V, base = {}, {}
    for h in 'AB':
        C.open_half(h); d = C.Data(STORED[h], m, set(C.GOLD)); base.update(zip(d.ids, d.base))
        for r in OLD:
            if r['model'] != m or r['data'] != h: continue
            for n in (16, 32, 48, 64, 80, 96, 112):
                L = [[r['say'][j], x, r['marks'][j], 1] for j, x, used, _ in r['trees']['left'] if used <= n]; V[r['id'], n] = value(r['id'], laws(L)['cu']) if L else tuple(base[r['id']])[:2]
    ids = sorted({i for i, _ in V}); full = np.array([V[i, 112] for i in ids]); print(f'== {m}, {len(ids)} questions | rows: Acc, different right answers, difference from 112 rows')
    for n in (16, 32, 48, 64, 80, 96, 112):
        x = np.array([V[i, n] for i in ids]); a, b = ci(x[:, 0] - full[:, 0]), ci(x[:, 1] - full[:, 1]); print(f'  {n:3d}  {x[:, 0].mean():.2f} {x[:, 1].mean():.3f}   {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]  {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]')

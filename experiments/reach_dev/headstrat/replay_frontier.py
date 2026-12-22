"""Selection-data replay (seeds 1414/1515): how support width and penalty shape trade accuracy for groups, head-only repulsion.
Usage: python replay_frontier.py HOST LOGDIR CELLDIR...   Exploratory; nothing here is confirmation."""
import glob, json, sys
from pathlib import Path
import numpy as np
from replay import head_law, outcome_table, M
R = 60
VARIANTS = [('iid', .95, None)] + [('hard', s, None) for s in (.5, .7, .8, .9, .95)] + [('soft', .95, a) for a in (.5, 1., 2.)]

def main():
    host, logdir, dirs = sys.argv[1], sys.argv[2], sys.argv[2:]
    table = outcome_table(dirs)
    cells = []
    for f in sorted(glob.glob(f'{logdir}/*_{host}.json')):
        r = json.loads(Path(f).read_text()); z = np.load(f[:-5] + '.npz')
        com = [int(np.nonzero(z['masked'][:, d])[0].max()) for d in range(M)]
        laws = []
        for d in sorted(range(M), key=lambda d: (com[d], d)):
            q = head_law(z['raw'][com[d], d].astype(float), .6); k = q > 0
            laws.append((z['ids'][com[d], d][k], q[k]))
        cells.append((r, laws))
    qs = sorted({r['id'] for r, _ in cells}); base = None
    for kind, s, a in VARIANTS:
        rng = np.random.default_rng(1); acc, grp = {q: [] for q in qs}, {q: [] for q in qs}
        for r, laws in cells:
            H = G = 0
            for _ in range(R):
                cnt, got = {}, set()
                for ids, q in laws:
                    o = np.argsort(-q); keep = o[:np.searchsorted(np.cumsum(q[o]), s * .999) + 1]
                    c = np.array([cnt.get(int(t), 0) for t in ids], float)
                    if kind == 'iid': w = q.copy()
                    elif kind == 'soft': w = q / (1 + c) ** a
                    else:
                        # repel only towards the core support; the untilted draw is kept when the head is still free
                        w = np.zeros_like(q); w[keep] = q[keep] * np.exp(-15.2 * (c[keep] - c[keep].min()))
                    h = int(ids[rng.choice(len(ids), p=w / w.sum())]); cnt[h] = cnt.get(h, 0) + 1
                    t = table.get((r['id'], h))
                    if t:
                        ks = list(t); g = ks[rng.choice(len(ks), p=np.array([t[x] for x in ks]) / sum(t.values()))]
                        if g is not None: H += 1; got.add(g)
                G += len(got)
            acc[r['id']].append(100 * H / R / M); grp[r['id']].append(G / R)
        A, B = np.array([np.mean(acc[q]) for q in qs]), np.array([np.mean(grp[q]) for q in qs])
        if base is None: base = A
        d = A - base; b = d[np.random.default_rng(42).integers(0, len(d), (5000, len(d)))].mean(1)
        print(f'{host:9s} {kind} s={s} a={a}: acc {A.mean():.2f} dAcc vs iid host {d.mean():+.2f} [{np.percentile(b,2.5):+.2f},{np.percentile(b,97.5):+.2f}] groups {B.mean():.3f}', flush=True)
main()

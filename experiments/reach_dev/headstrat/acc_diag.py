"""Exploratory (old seeds only): where does HNR lose accuracy, and what could recover it?
1) tail: given the head token, how random is correctness?  2) replay: min-p gate on the repulsion support."""
import glob, json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from replay import head_law, M

rows = []
for d in ('cells', 'headlog', 'sr_cells/1414', 'sr_cells/1515'):
    for f in glob.glob(f'{d}/**/*_covqa_*.json', recursive=True):
        r = json.loads(Path(f).read_text()); rows.append(r)
tab = defaultdict(Counter)
for r in rows:
    if r['arm'].startswith('sr_'): continue
    for ids, g in zip(r['ids'], r['groups']): tab[r['id'], ids[0]][g] += 1
n = mix = now = maj = 0
for c in tab.values():
    t = sum(c.values())
    if t < 5: continue
    p = 1 - c[None] / t; n += t; now += t * p; maj += t * (p > .5); mix += t * (.1 < p < .9)
print(f'draws {n}: share on heads with mixed correctness {mix/n:.3f}; acc {100*now/n:.1f} -> {100*maj/n:.1f} if tail took the majority outcome per head')

logs = {}
for f in sorted(glob.glob('headlog/*.json')):
    r = json.loads(Path(f).read_text())
    if r['arm'] in ('lfstart2', 'det', 'tlc10'):
        z = np.load(f[:-5] + '.npz'); com = [int(np.nonzero(z['masked'][:, d])[0].max()) for d in range(M)]; laws = []
        for d in sorted(range(M), key=lambda d: (com[d], d)):
            q = head_law(z['raw'][com[d], d].astype(float), .6); k = q > 0
            laws.append((z['ids'][com[d], d][k], q[k]))
        logs.setdefault(r['arm'], []).append((r['id'], r['gold_count'], laws))

def run(host, rho, repel, R=40):
    rng = np.random.default_rng(1); A = defaultdict(list); G = defaultdict(list); C = defaultdict(list)
    for i, gold, laws in logs[host]:
        h = gs = 0
        for _ in range(R):
            cnt, got = {}, set()
            for ids, q in laws:
                w = np.where(q >= rho * q.max(), q, 0.)
                if repel: w = w * np.exp(-15.2 * np.array([cnt.get(int(t), 0) for t in ids], float))
                if w.sum() < 1e-280: w = np.where(q >= rho * q.max(), q, 0.)
                x = int(ids[rng.choice(len(ids), p=w / w.sum())]); cnt[x] = cnt.get(x, 0) + 1
                t = tab.get((i, x))
                if t:
                    ks = list(t); g = ks[rng.choice(len(ks), p=np.array([t[k] for k in ks]) / sum(t.values()))]
                    if g is not None: h += 1; got.add(g)
            gs += len(got)
        A[i].append(100 * h / R / M); G[i].append(gs / R); C[i].append(100 * gs / R / gold)
    return tuple(np.mean([np.mean(v) for v in X.values()]) for X in (A, G, C))

for host in ('det', 'tlc10', 'lfstart2'):
    print(host, 'iid        acc %.1f groups %.2f recall %.2f' % run(host, 0, False))
for host in ('lfstart2', 'det'):
    for rho in (0, .02, .05, .1, .2, .3, .5):
        print(host, f'HNR rho={rho:<4}', 'acc %.1f groups %.2f recall %.2f' % run(host, rho, True))

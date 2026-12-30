"""PREREG_LEAVES.md, long answers. usage (project root): python -m experiments.reach_dev.pool.next.open.score_long [a0]"""
import json, sys
import numpy as np
from experiments.reach_dev.pool.m3lf.open_text import score
O, tag = 'experiments/reach_dev/pool/next/open/out/', sys.argv[1] if len(sys.argv) > 1 else 'a0'; NAMES = ('svp', 'both_valid', 'distance', 'distinct', 'rep4', 'words'); rng = np.random.default_rng(0); all_ = {}
for m in ('llada', 'dream'):
    S = {}
    for l in open(f'{O}{tag}_sims_{m}.jsonl'): r = json.loads(l); S[r['key']] = r['sim']
    D = {}
    for r in map(json.loads, open(f'{O}{tag}_{m}.jsonl')):
        k = f"{r['id']}|{r['seed']}|{r['arm']}"
        if k in S: D[r['arm'], r['seed'], r['id']] = dict(score(r['texts'], S[k]), seconds=r['seconds'])
    arms = sorted({k[0] for k in D} & set(sys.argv[2].split(',') if len(sys.argv) > 2 else {k[0] for k in D})); cells = sorted({k[1:] for k in D if all((a, *k[1:]) in D for a in arms)}); ids = sorted({c[1] for c in cells}); print(f'== {m}: {len(ids)} prompts, {len(cells)} cells for each version')
    V = {a: {n: np.array([np.nanmean([D[(a, *c)][n] for c in cells if c[1] == i]) if any(D[(a, *c)][n] == D[(a, *c)][n] for c in cells if c[1] == i) else np.nan for i in ids]) for n in (*NAMES, 'seconds')} for a in arms}
    for a in sorted(arms, key=lambda a: -V[a]['svp'].mean()): print(f'{a:10s}', '  '.join(f'{n} {np.nanmean(V[a][n]):.3f}' for n in (*NAMES, 'seconds')))
    I = rng.integers(0, len(ids), (10000, len(ids)))
    for a in arms:
        for b in ('openfirst', 'egi'):
            if a not in ('openfirst', 'egi') and b in arms: d = V[a]['svp'] - V[b]['svp']; print(f'  {a} - {b}: svp {d.mean():+.4f} [{np.percentile(d[I].mean(1), 2.5):+.4f}, {np.percentile(d[I].mean(1), 97.5):+.4f}]   usable pairs {np.mean(V[a]["both_valid"] - V[b]["both_valid"]):+.3f}')

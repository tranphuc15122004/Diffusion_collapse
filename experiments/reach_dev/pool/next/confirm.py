"""The light check on Colab (job d1): real drafts of the chosen version against the locked SCOUT, same seed, on 100 questions of half A that took no part in the choice. It decides only whether the version goes on to the B200 (amendment 5 of PREREG_BRANCH.md).
Half B is opened by b200/score.py and nowhere else.
usage, from the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/confirm.py [folder]"""
import collections, hashlib, json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.next import choose as C
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else C.N / 'gpu/out'; C.open_half('A'); ids = sorted(C.GOLD, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[150:250]; ok = True
for m in C.MODELS:
    R = collections.defaultdict(dict)
    for r in map(json.loads, open(folder / f'd1_{m}.jsonl')): R[r['id']][r['arm']] = r
    have = [i for i in ids if len(R.get(i, {})) == 2]; X = {a: np.array([C.drawn(i, R[i][a]['texts']) for i in have]) for a in ('scout', 'branch')}; g = X['branch'] - X['scout']; t = {a: np.median([R[i][a]['seconds'] for i in have]) for a in X}
    print(f"== {m}: {len(have)} of {len(ids)} questions, {sum(R[i]['branch']['kind'] == 'tree' for i in have)} answered from the tree")
    for a, name in (('scout', 'SCOUT'), ('branch', 'new version')): print(f'   {name:12s} %.2f  %.3f  %.2f | {t[a]:.2f} s, median | rows before decoding {np.mean([R[i][a]["look_rows"] for i in have]):.0f}' % tuple(X[a].mean(0)))
    print('   new minus SCOUT %+.2f (s.e. %.2f) accuracy, %+.3f (%.3f) answers, %+.2f (%.2f) recall' % tuple(np.stack([g.mean(0), g.std(0, ddof=1) / len(g) ** .5], 1).ravel()))
    here = g[:, 0].mean() > 0 and g[:, 2].mean() > 0 and t['branch'] < t['scout'] and len(have) == len(ids); ok &= here; print('   this model:', 'PASSES' if here else 'does not pass')
print('GOES TO THE B200' if ok else 'SCOUT stays')

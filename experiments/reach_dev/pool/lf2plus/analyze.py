"""PREREG_LF2.md analysis. usage: analyze.py slim.jsonl.gz [expected cells]"""
import collections, gzip, json, sys
from math import comb
import numpy as np
R = [json.loads(l) for l in gzip.open(sys.argv[1], 'rt')]
D = {(r['arm'], r['seed'], r['id']): r for r in R}
arms, seeds, qs = (sorted({k[i] for k in D}) for i in range(3))
assert len(D) == len(R) == len(arms) * len(seeds) * len(qs) == int(sys.argv[2] if len(sys.argv) > 2 else 800), (len(R), len(D))
split = {r['id']: r['split'] for r in R}
assert set(split.values()) <= {'dev_touched', 'val_unseen'}
hits = lambda r: [g for g in r['groups'] if g is not None]


def eh(g, m):
    n = len(g)
    return sum(1 - comb(n - v, m) / comb(n, m) for v in collections.Counter(g).values()) if m else 0.


M = {'acc': lambda r: 12.5 * len(hits(r)), 'recall': lambda r: 100 * len(set(hits(r))) / r['gold_count'], 'groups': lambda r: len(set(hits(r))),
     'first tokens': lambda r: len(set(r['head']))}
rng = np.random.default_rng(0)


def diff(a, b, name, ids):
    v = []
    for q in ids:
        t = []
        for s in seeds:
            x, y = D[a, s, q], D[b, s, q]
            if name == 'equal-hit':
                m = min(len(hits(x)), len(hits(y)))
                t.append(eh(hits(x), m) - eh(hits(y), m))
            else:
                t.append(M[name](x) - M[name](y))
        v.append(np.mean(t))
    v = np.array(v)
    lo, hi = np.percentile(v[rng.integers(0, len(v), (20000, len(v)))].mean(1), [2.5, 97.5])
    return v.mean(), lo, hi


show = lambda t: '%+.2f [%+.2f, %+.2f]' % t
print(len(R), 'cells', seeds, len(qs), 'questions')
for a in sorted(arms, key=lambda a: -np.mean([M['groups'](D[a, s, q]) for s in seeds for q in qs])):
    rows = [D[a, s, q] for s in seeds for q in qs]
    print(f'{a:10s}', *(f'{n} {np.mean([f(r) for r in rows]):6.2f}' for n, f in M.items()),
          f"open0 {np.mean([o[0] for r in rows for o in r['order']]) if rows[0]['order'] else float('nan'):5.1f}", f"sec {np.mean([r['seconds'] for r in rows]):.1f}",
          f"verdict rows {np.mean([r['verdict_rows'] for r in rows]):.1f}" if rows[0]['verdict_rows'] is not None else '')
PAIRS = [('lf_vs', 'lfstart2'), ('lf_vs', 'lf_ss'), ('lf_vs', 'tlc_off32'), ('lf_vs', 'm3'), ('lf_strat', 'lfstart2'), ('lf_v', 'lfstart2'), ('lf_vs', 'lf_v'), ('lf_vs', 'lf_strat'),
         ('lf_vs', 'det'), ('lfstart2', 'm3'), ('lfstart2', 'det'), ('lfstart2', 'tlc_off32'), ('lf_strat', 'm3'), ('lf_strat', 'tlc_off32'), ('lf_strat', 'det'), ('m3', 'det')]
for lab, ids in (('all', qs), ('dev', [q for q in qs if split[q] == 'dev_touched']), ('val', [q for q in qs if split[q] == 'val_unseen'])):
    print(f'== {lab}, {len(ids)} questions')
    for a, b in PAIRS if lab == 'all' else PAIRS[:6]:
        print(f'{a:9s}- {b:10s}', ' | '.join(f'{n} {show(diff(a, b, n, ids))}' for n in ('acc', 'recall', 'groups', 'equal-hit')))
d = {(a, b, n): diff(a, b, n, qs) for a, b in PAIRS[:5] for n in ('acc', 'recall', 'groups')}
print('L1', d['lf_vs', 'lfstart2', 'groups'][1] > 0 and d['lf_vs', 'lfstart2', 'acc'][0] >= -1, '| L2', d['lf_vs', 'lf_ss', 'acc'][1] > 0 and d['lf_vs', 'lf_ss', 'groups'][0] >= -.05,
      '| L3', d['lf_vs', 'tlc_off32', 'recall'][1] > 0 and d['lf_vs', 'tlc_off32', 'acc'][0] >= 0, '| L4', d['lf_vs', 'm3', 'groups'][1] > 0 and d['lf_vs', 'm3', 'acc'][0] >= -1,
      '| S1', d['lf_strat', 'lfstart2', 'groups'][1] > 0)

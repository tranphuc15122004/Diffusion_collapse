"""Both prompts together, each question averaged over prompt and seed. Post hoc: not one of the locked criteria."""
import collections, gzip, json
from math import comb
from pathlib import Path
import numpy as np
H = Path(__file__).parent
D = {}
for f in ('chat_9393_9494', 'fewshot_9595_9696'):
    for l in gzip.open(H / f'{f}.jsonl.gz', 'rt'):
        r = json.loads(l)
        D[r['arm'], (f, r['seed']), r['id']] = (r['groups'], r['gold_count'])
runs, qs = sorted({k[1] for k in D}), sorted({k[2] for k in D})
hits = lambda g: [x for x in g if x is not None]
B = np.random.default_rng(0).integers(0, len(qs), (20000, len(qs)))
acc, rec, grp = (lambda c: 12.5 * len(hits(c[0]))), (lambda c: 100 * len(set(hits(c[0]))) / c[1]), (lambda c: len(set(hits(c[0]))))


def ci(a, b, f):
    v = np.array([np.mean([f(D[a, r, q]) - f(D[b, r, q]) for r in runs]) for q in qs])
    return '%+.2f [%+.2f, %+.2f]' % (v.mean(), *np.percentile(v[B].mean(1), [2.5, 97.5]))


for a in ('lf_vs', 'lf_ss', 'lf_v', 'lf_strat', 'lfstart2', 'm3', 'tlc_off32', 'det'):
    print(f'{a:10s}', ' '.join(f'{n} {np.mean([f(D[a, r, q]) for r in runs for q in qs]):6.2f}' for n, f in (('acc', acc), ('recall', rec), ('groups', grp))))
for a, b in (('lf_vs', 'lfstart2'), ('lf_vs', 'lf_ss'), ('lf_vs', 'tlc_off32'), ('lf_vs', 'm3'), ('lf_vs', 'det'), ('lf_ss', 'lfstart2'), ('lf_strat', 'lfstart2'), ('lfstart2', 'm3'), ('lfstart2', 'tlc_off32')):
    print(f'{a:9s}- {b:10s}', ' | '.join(f'{n} {ci(a, b, f)}' for n, f in (('acc', acc), ('recall', rec), ('groups', grp))))

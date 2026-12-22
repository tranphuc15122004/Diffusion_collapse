"""Locked analysis (PREREG.md). Usage: analyze.py <cells_dir>"""
import json, sys
from collections import defaultdict
from math import comb
from pathlib import Path
import numpy as np

import os
ARMS = os.environ.get('ARMS', 'lf_strat lf_iid det tlc10 egi').split()


def eh(g, k):
    hits = [x for x in g if x is not None]
    H = len(hits)
    return 0.0 if k == 0 else sum(1 - comb(H - hits.count(v), k) / comb(H, k) for v in set(hits))


def value(r, m):
    g = r['groups']
    if m == 'acc': return 100 * np.mean([x is not None for x in g])
    if m == 'recall': return 100 * len({x for x in g if x is not None}) / r['gold_count']
    if m == 'groups': return len({x for x in g if x is not None})
    if m == 'heads': return len({ids[0] for ids in r['ids']})
    if m == 'open0': return np.mean([o[0] for o in r['order']])


def boot(per):
    per = np.array(per)
    b = per[np.random.default_rng(42).integers(0, len(per), (5000, len(per)))].mean(1)
    return per.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), int((per > 1e-9).sum()), int((per < -1e-9).sum())


def report(cells, label):
    keys = sorted({(s, i) for s, i, a in cells if all((s, i, b) in cells for b in ARMS)})
    ids = sorted({i for _, i in keys})
    if not ids: return
    seeds = sorted({s for s, _ in keys})
    print(f'\n== {label}: {len(ids)} questions, seeds {seeds}, {len(keys)} blocks')
    per_q = lambda f: [np.mean([f(s, i) for s, j in keys if j == i]) for i in ids]
    for a in ARMS:
        print(f'{a:9s}', '  '.join(f"{m} {np.mean(per_q(lambda s, i: value(cells[(s, i, a)], m))):6.2f}"
                                   for m in ('acc', 'recall', 'groups', 'heads', 'open0')))
    def d(a, b, m):
        if m == 'eh':
            def f(s, i):
                x, y = cells[(s, i, a)]['groups'], cells[(s, i, b)]['groups']
                k = min(sum(v is not None for v in x), sum(v is not None for v in y))
                return eh(x, k) - eh(y, k)
        else:
            f = lambda s, i: value(cells[(s, i, a)], m) - value(cells[(s, i, b)], m)
        return boot(per_q(f))
    pairs = [(f'{b}_strat', f'{b}_iid', ('acc', 'recall', 'groups', 'eh', 'heads')) for b in ('egi', 'tlc10') if f'{b}_strat' in ARMS]
    if 'lf065_strat' in ARMS: pairs += [('lf065_strat', 'lf065_iid', ('acc', 'recall', 'groups', 'eh', 'heads')),
                     ('lf065_strat', 'det', ('acc', 'recall', 'eh')), ('lf065_strat', 'tlc10', ('acc', 'recall', 'eh')),
                     ('lf065_strat', 'egi', ('acc', 'recall', 'eh')), ('lf065_iid', 'tlc10', ('recall',)), ('lf065_iid', 'egi', ('eh',))]
    if 'lf_strat' in ARMS: pairs += [('lf_strat', 'lf_iid', ('acc', 'recall', 'groups', 'eh', 'heads')),
                     ('lf_strat', 'det', ('acc', 'recall', 'eh')), ('lf_strat', 'tlc10', ('acc', 'recall', 'eh')),
                     ('lf_strat', 'egi', ('acc', 'recall', 'eh')), ('lf_iid', 'tlc10', ('recall',)), ('lf_iid', 'egi', ('eh',))]
    if os.environ.get('PAIRS'):
        pairs = [(x.split(':')[0], x.split(':')[1], tuple(x.split(':')[2].split(','))) for x in os.environ['PAIRS'].split()]
    for a, b, ms in pairs:
        for m in ms:
            mean, lo, hi, up, down = d(a, b, m)
            print(f'  {a:8s} - {b:7s} {m:6s} {mean:+7.3f}  [{lo:+.3f}, {hi:+.3f}]  up {up} down {down}')


if __name__ == '__main__':
    cells, split = {}, {}
    for f in Path(sys.argv[1]).rglob('*_covqa_*.json'):
        r = json.loads(f.read_text())
        cells[(int(r['seed']), r['id'], r['arm'])] = r
        split[r['id']] = r['split']
    for name in ('val_unseen', 'dev_touched'):
        report({k: v for k, v in cells.items() if split[k[1]] == name}, name)
    report(cells, 'all')

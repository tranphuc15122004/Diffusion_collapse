"""Preregistered analysis (PREREG_FORK.md): seeds averaged within question, bootstrap over questions."""
import json, sys
from math import comb
from pathlib import Path
import numpy as np

ARMS = ['det', 'fork7strat', 'tlc10', 'egi', 'fork7', 'strat']
PRIMARY = ARMS[:4]


def expected_groups(g, k):
    """Expected distinct correct groups when k of the hits are drawn without replacement."""
    hits = [x for x in g if x is not None]
    H = len(hits)
    return 0.0 if k == 0 else sum(1 - comb(H - hits.count(v), k) / comb(H, k) for v in set(hits))


def load(folder):
    cells = {}
    for f in Path(folder).glob('*_covqa_*.json'):
        r = json.loads(f.read_text())
        cells[(r['seed'], r['id'], r['arm'])] = r
    return cells


def table(cells, arms):
    keys = sorted({(s, i) for s, i, a in cells if all((s, i, b) in cells for b in arms)})
    ids = sorted({i for _, i in keys})
    return keys, ids


def metric(r, name):
    g = r['groups']
    if name == 'acc':
        return 100 * np.mean([x is not None for x in g])
    if name == 'recall':
        return 100 * len({x for x in g if x is not None}) / r['gold_count']
    return len({x for x in g if x is not None})


def diff(cells, keys, ids, a, b, name):
    per = []
    for i in ids:
        vals = []
        for s, j in keys:
            if j != i:
                continue
            x, y = cells[(s, i, a)], cells[(s, i, b)]
            if name == 'eh':
                k = min(sum(v is not None for v in x['groups']), sum(v is not None for v in y['groups']))
                vals.append(expected_groups(x['groups'], k) - expected_groups(y['groups'], k))
            else:
                vals.append(metric(x, name) - metric(y, name))
        per.append(np.mean(vals))
    per = np.array(per)
    boot = per[np.random.default_rng(0).integers(0, len(per), (10000, len(per)))].mean(1)
    return per.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), int((per > 1e-9).sum()), int((per < -1e-9).sum())


if __name__ == '__main__':
    cells = load(sys.argv[1])
    for arms in (PRIMARY, ARMS):
        keys, ids = table(cells, arms)
        print(f'\n== arms {arms}: {len(ids)} questions, {len(keys)} question-seed blocks, seeds {sorted({s for s, _ in keys})}')
        if not keys:
            continue
        for a in arms:
            print(f'{a:11s}', '  '.join(f"{n} {np.mean([np.mean([metric(cells[(s, i, a)], n) for s, j in keys if j == i]) for i in ids]):7.3f}" for n in ('acc', 'recall', 'distinct')))
        pairs = [('fork7strat', 'det'), ('fork7strat', 'tlc10'), ('fork7strat', 'egi')]
        if 'fork7' in arms:
            pairs += [('fork7', 'det'), ('strat', 'det'), ('fork7strat', 'fork7')]
        for a, b in pairs:
            for n in ('acc', 'recall', 'eh'):
                m, lo, hi, up, down = diff(cells, keys, ids, a, b, n)
                print(f'  {a} - {b:10s} {n:6s} {m:+7.3f}  [{lo:+.3f}, {hi:+.3f}]  up {up} down {down}')

"""Our arms against the partner's seven official baselines, LLaDA chat, the 30 shared DEV questions. Descriptive: other machine, other seeds, partner has 2 seeds.
usage: vs_official.py slim.jsonl.gz partner_dev_folder"""
import gzip, json, pathlib, re, sys
from math import comb
sys.path.insert(0, '.')
import numpy as np
from src.data_utils import load_frozen_dataset, strip_generation_text
from src.metrics.knowledge import match_coverageqa_group as match
dev = set(json.load(open('configs/split_manifest.json'))['splits']['coverageqa']['dev_touched'])
items = {i['id']: i for i in load_frozen_dataset('coverageqa', allowed_ids=dev)}
ids = sorted(items)
ours, theirs = {}, {}
for l in gzip.open(sys.argv[1], 'rt'):
    r = json.loads(l)
    if r['id'] in dev:
        ours.setdefault(r['arm'], {}).setdefault(r['id'], []).append(r['groups'])
for f in sorted(pathlib.Path(sys.argv[2]).glob('rollout/llada_covqa_*/predictions.jsonl')):
    a = re.match(r'llada_covqa_(.*)_s\d+', f.parent.name)[1]
    cell = {}
    for l in open(f):
        r = json.loads(l)
        i = r.get('id') or r.get('item_id')
        x = r.get('texts') or r.get('predictions') or r.get('generations') or r.get('text') or r.get('output') or r.get('prediction') or ''
        cell.setdefault(i, []).extend(match(strip_generation_text(t, 'coverageqa'), items[i]['answers'], items[i].get('category')) for t in (x if isinstance(x, list) else [x]))
    assert set(cell) == dev and all(len(g) == 8 for g in cell.values())
    for i, g in cell.items():
        theirs.setdefault(a, {}).setdefault(i, []).append(g)
hits = lambda g: [x for x in g if x is not None]


def eh(g, m):
    h = hits(g)
    return sum(1 - comb(len(h) - h.count(v), m) / comb(len(h), m) for v in set(h)) if m else 0.


M = {'acc': lambda g, i: 12.5 * len(hits(g)), 'recall': lambda g, i: 100 * len(set(hits(g))) / len(items[i]['answers']), 'groups': lambda g, i: len(set(hits(g)))}
B = np.random.default_rng(42).integers(0, 30, (10000, 30))
ci = lambda v: '%+.2f [%+.2f, %+.2f]' % (np.mean(v), *np.percentile(np.array(v)[B].mean(1), [2.5, 97.5]))
mean = lambda X, n: [np.mean([M[n](g, i) for g in X[i]]) for i in ids]
for name, T in (('ours', ours), ('partner', theirs)):
    for a in T:
        print(f'{name:8s}{a:16s}', ' '.join(f'{n} {np.mean(mean(T[a], n)):6.2f}' for n in M), 'seeds', len(T[a][ids[0]]))
for a in [x for x in ('lf0_vs', 'lf_vs', 'lf_strat', 'lfstart2') if x in ours]:
    for b in theirs:
        e = [np.mean([eh(x, m) - eh(y, m) for x in ours[a][i] for y in theirs[b][i] for m in [min(len(hits(x)), len(hits(y)))]]) for i in ids]
        print(f'{a:9s}- {b:16s}', ' | '.join(f'{n} {ci(np.subtract(mean(ours[a], n), mean(theirs[b], n)))}' for n in M), '| equal-hit', ci(e))

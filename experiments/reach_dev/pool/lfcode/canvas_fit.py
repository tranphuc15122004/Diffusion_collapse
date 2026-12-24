"""Development questions only. Reads the cells of canvas_probe.py, builds pools of candidate answers and replays the division of eight drafts over them. Weights of a question come from the other folds.
usage: python -m experiments.reach_dev.pool.lfcode.canvas_fit cells.jsonl.gz"""
import collections, gzip, hashlib, json, sys
from pathlib import Path
import numpy as np
from src.metrics.knowledge import match_coverageqa_group, normalize_text

POOL = Path(__file__).parents[1]
GOLD = {r['id']: r for f in ('newq/newq.jsonl', 'newq2/newq2.jsonl') for r in map(json.loads, open(POOL / f))}
lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))
LISTS = ('ask_dot_left', 'same_dot_left', 'same_answer_left')


def load(path):
    out = []
    for r in map(json.loads, gzip.open(path, 'rt')):
        if r['data'] == 'infchat': continue
        q = r if r.get('answers') else GOLD[r['id']]; C = {}
        def add(text, **f):
            k = normalize_text(text)
            if not k: return
            c = C.setdefault(k, dict(text=text, first=max(r['first'][text], -14.), yes=lg(r['yes'][text] or 0.), together=lg(r['together'][text]), group=match_coverageqa_group(text, q['answers'], q['category'])))
            for a, b in f.items(): c.setdefault(a, b)
        for o in r['options']: add(o['text'], option=1., p=np.log(o['p']), token=lg(o['token'])) if o['text'] else None
        for v in LISTS:
            for i, (t, lp) in enumerate(r['variants'].get(v, [])): add(t, **{v: i, v + '_lp': lp[0]}) if t else None
        out.append(dict(id=r['id'], data=r['data'], gold=len(q['answers']), C=list(C.values()), lists={v: [(t, match_coverageqa_group(t, q['answers'], q['category']) if t else None) for t, _ in r['variants'][v]] for v in r['variants']}, clock=r['clock'], fold=int(hashlib.sha256(r['id'].encode()).hexdigest(), 16) % 5))
    return out


FEATURE = dict(first=lambda c: c['first'], yes=lambda c: c['yes'], together=lambda c: c['together'], option=lambda c: c.get('option', 0.),
               asked=lambda c: float('ask_dot_left' in c), rank=lambda c: -c.get('ask_dot_left', 12) / 12, asked_lp=lambda c: max(c.get('ask_dot_left_lp', -6.), -6.),
               listed=lambda c: float('same_dot_left' in c), listed_rank=lambda c: -c.get('same_dot_left', 12) / 12)


def fit(X, y, l=1., n=40):
    m, s = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - m) / s]; w = np.zeros(Z.shape[1])
    for _ in range(n):
        p = 1 / (1 + np.exp(-Z @ w)); r = l * np.r_[0, np.ones(len(w) - 1)]; w -= np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + np.diag(r) + 1e-9 * np.eye(len(w)), Z.T @ (p - y) + r * w)
    b = w[1:] / s; return np.r_[w[0] - b @ m, b]


def auc(v, y):
    a, b = v[y], v[~y]; return float(np.mean([(t > b).mean() + .5 * (t == b).mean() for t in a]))


def chances(D, pool, names):
    """per question: candidates of the pool with their chance of being right, by weights from the other folds"""
    P = [[c for c in d['C'] if any(k in c for k in pool)] for d in D]; X = [np.array([[FEATURE[n](c) for n in names] for c in p]) for p in P]; Y = [np.array([c['group'] is not None for c in p]) for p in P]; W = {}
    for f in range(5):
        i = [k for k, d in enumerate(D) if d['fold'] != f]; W[f] = fit(np.concatenate([X[k] for k in i]), np.concatenate([Y[k] for k in i]).astype(float))
    Q = [1 / (1 + np.exp(-(W[d['fold']][0] + x @ W[d['fold']][1:]))) for d, x in zip(D, X)]
    return P, Q, Y, np.mean(list(W.values()), 0)


def play(p, q, ratio):
    """one draft for every candidate whose chance is at least ratio x the best chance (eight at most), the others on the best"""
    o = np.argsort(-q); k = [i for i in o if q[i] >= ratio * q[o[0]]][:8]; g = [p[i]['group'] for i in k] + [p[o[0]]['group']] * (8 - len(k))
    return 100 * np.mean([x is not None for x in g]), len({x for x in g if x is not None}), len(k)


if __name__ == '__main__':
    D = load(sys.argv[1]); print(len(D), 'questions', collections.Counter(d['data'] for d in D))
    for v in ('same_dot_left', 'ask_dot_left'):
        A = np.array([[100 * np.mean([g is not None for _, g in d['lists'][v][:n]]) for n in (4, 8, 12)] + [len({g for _, g in d['lists'][v][:n] if g is not None}) for n in (8, 12)] + [100 * len({g for _, g in d['lists'][v][:8] if g is not None}) / d['gold'], len({normalize_text(t) for t, _ in d['lists'][v][:8]}), d['clock'][v][0], d['clock'][v][1]] for d in D]).mean(0)
        print(f'{v:20s} right among the first 4, 8, 12: {A[0]:.1f} {A[1]:.1f} {A[2]:.1f} | different right answers in 8, 12: {A[3]:.2f} {A[4]:.2f} | recall of 8: {A[5]:.2f} | different texts {A[6]:.1f} | {A[7]:.1f} s {A[8]:.0f} passes')
    pools = {'options of budget': ('option',), 'list asked for': ('ask_dot_left',), 'options + asked': ('option', 'ask_dot_left'), 'options + asked + same': ('option', 'ask_dot_left', 'same_dot_left')}
    sets = {'first yes': ('first', 'yes'), 'first yes together': ('first', 'yes', 'together'), 'first yes asked rank': ('first', 'yes', 'asked', 'rank'), 'first yes together asked rank': ('first', 'yes', 'together', 'asked', 'rank'), 'all': ('first', 'yes', 'together', 'option', 'asked', 'rank', 'asked_lp', 'listed', 'listed_rank')}
    for a, pool in pools.items():
        for b, names in sets.items():
            P, Q, Y, w = chances(D, pool, names); best = np.mean([y[np.argmax(q)] for q, y in zip(Q, Y)]); top = np.mean([len({c['group'] for c in p if c['group'] is not None}) for p in P])
            line = [np.mean([play(p, q, t) + (100 * len({c['group'] for c, z in zip(p, q) if False}),) for p, q in zip(P, Q)], 0) for t in (1., .9, .8, .7, .6, .5, .4, .3)]
            print(f'{a:24s} {b:30s} AUC {auc(np.concatenate(Q), np.concatenate(Y)):.3f} best {100 * best:.1f} there {top:.2f} | ' + ' '.join(f'{x[0]:.1f}/{x[1]:.2f}' for x in line))
        print('   weights', dict(zip(('const',) + names, w.round(2))))

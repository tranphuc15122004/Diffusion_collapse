"""Replay ways of dividing eight draws over first tokens on the candidate table of probe.py. Exploratory. usage: replay.py table.jsonl[.gz]
A draw's answer is the one LFstart2 gave when that first token was forced at step 0, so accuracy and groups are exact up to the randomness of the other tokens."""
import gzip, json, re, sys
import numpy as np
f = sys.argv[1]
T = [json.loads(l) for l in (gzip.open(f, 'rt') if f.endswith('gz') else open(f)) if l.strip()]
rng = np.random.default_rng(0)
key = lambda s: re.sub(r'[^\w ]', '', s.lower()).strip()
for r in T:
    for k in ('p', 'q', 'open'):
        r[k] = np.array(r[k], float)
    for k in ('full1', 'final'):
        r[k] = np.array([0. if v is None else v for v in r[k]])
    r['y'] = np.array([g is not None for g in r['group']], float)
    r['key'] = [key(t) for t in r['text1']]


def merge(r, c):
    """one row per distinct filled-in answer: keep the token with the largest p, add up the masses"""
    best = {}
    for i in np.argsort(-r['p']):
        if r['key'][i]:
            best.setdefault(r['key'][i], []).append(i)
    return [(v[0], v) for v in best.values()]


def strat(r, w, R=300):
    w = np.asarray(w, float) / np.sum(w)
    o = np.argsort(r['heads'])  # same order as the sampler: token id
    C = np.cumsum(w[o]); C[-1] = 1
    u = (rng.random((R, 1)) + np.arange(8)) / 8
    h = o[(u[:, :, None] > C).sum(2)]
    return r['y'][h].mean() * 100, np.mean([len({r['group'][i] for i in x} - {None}) for x in h.tolist()])


def iid(r, w, R=300):
    h = rng.choice(len(w), (R, 8), p=np.asarray(w) / np.sum(w))
    return r['y'][h].mean() * 100, np.mean([len({r['group'][i] for i in x} - {None}) for x in h.tolist()])


def pick(r, idx):
    return r['y'][idx].mean() * 100, len({r['group'][i] for i in idx} - {None})


def spread(r, c, floor=None, ref='q', top=32):
    """distinct answers in order of the model's own P(yes); stop when the average would fall below the law's own average P(yes); leftover draws repeat from the best"""
    c = c.copy(); c[top:] = -1
    if floor is None:
        floor = (r[ref] * np.clip(c, 0, 1)).sum() / r[ref].sum()
    rep = sorted((m[0] for m in merge(r, c) if c[m[0]] >= 0), key=lambda i: -c[i])[:8]
    m = len(rep)
    while m > 1 and (sum(c[rep[:m]]) + c[rep[0]] * (8 - m)) / 8 < floor:
        m -= 1
    return pick(r, [*rep[:m], *[rep[j % m] for j in range(8 - m)]])


if __name__ == '__main__':
    n = lambda f: np.mean([f(r) for r in T], 0)
    show = lambda name, f: print(f'{name:52s} acc {n(f)[0]:5.1f}  groups {n(f)[1]:.2f}')
    from sklearn.metrics import roc_auc_score
    print(len(T), 'questions; correct among 32 candidates %.2f; distinct correct answers available %.2f (nucleus only %.2f)' % (
        np.mean([r['y'].mean() for r in T]), np.mean([len(set(r['group']) - {None}) for r in T]), np.mean([len({g for g, q in zip(r['group'], r['q']) if q > 0} - {None}) for r in T])))
    for s in ('p', 'open', 'full1', 'final'):
        A = [roc_auc_score(r['y'], r[s]) for r in T if 0 < r['y'].sum() < len(r['y'])]
        print(f'AUC {s:6s} within question {np.mean(A):.3f}  pooled {roc_auc_score(np.concatenate([r["y"] for r in T]), np.concatenate([r[s] for r in T])):.3f}')
    show('q iid (lf0)', lambda r: iid(r, r['q']))
    show('q^.5 strat (lf0_ss)', lambda r: strat(r, r['q'] ** .5))
    show('q^.5 x open strat (lf0_vs)', lambda r: strat(r, r['q'] ** .5 * r['open']))
    show('q^.5 x full strat', lambda r: strat(r, r['q'] ** .5 * r['full1'] + 1e-9))
    for a in (1., .5, .25, 0.):
        for b in (1, 2):
            show(f'top32 p^{a} x full^{b} strat', lambda r: strat(r, r['p'] ** a * r['full1'] ** b + 1e-9))
    show('top32 p^.5 strat, no verdict', lambda r: strat(r, r['p'] ** .5))
    for top in (8, 16, 32):
        show(f'spread over distinct answers, floor = own mean, top{top}', lambda r: spread(r, r['full1'], top=top))
    show('spread, open verdict only', lambda r: spread(r, r['open']))
    for fl in (.3, .5, .7, .8, .9):
        show(f'spread, fixed floor {fl}', lambda r: spread(r, r['full1'], fl))
    show('8 best distinct, no floor', lambda r: spread(r, r['full1'], 0.))
    show('ceiling: labels known', lambda r: spread(r, r['y'], 1.))

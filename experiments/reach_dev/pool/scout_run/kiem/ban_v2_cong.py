"""The partner's bounded self-check gate against the current formula. Expected values from stored tables of the first token: development questions first (170, both models), then the 95 test questions with constants that were fixed on the development set."""
import gzip, json, sys
import numpy as np
from experiments.reach_dev.pool.openfirst import dev_table as D
from src.metrics.knowledge import match_coverageqa_group as match
soft, sig = D.soft, lambda x: 1 / (1 + np.exp(-x))
S = lambda r: np.mean([r['s'][k] for k in D.THREE], 0)
def usual(r):  # the usual sampler: temperature .6, top-p .95
    w = r['p'] ** (1 / .6); w = w / w.sum(); o = np.argsort(-w); keep = np.zeros(len(w), bool); keep[o[np.cumsum(w[o]) - w[o] < .95]] = True
    return np.where(keep, w, 0) / w[keep].sum()
# one calibration on development questions: P(right) = sigmoid((s - tau) / T), by maximum likelihood
x = np.concatenate([S(r) for k in D.KEYS for r in D.ROWS[k]]); y = np.concatenate([(r['right'] >= 0) for k in D.KEYS for r in D.ROWS[k]]).astype(float)
a, b = 1., 0.
for _ in range(60):
    q = sig(a * x + b); g = np.array([((q - y) * x).sum(), (q - y).sum()]); v = q * (1 - q); H = np.array([[(v * x * x).sum(), (v * x).sum()], [(v * x).sum(), v.sum()]]); a, b = np.array([a, b]) - np.linalg.solve(H, g)
T, tau = 1 / a, -b / a
print(f'calibrated on {len(x)} openings: tau {tau:.2f}, T {T:.2f}')
gate = lambda t, h, e=.05: lambda r: e + (1 - e) * sig((S(r) - t) / h)
norm = lambda w: w / w.sum()
LAWS = {'current: p^(1/4) exp(2.5 s)': D.law(.25, 2.5, D.THREE), 'v2: usual law, no check': usual, 'v2 + gate, tau 0, T 1': lambda r: norm(usual(r) * gate(0, 1)(r)), 'v2 + gate, calibrated': lambda r: norm(usual(r) * gate(tau, T)(r)),
        'flat p^(1/4) + gate, calibrated': lambda r: norm(r['p'] ** .25 * gate(tau, T)(r)), 'flat p^(1/4) + gate, eps .10': lambda r: norm(r['p'] ** .25 * gate(tau, T, .1)(r)), 'flat p^(1/4) + gate, eps 0': lambda r: norm(r['p'] ** .25 * gate(tau, T, 0)(r)),
        **{f'flat p^(1/4) x P(yes)^{k}': (lambda k: lambda r: norm(r['p'] ** .25 * sig(S(r)) ** k))(k) for k in (4, 8, 16)}}
print('DEVELOPMENT, order of the columns', D.KEYS, '| mean | Acc minus current')
for n, f in LAWS.items():
    t = D.table(f); D.show(n[:43], t); print(' ' * 46 + '#Ans minus current ' + D.minus(t, 1).replace('+0.0 ', '%+.2f ' % (D.mean(t, 1) - D.mean(D.LOCKED, 1))))
F = {r['id']: r for r in map(json.loads, open('data/frozen/coverageqa.jsonl'))}; R = {}
for l in gzip.open('experiments/reach_dev/pool/lfcode/night/b200/gop/cells_slim.jsonl.gz', 'rt'):
    r = json.loads(l)
    if r['data'] == 'covtest' and r['arm'] == 'openfirst' and r['model'] in ('llada', 'dream') and r['seed'] == 404 and r['kind'] == 'closed':
        o, q = r['options'], F[r['id']]; g = [match(t, q['answers'], q.get('category')) if t.strip() else None for t in o['said']]; ids = {v: i for i, v in enumerate(dict.fromkeys(v for v in g if v is not None))}
        R.setdefault(r['model'], []).append(dict(p=np.array(o['p']), right=np.array([ids.get(v, -1) for v in g]), n=len(q['answers']), s={k: np.array(o['odds']) for k in D.THREE}))
print('\nTEST, expected from the stored tables, nothing chosen here')
for n, f in LAWS.items():
    out = []
    for m in ('llada', 'dream'):
        v = []
        for r in R[m]:
            w = f(r); g = r['right']; z = np.bincount(g[g >= 0], w[g >= 0]) if (g >= 0).any() else np.zeros(1); u = (1 - (1 - np.minimum(z, 1)) ** 8).sum(); v.append((100 * z.sum(), 100 * u / r['n'], u))
        out.append('%5.2f/%5.2f/%.2f' % tuple(np.mean(v, 0)))
    print(f'{n:44s}', '  '.join(out))

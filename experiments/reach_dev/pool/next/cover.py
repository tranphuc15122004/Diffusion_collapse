"""A law for the token at the branch point that maximises the coverage equation of the paper, D_K = sum_a r_a [1 - (1 - q_a)^K], instead of exp(z/T + beta s).
a runs over the branches (openings with the same tentative answer), r_a is the chance that the branch is right as the self-check sees it. Closed form: r_a [(1 - q_a)^(K-1) + lam] = mu on the support.
Offline, 50 CoverageQA development questions, stored lists; no model is run and no test question is read.
usage, from the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/cover.py"""
import itertools, sys
import numpy as np
sys.path.insert(0, 'experiments/reach_dev/pool/next')
from look import load
K = 8; sig = lambda x: 1 / (1 + np.exp(-x))

def fill(r, lam=0., k=K):
    """q on the branches: the marginal value r [(1 - q)^(k-1) + lam] is the same for every branch that is used"""
    lo, hi = 0., r.max() * (1 + lam)
    for _ in range(60):
        mu = (lo + hi) / 2; q = 1 - np.clip(mu / r - lam, 0, 1) ** (1 / (k - 1))
        if q.sum() > 1: lo = mu
        else: hi = mu
    return q / q.sum()

def branches(x):
    names = list(dict.fromkeys(x['t'])); ix = [[i for i, t in enumerate(x['t']) if t == n] for n in names]
    return ix, [next((x['g'][i] for i in I if x['g'][i] is not None), None) for I in ix]

def score(q, g):
    mass = {}
    for v, a in zip(q, g):
        if a is not None: mass[a] = mass.get(a, 0) + v
    return 100 * sum(mass.values()), sum(1 - (1 - min(v, 1)) ** K for v in mass.values())

if __name__ == '__main__':
    Q = load(); B = {m: [branches(x) for x in Q[m]] for m in Q}
    def scout(m, beta, T=4.):
        out = []
        for x, (ix, g) in zip(Q[m], B[m]):
            w = np.log(np.maximum(x['p'], 1e-12)) / T + beta * x['s']; w = np.exp(w - w.max()); w /= w.sum(); out.append(score([w[I].sum() for I in ix], g))
        return np.array(out)
    def cover(m, al, b, lam, c=0.):
        out = []
        for x, (ix, g) in zip(Q[m], B[m]):
            r = np.array([max(sig(al * x['s'][i] + b + c * np.log(max(x['p'][i], 1e-12))) for i in I) for I in ix]); out.append(score(fill(r, lam), g))
        return np.array(out)
    print('SCOUT frontier (beta: Acc #Ans)')
    for m in Q: print('  ', m, ' '.join(f'{b}:{scout(m, b)[:, 0].mean():.1f}/{scout(m, b)[:, 1].mean():.2f}' for b in (0, .5, 1, 1.5, 2, 2.5, 3, 4, 6)))
    print('branches per question', {m: round(np.mean([len(b[0]) for b in B[m]]), 1) for m in Q})
    print('coverage law (al b lam: Acc #Ans), r = sigmoid(al s + b)')
    for al, b in ((1, 0), (1, -1), (1.5, -1), (1.5, -1.5), (2, -2), (2.5, -3), (3, -4)):
        for m in Q: print('  ', m, f'al {al} b {b}', ' '.join(f'{l}:{cover(m, al, b, l)[:, 0].mean():.1f}/{cover(m, al, b, l)[:, 1].mean():.2f}' for l in (0, .02, .05, .1, .2, .4, .8)))

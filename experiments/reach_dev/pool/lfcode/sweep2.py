"""Development data only. How strongly the self-check should count when the support is the model's untempered law; difference to LF0's law with a bootstrap over questions, and the optimism of
picking the best law on the same questions. usage: python -m experiments.reach_dev.pool.lfcode.sweep2"""
import numpy as np
from experiments.reach_dev.pool.lfcode import replay as R, sweep as W
S = W.S
Q = [(m, q) for m in S.Q for q in S.Q[m]]


def top(w, k):
    o = np.argsort(-w); z = np.zeros_like(w); z[o[:k]] = w[o[:k]]; return z


def make(T, Te, form, b, k=99):
    def f(d):
        s = top(S.nucleus(d['raw'], T), k); c = np.clip(d['yes'], 1e-6, 1 - 1e-6)
        return np.where(s > 0, d['raw'] ** (1 / Te), 0) * (c ** b if form == 'p' else (c / (1 - c)) ** b)
    return f


LAWS = {'LF0 (T .6, 1.2, yes^1)': make(.6, 1.2, 'p', 1)}
for T, Te in ((1, 1), (.9, 1.2), (.75, 1.), (.9, .9), (1, 1.2)):
    for form, bs in (('p', (1, 2, 3, 4, 6)), ('odds', (.25, .5, .75, 1))):
        for b in bs:
            LAWS[f'T {T} {Te} {form}^{b}'] = make(T, Te, form, b)
for k in (8, 12, 16):
    for b in (2, 3):
        LAWS[f'T 1 1 p^{b} top{k}'] = make(1, 1, 'p', b, k)

if __name__ == '__main__':
    P = {n: np.array([R.play(S.norm(f(S.D[x])), S.D[x]['yy'], S.D[x]['gg'], 1, np.random.default_rng(7), R=60)[:2] for x in Q]).reshape(2, -1, 2) for n, f in LAWS.items()}
    base, rng = P['LF0 (T .6, 1.2, yes^1)'], np.random.default_rng(0); I = rng.integers(0, base.shape[1], (4000, base.shape[1]))
    ci = lambda v: '%+.2f [%+.2f, %+.2f]' % (v.mean(), *np.percentile(v[I].mean(1), [2.5, 97.5]))
    print(f"{'':26s} few-shot | chat | pooled | minus LF0: accuracy, groups")
    for n, v in sorted(P.items(), key=lambda x: -x[1][..., 0].mean()):
        m = v.mean(1); a = v.mean((0, 1)); d = (v - base).mean(0)
        if a[0] > 87.3: print(f'{n:26s} {m[0, 0]:.1f} {m[0, 1]:.2f} | {m[1, 0]:.1f} {m[1, 1]:.2f} | {a[0]:.1f} {a[1]:.2f} | {ci(d[:, 0])}, {ci(d[:, 1])}')
    names = [n for n in P if n != 'LF0 (T .6, 1.2, yes^1)']; A = np.array([(P[n] - base).mean(0) for n in names]); gain = []
    for _ in range(400):  # pick on half of the questions: most groups with accuracy no lower than LF0 - 1; read on the other half
        o = rng.permutation(A.shape[1]); h, t = o[::2], o[1::2]; ok = A[:, h, 0].mean(1) >= -1; j = np.where(ok)[0][np.argmax(A[ok][:, h, 1].mean(1))]; gain.append((*A[j][h].mean(0), *A[j][t].mean(0)))
    print('picked on half the questions: accuracy, groups there %+.2f %+.2f | on the other half %+.2f %+.2f' % tuple(np.mean(gain, 0)))

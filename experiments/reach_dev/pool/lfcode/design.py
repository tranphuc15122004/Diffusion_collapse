"""Design study on development data only: 115 new questions (both prompts), first token taken as the answer (see replay.py). Laws from probe0/probe1, correctness from stored draws; a first token never drawn before counts as wrong.
usage: python -m experiments.reach_dev.pool.lfcode.design"""
import numpy as np
from experiments.reach_dev.pool.lfcode import replay as R

Z0, Z1 = np.load(R.HERE / 'probe0.npz'), np.load(R.HERE / 'probe1.npz')
z, seen, _, live = R.load()


def lab(mode, q, t):
    c = seen.get((mode, q, t)) or seen.get(('chat_template' if mode == 'unified_fewshot' else 'unified_fewshot', q, t)) or {}
    ok = {a: b for a, b in c.items() if a is not None}
    return (sum(ok.values()) / sum(c.values()), max(ok, key=ok.get), 1) if ok else (0., -1, int(bool(c)))


def nucleus(p, T=1., top_p=.95):
    q = p ** (1 / T); q = q / q.sum(); o = np.argsort(-q); k = np.searchsorted(np.cumsum(q[o]), top_p) + 1
    w = np.zeros_like(q); w[o[:k]] = q[o[:k]]; return w / w.sum()


def question(mode, q):
    """ids sorted; raw law (top 200), sampler law, yes-probability, walled laws, labels"""
    a = f'newq|{mode}|{q}|'
    i, raw = Z0[a + 'j'][0].astype(int), Z0[a + 'raw'][0].astype(float); s = dict(zip(Z0[a + 'i'][0].tolist(), Z0[a + 'p'][0].tolist()))
    o = np.argsort(i); i, raw = i[o], raw[o]; yes = dict(zip(Z1[a + 'ci'].tolist(), Z1[a + 'cy'].tolist()))
    w = np.array([[dict(zip(x.tolist(), y.tolist())).get(t, 0.) for t in i.tolist()] for x, y in zip(Z1[a + 'wi'], Z1[a + 'wp'])])
    l = [lab(mode, q, t) for t in i.tolist()]
    return dict(i=i, raw=raw, q=np.array([s.get(t, 0.) for t in i.tolist()]), yes=np.array([yes.get(t, 0.) for t in i.tolist()]), wall=w, y=np.array([x[0] for x in l]), g=np.array([x[1] for x in l]), n=np.array([x[2] for x in l]))


Q = {m: sorted({k[1] for k in live if k[0] == m}) for m in R.MODES}
D = {(m, q): question(m, q) for m in Q for q in Q[m]}
norm = lambda w: w / w.sum()
LAWS = {
    'q (T=.6 nucleus)': lambda d: d['q'], 'q^.5': lambda d: d['q'] ** .5, 'LF0: q^.5 x yes': lambda d: d['q'] ** .5 * d['yes'], 'q^.25 x yes': lambda d: np.where(d['q'] > 0, d['q'] ** .25, 0) * d['yes'], 'q>0 x yes': lambda d: (d['q'] > 0) * d['yes'],
    'q^.5 x yes^2': lambda d: d['q'] ** .5 * d['yes'] ** 2, 'q^.25 x yes^2': lambda d: np.where(d['q'] > 0, d['q'] ** .25, 0) * d['yes'] ** 2,
    'raw T=1 nucleus': lambda d: nucleus(d['raw']), 'raw x yes, T=1 nucleus': lambda d: nucleus(d['raw']) * d['yes'], 'raw x yes^2, T=1 nucleus': lambda d: nucleus(d['raw']) * d['yes'] ** 2, 'raw x yes, then nucleus': lambda d: nucleus(d['raw'] * d['yes']),
    'raw^.5 x yes, T=1 nucleus': lambda d: nucleus(d['raw']) ** .5 * d['yes'], 'raw^.5 x yes^2, T=1 nucleus': lambda d: nucleus(d['raw']) ** .5 * d['yes'] ** 2,
    'mean of walls 3-6': lambda d: d['wall'][1:5].mean(0), 'walls 3-6 ^.5 x yes': lambda d: d['wall'][1:5].mean(0) ** .5 * d['yes'], 'walls 2-16 ^.5 x yes': lambda d: d['wall'].mean(0) ** .5 * d['yes']}

if __name__ == '__main__':
    rng = np.random.default_rng(3)
    ref = {(m, a): np.array([np.mean(live[m, q, a], 0)[:2] for q in Q[m]]) for m in Q for a in ('lfstart2', 'egi_paper', 'lf0_vs')}
    # the check itself
    for m in Q:
        for name, sel in (('T=.6 nucleus', lambda d: d['q'] > 0), ('T=1 nucleus', lambda d: nucleus(d['raw']) > 0)):
            y = np.concatenate([d['y'][sel(d) & (d['n'] > 0)] for (a, _), d in D.items() if a == m]); c = np.concatenate([d['yes'][sel(d) & (d['n'] > 0)] for (a, _), d in D.items() if a == m]); hi, lo = c[y > .5], c[y <= .5]
            print(m, name, f'yes-check AUC {np.mean([(a > lo).mean() + .5 * (a == lo).mean() for a in hi]):.3f} on {len(y)} tokens, {np.mean(y > .5):.2f} correct; tokens per question {np.mean([sel(D[m, q]).sum() for q in Q[m]]):.1f}, correct {np.mean([(D[m, q]["y"] * sel(D[m, q])).sum() for q in Q[m]]):.2f}')
    print(f"{'':34s} few-shot acc groups | chat acc groups | pooled acc groups | pooled minus live LF0 | mass without label")
    for name, f in LAWS.items():
        r = {m: np.array([R.play(norm(f(D[m, q])) if f(D[m, q]).sum() > 0 else norm(D[m, q]['q']), D[m, q]['y'], D[m, q]['g'], 1, rng) for q in Q[m]]) for m in Q}
        base = {m: np.array([R.play(norm(LAWS['LF0: q^.5 x yes'](D[m, q])), D[m, q]['y'], D[m, q]['g'], 1, np.random.default_rng(9)) for q in Q[m]]) for m in Q}
        un = np.mean([(norm(f(D[m, q])) * (D[m, q]['n'] == 0)).sum() for m in Q for q in Q[m] if f(D[m, q]).sum() > 0]); P = np.mean([r[m] for m in Q], 0); B = np.mean([base[m] for m in Q], 0)
        print(f'{name:34s}', ' | '.join(f'{r[m][:, 0].mean():5.1f} {r[m][:, 1].mean():.2f}' for m in Q), f'| {P[:, 0].mean():5.1f} {P[:, 1].mean():.2f} | acc {R.boot(P[:, 0] - B[:, 0], rng)} groups {R.boot(P[:, 1] - B[:, 1], rng)} | {un:.3f}')

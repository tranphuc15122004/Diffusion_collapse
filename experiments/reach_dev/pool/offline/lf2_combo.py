"""Replay on LFstart2 logs: self-verdict tilt (q^a * P(yes)) with independent or stratified draws. Exploratory, 50 dev/val questions, seeds 1414/1515.
Stratified = one U and one permutation per question: draw d uses u_d = (U + perm(d)) / 8 through the inverse CDF of its own law. Each draw keeps its own law."""
src = open('verreplay.py').read().split("def ev(arm")[0].replace("('det','lfstart2','tlc10','egi')", "('lfstart2',)"); exec(src.replace("open('verify.json')", "open('../verify/verify.json')"))
R = 400
ci = lambda v: (lambda b: f'{v.mean():+.2f} [{b[0]:+.2f},{b[1]:+.2f}]')(np.percentile(v[rng.integers(0, len(v), (4000, len(v)))].mean(1), [2.5, 97.5]))
def tilt(q, l, a, v):
    w = {t: p**a*((1/(1+np.exp(-V[q, t]['yesno_open'])) if (q, t) in V else .5) if v else 1.) for t, p in l.items()}; z = sum(w.values()); return {t: x/z for t, x in w.items()}
def ev(a, v, strat, key):
    out = []
    for qi, q in enumerate(qs):
        r = []
        for s in seeds:
            L = [tilt(q, laws['lfstart2', q, s, d], a, v) for d in range(8)]
            order = sorted({t for l in L for t in l}, key=(lambda t: t) if key == 'id' else (lambda t: (-(V[q, t]['yesno_open'] if (q, t) in V else 0), t)))
            pos = {t: i for i, t in enumerate(order)}; P = np.zeros((8, len(order)))
            for d, l in enumerate(L):
                for t, p in l.items(): P[d, pos[t]] = p
            y = np.array([Y.get((q, t), 0) for t in order]); C = P.cumsum(1); C[:, -1] = 1
            g = np.random.default_rng([qi, s])
            u = ((g.random((R, 1)) + np.argsort(g.random((R, 8)), 1))/8) if strat else g.random((R, 8))
            h = (u[:, :, None] > C[None]).sum(2)
            grp = np.mean([sum(y[t] for t in set(x)) for x in h.tolist()]); dis = np.mean([len(set(x)) for x in h.tolist()])
            r.append(((P@y).mean()*100, grp, dis))
        out.append(np.mean(r, 0))
    return np.array(out)
base = ev(1., False, False, 'id'); print('LFstart2 %.1f / %.2f groups / %.2f first tokens' % tuple(base.mean(0)))
for n, a, v, st, k in (('strat', 1., 0, 1, 'id'), ('q^.5', .5, 0, 0, 'id'), ('q^.5 strat', .5, 0, 1, 'id'), ('verdict q^1', 1., 1, 0, 'id'), ('verdict q^1 strat', 1., 1, 1, 'id'),
                       ('verdict q^.5', .5, 1, 0, 'id'), ('verdict q^.5 strat', .5, 1, 1, 'id'), ('verdict q^.5 strat, ordered by verdict', .5, 1, 1, 'v')):
    e = ev(a, v, st, k); print(f'{n:40s} {e[:,0].mean():.1f} / {e[:,1].mean():.2f} / {e[:,2].mean():.2f} | acc {ci(e[:,0]-base[:,0])} groups {ci(e[:,1]-base[:,1])}')

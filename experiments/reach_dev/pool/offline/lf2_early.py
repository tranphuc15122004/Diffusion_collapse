"""Replay: what if the first token is committed at step k (LFstart2 trajectory up to k), with and without the self-verdict? Exploratory, 50 dev/val questions, seeds 1414/1515.
Assumes accuracy depends on the first token only, so what happens after an early commit is not modelled. Unseen tokens count as wrong and get verdict .5."""
exec(open('lf2_combo.py').read().split("base = ev(")[0])
Z = {(q, s): np.load(logs[(s, q, 'lfstart2')][1]) for q in qs for s in seeds}
own = dict(laws)
def at(k):
    seen = []; unv = []
    for (q, s), z in Z.items():
        for d in range(8):
            last = int(np.nonzero(z['masked'][:, d])[0].max()); j = min(k, last); p = z['sample'][j, d].astype(float); i = p > 0
            l = dict(zip(z['ids'][j, d][i].tolist(), (p[i]/p[i].sum()).tolist())); laws['lfstart2', q, s, d] = l
            seen.append(sum(p for t, p in l.items() if (q, t) in Y)); unv.append(sum(p for t, p in l.items() if (q, t) not in V))
    return np.mean(seen), np.mean(unv)
base = ev(1., False, False, 'id'); print('own commit step: LFstart2 %.1f / %.2f groups' % tuple(base.mean(0)[:2]))
print('step | law seen, no verdict | q iid | q^.5 strat | verdict q^1 strat | verdict q^.5 strat   (acc / groups)')
for k in (0, 1, 2, 4, 7, 10, 14, 31):
    c = at(k); print(f'{k:3d} | {c[0]:.2f} {c[1]:.3f} |', ' | '.join('%.1f / %.2f' % tuple(ev(*a).mean(0)[:2]) for a in ((1., 0, 0, 'id'), (.5, 0, 1, 'id'), (1., 1, 1, 'id'), (.5, 1, 1, 'id'))))

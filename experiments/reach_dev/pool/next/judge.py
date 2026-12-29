"""Applies PREREG_CHECK.md to the scores that came back. usage, from the project root: PYTHONPATH=. python experiments/reach_dev/pool/next/judge.py"""
import json, numpy as np
exec(open('experiments/reach_dev/pool/next/screen.py').read().split("B = [0, .5")[0])
ids = {(r['model'], r['id']): r for r in map(json.loads, open('experiments/reach_dev/pool/next/items.jsonl'))}
order = {m: [r['id'] for r in map(json.loads, gzip.open(tar.extractfile(names[f]), 'rt')) if r['data'] == 'dev50'] for m, f in (('llada', 'check_probe.gz'), ('dream', 'check_probe_dream.gz'))}
new = {m: {r['id']: r for r in map(json.loads, open(f'experiments/reach_dev/pool/next/run/scores_{m}.jsonl'))} for m in Q}
assert all(set(order[m]) == set(new[m]) for m in Q)
T = {m: {k: [np.array(new[m][i]['score'][k]) for i in order[m]] for k in ('base', 'strict', 'grade', 'recall', 'pmi')} for m in Q}
def run(m, term, c, beta):
    out = []
    for n, x in enumerate(Q[m]):
        s = x['s'] + (c * T[m][term][n][:len(x['p'])] if term else 0); w = .25 * np.log(np.maximum(x['p'], 1e-12)) + beta * s; w = np.exp(w - w.max()); w /= w.sum(); mass = {}
        for v, g in zip(w, x['g']):
            if g is not None: mass[g] = mass.get(g, 0) + v
        out.append((100 * sum(mass.values()), sum(1 - (1 - min(v, 1)) ** 8 for v in mass.values())))
    return np.array(out)
def auc(m, s):
    v = []
    for x, sc in zip(Q[m], s):
        a = [sc[i] for i, g in enumerate(x['g']) if g is not None]; b = [sc[i] for i, g in enumerate(x['g']) if g is None]
        if a and b: v.append(np.mean([(p > q) + .5 * (p == q) for p in a for q in b]))
    return 100 * np.mean(v)
base = {m: run(m, None, 0, 2.5) for m in Q}
B = [.5, 1, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 5]
print('base ask recomputed vs stored: AUC', {m: round(float(auc(m, [t[:len(x['p'])] for t, x in zip(T[m]['base'], Q[m])])), 1) for m in Q})
for term in ('strict', 'grade', 'recall', 'pmi'):
    print(term, 'alone AUC', {m: round(float(auc(m, [t[:len(x['p'])] for t, x in zip(T[m][term], Q[m])])), 1) for m in Q})
    rows = [(c, b) for c in (.1, .25, .5, 1, 2) for b in B]; R = {k: {m: run(m, term, *k) for m in Q} for k in rows}
    def best(idx):
        ok = [k for k in rows if all(R[k][m][idx, 0].mean() >= base[m][idx, 0].mean() for m in Q)]
        return max(ok, key=lambda k: sum(R[k][m][idx, 1].mean() - base[m][idx, 1].mean() for m in Q)) if ok else None
    held = {m: [] for m in Q}
    for i in range(200):
        perm = np.random.default_rng(i).permutation(50); c = best(perm[:25])
        for m in Q: held[m].append((R[c][m][perm[25:]] - base[m][perm[25:]]).mean(0) if c else (0, 0))
    h = {m: np.mean(held[m], 0) for m in Q}
    print('   held-out Acc / #Ans change:', {m: (round(float(h[m][0]), 2), round(float(h[m][1]), 3)) for m in Q}, '| ADOPT' if all(h[m][0] >= 0 and h[m][1] >= .1 for m in Q) else '| reject')

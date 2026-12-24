"""PREREG_FJS.md analysis. usage: analyze_fjs.py slim.jsonl.gz [more files] ; every arm x seed x question cell must be present"""
import gzip, json, sys
import numpy as np
D = {}
for f in sys.argv[1:]:
    for l in gzip.open(f, 'rt'):
        if l.strip():
            r = json.loads(l)
            D[r['arm'], r['prompt_mode'], r['seed'], r['id']] = r
arms = [a for a in ('fjs', 'fjs_p', 'lf0_vs', 'lfstart2', 'm3', 'det', 'tlc_off32', 'egi_paper', 'list8') if any(k[0] == a for k in D)]
hit = lambda r: [g for g in r['groups'] if g is not None]
acc = lambda r: 12.5 * len(hit(r))
rec = lambda r: 100 * len(set(hit(r))) / r['gold_count']
grp = lambda r: len(set(hit(r)))


def eh(a, b):  # distinct answers at an equal number of correct draws, expected over random subsets
    from math import comb
    x, y = hit(a), hit(b)
    k = min(len(x), len(y))
    e = lambda h: sum(1 - comb(len(h) - h.count(g), k) / comb(len(h), k) for g in set(h)) if k else 0.
    return e(x) - e(y)


for pm in sorted({k[1] for k in D}):
    seeds, qs = sorted({k[2] for k in D if k[1] == pm}), sorted({k[3] for k in D if k[1] == pm})
    miss = [(a, s, q) for a in arms for s in seeds for q in qs if (a, pm, s, q) not in D]
    assert not miss, (len(miss), miss[:3])
    B = np.random.default_rng(0).integers(0, len(qs), (20000, len(qs)))
    print(f'\n== {pm}: {len(qs)} questions, seeds {seeds}')
    for a in arms:
        R = [D[a, pm, s, q] for s in seeds for q in qs]
        print(f'{a:10s} acc {np.mean([*map(acc, R)]):6.2f} recall {np.mean([*map(rec, R)]):6.2f} groups {np.mean([*map(grp, R)]):5.2f} sec {np.mean([r["seconds"] for r in R]):.1f}')

    def d(a, b, f):
        v = np.array([np.mean([f(D[a, pm, s, q], D[b, pm, s, q]) for s in seeds]) for q in qs])
        return (v.mean(), *np.percentile(v[B].mean(1), [2.5, 97.5]))
    dif = lambda f: lambda x, y: f(x) - f(y)
    for m in ('fjs', 'fjs_p'):
        if m not in arms:
            continue
        ok = {}
        for b in arms:
            if b == m:
                continue
            A, R, G, E = d(m, b, dif(acc)), d(m, b, dif(rec)), d(m, b, dif(grp)), d(m, b, eh)
            ok[b] = (R[1] > 0 and G[1] > 0 and A[0] >= -1, A[1] >= -3)
            print(f'{m:6s}- {b:10s}', ' | '.join('%s %+.2f [%+.2f, %+.2f]' % (n, *x) for n, x in (('acc', A), ('recall', R), ('groups', G), ('equal-hit', E))), '| beats' if ok[b][0] else '|', '+ A3' if ok[b][1] else '')
        base = [b for b in ('m3', 'det', 'tlc_off32', 'egi_paper', 'list8') if b in arms]
        print(f'{m}: F1 (lfstart2)', ok.get('lfstart2', ('-',))[0], '| F2 (all baselines)', all(ok[b][0] for b in base), base, '| F3 (lf0_vs)', ok.get('lf0_vs', ('-',))[0])

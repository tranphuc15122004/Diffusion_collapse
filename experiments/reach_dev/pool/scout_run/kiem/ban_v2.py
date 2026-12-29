"""The partner's v2 on questions whose answers part at token 1 is: first token in step 1, usual law (T .6, top-p .95), confidence order afterwards. That is the stored arm when1. Compared with the current method, question by question."""
import collections, gzip, json, sys
import numpy as np
rng = np.random.default_rng(2027)
want = 'openfirst when1 when28 when31 det_post fork opendet beta0 nocheck egi_paper egi_check daedal tlc_off32 lead blind1'.split()
cell = collections.defaultdict(dict)
for f in ('experiments/reach_dev/pool/lfcode/night/b200/gop/cells_slim.jsonl.gz', 'experiments/reach_dev/colab_runs/vi_tri_20261227/ket_qua_vi_tri/cells_slim.jsonl.gz', *sys.argv[1:]):
    for l in gzip.open(f, 'rt'):
        r = json.loads(l)
        if r['data'] == 'covtest' and r['arm'] in want and r['model'] in ('llada', 'dream'):
            g = [x for x in r['groups'] if x is not None]
            cell[r['model'], r['arm']][r['id'], r['seed']] = (100 * len(g) / 8, 100 * len(set(g)) / r['gold_count'], len(set(g)))
for m in ('llada', 'dream'):
    ref = cell[m, 'openfirst']
    print('\n' + m, '| Acc, Recall@8, #Ans on the same seeds as the arm | arm minus current method, 95% interval over questions')
    for a in want[1:]:
        c = cell[m, a]; both = sorted(set(c) & set(ref))
        if not both: print(f'  {a:10} no stored rows'); continue
        ids = sorted({i for i, _ in both}); seeds = sorted({s for _, s in both})
        d = np.array([[np.mean([c[i, s][k] - ref[i, s][k] for s in seeds if (i, s) in c]) for k in range(3)] for i in ids])
        lo, hi = np.quantile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [.025, .975], axis=0)
        av = np.mean([c[k] for k in both], 0); rv = np.mean([ref[k] for k in both], 0)
        print(f'  {a:10} seeds {len(seeds)}  {av[0]:5.2f} {av[1]:5.2f} {av[2]:.2f}  (current {rv[0]:.2f} {rv[1]:.2f} {rv[2]:.2f})  Acc {d.mean(0)[0]:+.2f} [{lo[0]:.2f}, {hi[0]:.2f}]  #Ans {d.mean(0)[2]:+.2f} [{lo[2]:.2f}, {hi[2]:.2f}]')

"""How much is there to win on the questions whose answers part later? 40 diagnostic questions, seeds 909 and 1010, stored runs. SCOUT acts at token 1; hot<b-1> broadens token b without a check.
usage: python -I -W ignore experiments/reach_dev/pool/scout_run/kiem/con_bao_nhieu.py"""
import collections, gzip, json
import numpy as np
FILE = 'experiments/reach_dev/colab_runs/vi_tri_20261227/ket_qua_vi_tri/cells_slim.jsonl.gz'
R = collections.defaultdict(dict); B = {}
for r in map(json.loads, gzip.open(FILE, 'rt')):
    if r['data'] == 'shared_prefix':
        ok = [g for g in r['groups'] if g is not None]; R[r['model'], r['id'], r['seed']][r['arm']] = (100 * len(ok) / 8, len(set(ok))); B[r['model'], r['id']] = min((-n, int(k)) for k, n in r['parting'].items())[1]
rng = np.random.default_rng(2027)
for m in ('llada', 'dream'):
    for name, test in (('part at token 1', lambda b: b == 1), ('part at token 2 to 4', lambda b: 2 <= b <= 4)):
        ids = [i for (mm, i), b in B.items() if mm == m and test(b)]
        get = lambda i, a: np.mean([R[m, i, s][a if a != 'at b' else f'hot{B[m, i] - 1}'] for s in (909, 1010)], 0)
        print(f'\n{m}, answers {name} ({len(ids)} questions): Acc / #Ans')
        T = {a: np.array([get(i, a) for i in ids]) for a in ('det_post', 'lead', 'openfirst', 'at b', 'egi_paper', 'egi_check')}
        print('  ', ' | '.join(f'{dict(openfirst="SCOUT at token 1", lead="left to right").get(a, a)} {v[:, 0].mean():.1f}/{v[:, 1].mean():.2f}' for a, v in T.items()))
        for a in ('at b', 'egi_paper', 'egi_check'):
            d = T[a] - T['openfirst']; q = np.quantile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [.025, .975], axis=0)
            print(f'   {a} minus SCOUT: Acc {d[:, 0].mean():+.1f} [{q[0, 0]:.1f}, {q[1, 0]:.1f}], #Ans {d[:, 1].mean():+.2f} [{q[0, 1]:.2f}, {q[1, 1]:.2f}]')

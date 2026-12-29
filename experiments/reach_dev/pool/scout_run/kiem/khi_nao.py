"""When does confidence order (Det) write the token at which the accepted answers part? And how often does EGI's first cell hit that token?
40 diagnostic questions, seeds 909 and 1010, runs of 27 December 2026 (colab_runs/vi_tri_20261227). Nothing is generated here.
usage (root of the repository): python -I -W ignore experiments/reach_dev/pool/scout_run/kiem/khi_nao.py"""
import collections, gzip, json
import numpy as np

FILE = 'experiments/reach_dev/colab_runs/vi_tri_20261227/ket_qua_vi_tri/cells_slim.jsonl.gz'
rows = [r for r in map(json.loads, gzip.open(FILE, 'rt')) if r['data'] == 'shared_prefix' and r['arm'] in ('det_post', 'egi_paper')]
place = lambda r: min((-n, int(k)) for k, n in r['parting'].items())[1]
rng = np.random.default_rng(2027)


def ci(by):
    v = np.array([np.mean(x) for x in by.values()])
    return f'{v.mean():.1f} [{", ".join("%.1f" % x for x in np.quantile(rng.choice(v, (10000, len(v))).mean(1), [.025, .975]))}] over {len(v)} questions'


for m in ('llada', 'dream'):
    det = [r for r in rows if r['model'] == m and r['arm'] == 'det_post']
    print(f'\n{m}: Det, mean filling step (1 to 32)')
    for name, test in (('answers part at token 1', lambda b: b == 1), ('answers part later (b 2 to 6)', lambda b: 2 <= b <= 6)):
        at, before, after, several, last = (collections.defaultdict(list) for _ in range(5))
        for r in det:
            b = place(r)
            if not test(b): continue
            heads = {tuple(x[:b]) for x in r['ids']}
            for x, o in zip(r['ids'], r['order']):
                at[r['id']].append(o[b - 1])
                if b > 1: before[r['id']].append(np.mean(o[:b - 1]))
                after[r['id']].append(o[b])
                last[r['id']].append(o[b - 1] > max(o[:b - 1], default=0))
                if len({h[b - 1] for h in heads}) > 1: several[r['id']].append(o[b - 1])
        print(f'  {name}: token b {ci(at)}')
        if before: print(f'     tokens before b {ci(before)}; b is written after all of them in {100 * np.mean([np.mean(v) for v in last.values()]):.0f}% of drafts')
        print(f'     token b + 1 {ci(after)}')
        if several: print(f'     token b, only batches whose drafts differ there {ci(several)}')
    egi = [r for r in rows if r['model'] == m and r['arm'] == 'egi_paper']
    hit = collections.defaultdict(list)
    for r in egi:
        b = place(r)
        for o in r['order']: hit['part at token 1' if b == 1 else 'part later'].append(np.sign(o.index(1) + 1 - b))
    print('  EGI, first cell against b:', {k: {n: f'{100 * np.mean(np.array(v) == s):.0f}%' for n, s in (('at b', 0), ('later', 1), ('earlier', -1))} for k, v in hit.items()})

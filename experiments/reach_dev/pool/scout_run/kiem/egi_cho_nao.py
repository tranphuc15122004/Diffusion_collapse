"""Does the highest-entropy position that EGI writes first coincide with the branch point? 88 CoverageQA test questions with more than one answer, stored EGI drafts.
Branch points come from the rows of the position runs (the model's own tokenizer). Most stored runs keep only the step at which token 1 was written, so the count below asks: was token 1 written in step 1?
On the 87 questions whose branch point is token 1, "no" means that EGI's first position lies behind it. The one other question (branch point 2) is left out. Nothing is generated here.
usage (root of the repository): python -I -W ignore experiments/reach_dev/pool/scout_run/kiem/egi_cho_nao.py"""
import collections, gzip, json
import numpy as np

RUNS = 'experiments/reach_dev/pool/lfcode/night/b200/gop/cells_slim.jsonl.gz'
PLACE = 'experiments/reach_dev/colab_runs/vi_tri_20261227/ket_qua_vi_tri/cells_slim.jsonl.gz'
rng = np.random.default_rng(2027)
b = {}
for r in map(json.loads, gzip.open(PLACE, 'rt')):
    if r['data'] == 'covtest' and r.get('parting'):
        b[r['model'], r['id']] = min((-n, int(k)) for k, n in r['parting'].items())[1]
first, right = collections.defaultdict(collections.Counter), collections.defaultdict(lambda: collections.defaultdict(list))
for r in map(json.loads, gzip.open(RUNS, 'rt')):
    if r['data'] == 'covtest' and r['model'] in ('llada', 'dream') and r['arm'] in ('egi_paper', 'det_post', 'openfirst'):
        right[r['model'], r['arm']][r['id']].append(100 * np.mean([g is not None for g in r['groups']]))
        if r['arm'] == 'egi_paper' and r.get('order'):
            for o in r['order']:
                first[r['model'], r['id']][o[0] == 1] += 1
for m in ('llada', 'dream'):
    every = sorted(i for k, i in b if k == m); ids = [i for i in every if b[m, i] == 1]
    print(f'\n{m}: {len(every)} questions with more than one answer, branch point at token 1 on {len(ids)}; all stored drafts of a question agree in {sum(len(first[m, i]) == 1 for i in ids)}')
    for name, test in (('at the branch point', lambda i: first[m, i].most_common(1)[0][0]), ('behind it', lambda i: not first[m, i].most_common(1)[0][0])):
        s = [i for i in ids if test(i)]
        line = f'  EGI writes first {name}: {len(s)} questions'
        if len(s) > 5:
            for x, y in (('egi_paper', 'det_post'), ('openfirst', 'egi_paper')):
                d = np.array([np.mean(right[m, x][i]) - np.mean(right[m, y][i]) for i in s]); lo, hi = np.quantile(rng.choice(d, (10000, len(d))).mean(1), [.025, .975])
                line += f' | Acc {x} minus {y} {d.mean():+.1f} [{lo:.1f}, {hi:.1f}]'
        print(line)

"""Checks score.py on made-up drafts; no result of a model is needed. From the project root:
PYTHONPATH=. python -W ignore -m experiments.reach_dev.pool.next.final.test_score folder [full]      full: a made-up run of the whole plan, else the formulas only"""
import itertools, json, math, os, random, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.next.final import plan, score
HOME = Path(__file__).parent


def formulas():
    rng = random.Random(1)
    for _ in range(40):  # the closed forms against the count of every case
        d = [rng.choice([None, 0, 1, 2]) for _ in range(5)]; right = [g for g in d if g is not None]
        for m in range(len(right) + 1): c = tuple(sorted(right.count(g) for g in set(right))); assert abs(score.unlike(c, m) - np.mean([len(set(x)) for x in itertools.combinations(right, m)])) < 1e-9
    q, groups = np.array([.5, .2, .2, .1]), [0, 1, 0, None]; c = score.drawn(q, groups, 4, 'x'); every = [(math.prod(q[j] for j in js), [groups[j] for j in js]) for js in itertools.product(range(4), repeat=8)]
    assert np.allclose(c.v, [100 * sum(p * sum(g is not None for g in d) / 8 for p, d in every), sum(p * len(set(d) - {None}) for p, d in every), 25 * sum(p * len(set(d) - {None}) for p, d in every)]); assert abs(c.drawn[1] - c.v[1]) < .15
    a = score.answers(dict(say=['Rome', 'rome', 'Oslo'], marks=[1., 5., 2.], trees=dict(left=[[0, math.log(.3), 4, 1], [1, math.log(.1), 9, 1], [2, math.log(.2), 40, 1]])), 'left'); assert [(round(math.exp(p), 6), s, t) for p, s, t in a] == [(.4, 1., 'Rome'), (.2, 2., 'Oslo')]
    assert len(score.answers(dict(say=['Rome', 'Oslo'], marks=[1., 2.], trees=dict(left=[[0, -1., 4, 1], [1, -2., 40, 1]])), 'left', 32)) == 1
    x, y = score.Cell([[0, 0, 1, None, None, None, None, None]], 5), score.Cell([[0, 1, None, None, None, None, None, None]], 5); assert abs(x.same(y) - (5 / 3 - 2)) < 1e-9 and abs(x.same(y) + y.same(x)) < 1e-9; print('the formulas agree with the count of every case')


def full(folder):
    """tree better than the others, the late cell worse: the report must say so"""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); gold = json.loads((HOME / 'gold.json').read_text()); rng = random.Random(2)
    def text(s, i, right, some): g = gold[s][i].get('answers'); return (rng.choice(g[:some])[0] if g and rng.random() < right else f'nothing {rng.randrange(9)}')
    with open(folder / 'cells.jsonl', 'w') as f:
        for m, s, a, seed, i in (c for l in plan.cells() for c in l):
            r = dict(model=m, data=s, arm=a, seed=seed, id=i)
            if a in ('tree', 'controls', 'sample', 'lists'):
                say = list(dict.fromkeys(text(s, i, .5, 9) for _ in range(12))); marks = [rng.gauss(0 if t.startswith('nothing') else 2, 1) for t in say]; law = lambda: [[j, -rng.random() * 4, rng.randrange(1, 112), 2] for j in range(len(say))]; r.update(say=say, marks=marks, rows=90, calls=9)
                r.update(trees={k: law() for k in (['left'] if a == 'tree' else ['sure', 'step', 'n90', 'n99'])}) if a in ('tree', 'controls') else r.update(counts=[[j, 1 + rng.randrange(3)] for j in range(len(say))])
            else: r.update(texts=[text(s, i, .15 if a.endswith('late') else .3, 3) for _ in range(8)])
            f.write(json.dumps(r) + '\n')
    with open(folder / 'timing.jsonl', 'w') as f: [f.write(json.dumps(dict(model=m, data=s, arm=a, seed=z, id=i, seconds=rng.random())) + '\n') for m, s, a, z, i in plan.spread(*plan.CLOCK)]
    R = score.main(folder, HOME); assert all(v is not None for v in R.out['rules'].values()), R.out['rules']; json.loads((folder / 'summary.json').read_text())


if __name__ == '__main__': os.chdir(HOME) if len(sys.argv) > 2 else None; full(sys.argv[1]) if len(sys.argv) > 2 else formulas()

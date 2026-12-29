"""The mathematics of the method, checked with numbers on made-up lists; no model, no data. From the project root: PYTHONPATH=. ~/bienkieu_env/bin/python experiments/reach_dev/pool/next/math_check.py

    law       q(x) ~ p(x)^alpha exp(beta s(x)) is the only maximum of alpha E[log p] + beta E[s] + H; beta = 0 is the power distribution of Fang et al. (COLM 2026, proposition 3)
    openings  the same law summed over the answers behind a first token; SCOUT is the case of one answer behind each of them
    tokens    choosing token by token at the branch points is the same as drawing a whole answer
    coverage  D_K and its slopes"""
import itertools, math
import numpy as np
from experiments.reach_dev.pool.next.branch import formula
g, A, BETA, bad = np.random.default_rng(0), .25, 2.5, 0


def check(name, gap, limit):
    global bad
    bad += not gap <= limit; print('ok  ' if gap <= limit else 'BAD ', name, f'(largest gap {gap:.1e})')


def value(r, p, s): r = np.maximum(r, 1e-300); return float((r * (A * np.log(p) + BETA * s - np.log(r))).sum())


one, beaten, power = 0., 0., 0.
for _ in range(300):
    n = int(g.integers(2, 17)); p = g.dirichlet(np.ones(n) * .5) * g.uniform(.3, 1) + 1e-6; s = g.normal(0, 2, n); q = np.array(formula(p, s)); top = value(q, p, s)
    for _ in range(60):
        r = g.dirichlet(np.ones(n) * g.choice([.1, 1, 10])) if g.random() < .5 else (lambda x: x / x.sum())(q * np.exp(g.normal(0, .05, n)))
        kl = float((np.maximum(r, 1e-300) * np.log(np.maximum(r, 1e-300) / q)).sum()); one = max(one, abs(top - value(r, p, s) - kl)); beaten = max(beaten, value(r, p, s) - top)
    power = max(power, np.abs(np.array(formula(p, 0 * s)) - p ** A / (p ** A).sum()).max())
check('any other distribution loses exactly its KL distance to q', one, 1e-9); check('no other distribution does better', beaten, 1e-9); check('without the check it is the power distribution', power, 1e-12)

sums, scout, steps = 0., 0., 0.
for _ in range(300):
    first = g.dirichlet(np.ones(int(g.integers(2, 7)))); second = [g.dirichlet(np.ones(int(g.integers(1, 5)))) for _ in first]; third = [[g.dirichlet(np.ones(int(g.integers(1, 4)))) for _ in w] for w in second]
    X = [(v, i, j) for v in range(len(first)) for i in range(len(second[v])) for j in range(len(third[v][i]))]; p = np.array([first[v] * second[v][i] * third[v][i][j] for v, i, j in X]); s = g.normal(0, 2, len(X)); q = np.array(formula(p, s)); at = {x: k for k, x in enumerate(X)}
    G = np.array([sum((second[v][i] * third[v][i][j]) ** A * math.exp(BETA * s[at[v, i, j]]) for w, i, j in X if w == v) for v in range(len(first))]); law = first ** A * G; law /= law.sum()  # weight of an opening: p(v)^alpha times the sum over the answers behind it
    sums = max(sums, max(abs(law[v] - sum(q[at[x]] for x in X if x[0] == v)) for v in range(len(first))))
    for x in X:  # the three choices one after the other, each with the sum over what lies behind it
        v, i, j = x; behind = lambda head: sum(p[at[y]] ** A * math.exp(BETA * s[at[y]]) for y in X if y[:len(head)] == head); steps = max(steps, abs(q[at[x]] - behind((v,)) / behind(()) * behind((v, i)) / behind((v,)) * behind(x) / behind((v, i))))
    z = np.log(first) + g.normal(); t = g.normal(0, 2, len(first)); e = np.exp(z / 4 + BETA * t); scout = max(scout, np.abs(np.array(formula(first, t)) - e / e.sum()).max())  # one answer behind every opening
check('the weight of an opening is p(v)^alpha times the sum over the answers behind it', sums, 1e-12); check('one answer behind every opening gives the formula of SCOUT, exp(z/T + beta s) with T = 1/alpha', scout, 1e-12); check('choosing token by token is drawing the whole answer', steps, 1e-12)

cover, slope = 0., 0.
for _ in range(60):
    n = int(g.integers(2, 5)); q = g.dirichlet(np.ones(n)); right = g.random(n) < .6; K = int(g.integers(1, 6))
    all_ = sum(np.prod(q[list(d)]) * len({x for x in d if right[x]}) for d in itertools.product(range(n), repeat=K)); cover = max(cover, abs(all_ - sum(1 - (1 - x) ** K for x in q[right])))
    m, w = int(g.integers(3, 9)), int(g.integers(1, 5)); p, s, c = g.dirichlet(np.ones(m)), g.normal(0, 1, m), g.dirichlet(np.ones(w + 1), m)[:, :w]  # c[v, g]: chance of the right answer g behind the opening v
    def both(b): e = p ** A * np.exp(b * s); a = e / e.sum() @ c; return np.array([a.sum(), (1 - (1 - a) ** 8).sum()])
    e = p ** A * np.exp(BETA * s); q = e / e.sum(); a = q @ c; da = (q * (s - q @ s)) @ c; slope = max(slope, np.abs(np.array([da.sum(), (8 * (1 - a) ** 7 * da).sum()]) - (both(BETA + 1e-5) - both(BETA - 1e-5)) / 2e-5).max())
check('D_K, against every possible outcome of K drafts', cover, 1e-12); check('the slopes of accuracy and of D_8 in beta', slope, 1e-7); check('a small gain counts 89 times as much at 5% as at 50%', abs((.95 / .5) ** 7 - 89.4), .05)
p, s = np.array([.8, .2]), np.zeros(2); q = np.array(formula(p, s)); D = lambda q: (1 - (1 - q) ** 8).sum(); print(f'note: q is the best for the objective above, not for the number of different right answers: with two right answers at .8 and .2 it draws {q[0]:.2f} and {q[1]:.2f} (D_8 {D(q):.4f}), equal shares give {D(np.array([.5, .5])):.4f}, plain sampling {D(p):.4f}')
print('ALL FINE' if not bad else f'{bad} BAD')

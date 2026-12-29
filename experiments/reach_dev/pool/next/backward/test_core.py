"""Checks that need no real model; nothing here says anything about real scores. From the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/backward/test_core.py"""
import itertools, math, re
import numpy as np, torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next.backward import core
MASK, STOP = opening.MASK, opening.STOPS[-1]; done = []
def check(name, ok, note=''): done.append(bool(ok)); print(('ok   ' if ok else 'FAIL ') + name + (f'  ({note})' if note else ''))


class World:
    """knows every pair (question, answer) and its chance, so all its answers agree with one table. The prompt is [90, question, 91], the answer stands in the 16 cells behind it.
    weak: another table that it uses as long as the whole question is in view: then the order matters"""
    def __init__(self, C, A, J, weak=None): self.C, self.A, self.J, self.weak, self.rows, self.calls = C, [list(a) + [STOP] + [opening.STOPS[0]] * (15 - len(a)) for a in A], J, J if weak is None else weak, 0, 0
    def __call__(self, rows):
        self.rows += len(rows); self.calls += 1; n = len(self.C[0]); z = torch.full((len(rows), len(rows[0]), 126464), -50.); S = np.array([[90, *c, 91, *a] for c in self.C for a in self.A])
        for i, x in enumerate(np.array(rows)):
            w = (self.weak if (x[1:1 + n] != MASK).all() else self.J).ravel() * np.all((x == MASK) | (x == S), 1)
            for j in np.flatnonzero(x == MASK):
                for t in np.unique(S[w > 0, j]): z[i, j, t] = math.log(w[S[:, j] == t].sum() / w.sum())
        return z


def world(g, n, m=6, chain=False):
    """n words in the question, each one of two, and m answers of one to three tokens. chain: given the answer every word depends on the word before it only"""
    C = [tuple(10 * (k + 1) + b for k, b in enumerate(c)) for c in itertools.product((0, 1), repeat=n)]; A = [(200 + int(g.integers(2)), *(300 + k,) * int(g.integers(0, 3)), 400 + k) for k in range(m)]; pop = g.gamma(.5, size=m) + .02
    if not chain: return C, A, g.dirichlet(np.ones(len(C) * m) * .5).reshape(len(C), m) + 1e-6
    J = np.ones((len(C), m)) * pop
    for a in range(m):
        first, step = g.beta(.7, .7), g.beta(.7, .7, (n, 2))
        for c in range(len(C)):
            b = [w % 10 for w in C[c]]; J[c, a] *= (first if b[0] else 1 - first) * np.prod([step[k, b[k - 1]] if b[k] else 1 - step[k, b[k - 1]] for k in range(1, n)])
    return C, A, J


def both(net, c, A, cells=None):
    p = [90, *c, 91]; cells = cells or [(k + 1, frozenset([str(t)])) for k, t in enumerate(c)]; X = [(list(a), ' '.join(map(str, a))) for a in A]; R = core.read(net, p, cells, X); seen, blind = core.usual(net, p, cells, X)
    return {k: np.array([sum(a[k]) - sum(R['empty'][s][k]) for a, s in zip(R['answer'], R['of'])]) for k in ('steps', 'whole')} | dict(usual=np.array(seen) - np.array(blind), seen=np.array(seen), rows=net.rows, raw=R)


# 1. the order of the reading
ok = all(sorted(sum(core.halving(n), [])) == list(range(n)) and len(core.halving(n)) == (int(math.log2(n)) + 1 if n else 0) and all(any(min(a, b) < s < max(a, b) for s in sum(core.halving(n)[:k], [])) for k, l in enumerate(core.halving(n)) for a, b in itertools.combinations(l, 2)) for n in range(40))
check('every word is read once, in about log2(n) steps, and two words of one step always have a written word between them', ok)

# 2. a model that agrees with one table: Bayes' rule holds, so the two orders have to give the same number
gap = []
for trial in range(20): g = np.random.default_rng(trial); C, A, J = world(g, 2); v = both(World(C, A, J), C[int(g.integers(len(C)))], A); gap.append(np.abs(v['steps'] - v['usual']).max())
check('a model whose answers do not depend on the order: backward and usual order give the same number', max(gap) < .01, f'largest gap {max(gap):.4f}, numbers are stored with three digits')
gap, plain = [], []
for trial in range(20):
    g = np.random.default_rng(50 + trial); C, A, J = world(g, 7, chain=True); c = int(g.integers(len(C))); v = both(World(C, A, J), C[c], A); true = np.log(J[c] / J.sum(0)); true -= true.mean(); mid = lambda x: x - x.mean()
    gap.append(np.abs(mid(v['steps']) - true).max()); plain.append(np.abs(mid(v['whole']) - true).mean())
check('seven words, each depending on its neighbour: the reading in steps is the exact chance of the question given the answer', max(gap) < .01, f'largest gap {max(gap):.4f}; all at once is off by {np.mean(plain):.2f} on average')

# 3. the table decides which answer is popular; the way back does not see it
g = np.random.default_rng(3); C, A, J = world(g, 5, 6, chain=True); J = J / J.sum(0); flat, skew = J * np.ones(6), J * np.array([50, 10, 3, 1, 1, .3]); a, b = both(World(C, A, flat), C[9], A), both(World(C, A, skew), C[9], A); d = (b['steps'] - a['steps']); e = (b['seen'] - a['seen'])
check('making an answer more popular changes its chance in the usual order and leaves the way back as it is', np.ptp(d) < .01 < 3 < np.ptp(e), f'the usual order moves by {np.ptp(e):.1f}, the way back by {np.ptp(d):.3f}')

# 4. a model that knows more in one direction than in the other
hit = {'steps': [], 'usual': []}
for trial in range(30):
    g = np.random.default_rng(200 + trial); C, A, J = world(g, 4, 8, chain=True); blur = np.outer(J.sum(1), J.sum(0)) * g.gamma(4., .25, J.shape); c = int(g.integers(len(C))); v = both(World(C, A, J, blur), C[c], A); true = J[c] / J.sum(0); y = true > np.median(true)
    for k in hit: hit[k].append(np.mean(v[k][y][:, None] > v[k][~y][None]))
check('a model that knows the link only from the answer to the question: the way back finds it, the usual order does not', np.mean(hit['steps']) > .95 and np.mean(hit['usual']) < .7, f"ranks {100 * np.mean(hit['steps']):.0f}% of the pairs rightly against {100 * np.mean(hit['usual']):.0f}%")

# 5. words that the answer repeats
g = np.random.default_rng(9); C, A, J = world(g, 3); c = C[5]; cells = [(1, frozenset(['v'])), (2, frozenset(['priya', 'v'])), (3, frozenset(['film']))]; net = World(C, A, J); X = [([*A[0]], 'V. Priya'), ([*A[1]], 'Hook'), ([*A[2]], 'the Film of V'), ([*A[3]], 'V Priya FILM')]; R = core.read(net, [90, *c, 91], cells, X); seen, blind = core.usual(net, [90, *c, 91], cells, X)
check('words that the answer repeats stay in view, the others are masked', [R['sets'][k] for k in R['of']] == [[3], [1, 2, 3], [], []] and R['answer'][2] == dict(steps=[], whole=[]) and abs(seen[3] - blind[3]) < 1e-9)
v = sum(R['answer'][0]['steps']) - sum(R['empty'][R['of'][0]]['steps']); check('with a repeated word left in view the two orders still agree', abs(v - (seen[0] - blind[0])) < .01, f'{v:+.3f} and {seen[0] - blind[0]:+.3f}')

# 6. the places of the question on a tokenizer that cuts words into pieces and puts the blank in front of them
class Pieces:
    def __init__(self): self.v = {}
    def enc(self, s): return [self.v.setdefault(w, len(self.v)) for w in re.findall(r'<\w+>| ?[^\W_]{1,3}| ?[^\w\s]|\s', s)]
    def decode(self, ids, **k): r = {i: w for w, i in self.v.items()}; return ''.join(r[i] for i in ids)
t = Pieces(); q = ' Who directed the film that V. Priya produced? '; ids = t.enc(f'<user>Question:{q}Give only one answer.<reply>'); cells = core.places(t, ids, q); left = lambda a: ''.join(t.decode([ids[k]]) if k in core.hidden(cells, a) else '_' for k, _ in cells)
check('exactly the text of the question can be masked, not the instruction around it', t.decode([ids[k] for k, _ in cells]).strip() == q.strip(), f'{len(cells)} of {len(ids)} tokens'); check('a repeated word stays in view as a whole, however it is cut and spelled', left('v priya') == ' Who directed the film that_.__ produced?', repr(left('v priya')))
# 7. the two published controls, against a second way to compute them
class Loud:
    """gives every cell its own logits, also the cells that are not masked"""
    rows = calls = 0
    def table(self, x): g = np.random.default_rng(abs(hash(tuple(x))) % 2 ** 32); return torch.tensor(g.normal(0, 2, (len(x), 126464)), dtype=torch.float32)
    def __call__(self, rows): return torch.stack([self.table(x) for x in rows])
net, p, X = Loud(), list(range(40, 52)), [([200, 300], 'a'), ([201], 'b'), ([7] * 15, 'long')]; got = core.again(net, p, X); want = []
for a, _ in X:
    x = p + core.canvas(a); z = net.table(x); z[:, MASK] = -torch.inf; z = z.log_softmax(-1); e = len(p) + min(len(a), 12); want.append(sum(max(float(z[k, x[k]]), -40.) for k in range(e - 10, e)))
check('DiSE: the last ten tokens of prompt and answer, all in view, each answer in one row', np.allclose(got, want, atol=1e-3) and [len(core.canvas(a)) for a, _ in X] == [16] * 3)
g = np.random.default_rng(21); C, A, J = world(g, 3); c, net = C[2], World(C, A, J); v = both(net, c, A); joint = J / J.sum(); k = C.index(c); true = np.log(joint[k] / joint[k].sum()) - np.log(joint.sum(0)); check('PMI: chance with the question in view over chance with the question masked, exact', np.allclose(v['usual'], true, atol=1e-3))
print('ALL FINE' if all(done) else 'SOMETHING FAILS')

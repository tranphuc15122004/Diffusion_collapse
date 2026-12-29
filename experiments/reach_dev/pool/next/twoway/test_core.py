"""Checks that need no real model. From the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/twoway/test_core.py"""
import collections, math
import numpy as np, torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next import branch as B
from experiments.reach_dev.pool.next.twoway import core as T
MASK, STOP = opening.MASK, opening.STOPS[-1]; done = []
def check(name, ok, note=''): done.append(bool(ok)); print(('ok   ' if ok else 'FAIL ') + name + (f'  ({note})' if note else ''))


class Net:
    """knows some answers and their chances. shy: {token: factor}, openings that it undervalues as long as nothing to the right of them is in view"""
    def __init__(self, law, shy={}): self.A = np.array([list(a) + [STOP] * (16 - len(a)) for a in law]); self.p, self.shy, self.rows, self.calls = np.array(list(law.values())), shy, 0, 0
    def __call__(self, rows):
        self.rows += len(rows); self.calls += 1; z = torch.full((len(rows), 16, 126464), -40.)
        for i, x in enumerate(np.array(rows)):
            w = self.p * np.all((x == MASK) | (x == self.A), 1)
            if self.shy and x[0] == MASK and (x == MASK).all(): first = w * np.array([self.shy.get(int(a), 1.) for a in self.A[:, 0]])
            else: first = w
            for j in range(13):
                v = first if j == 0 else w; c = collections.Counter()
                for t, q in zip(self.A[v > 0, j].tolist(), v[v > 0].tolist()): c[t] += q
                s = sum(c.values()) or 1.
                for t, q in c.items(): z[i, j, t] = math.log(q / s)
        return z


class Tok:
    def decode(self, ids, **k): return ' '.join(map(str, [ids] if isinstance(ids, int) else ids))


def language(g, n=60, stem=()):
    law = {}
    while len(law) < n: law[(*stem, *(int(x) for x in g.integers(1, 30, g.integers(1, 5))))] = float(g.gamma(.6)) + 1e-6
    law = {a: p for a, p in law.items() if not any(a != b and b[:len(a)] == a for b in law)}; s = sum(law.values()); return {a: p / s for a, p in law.items()}


# 1. a model whose answers do not depend on the order: four orders say the same as one
gap, differ, extra = 0., 0, 0.
for trial in range(30):
    g = np.random.default_rng(trial); law = language(g, stem=[(), (77,), (77, 78)][trial % 3]); net = Net(law); root = B.look(net, [], 16); known = {}; p, z = T.gap(net, [], root, known); row, note = T.openings(net, [], p, z)
    gap = max(gap, float((T.law(row)[len(p)] - T.law(z)[len(p)]).abs().max())); extra = max(extra, abs(note['extra'])); assert note['at'] == 1 + trial % 3
    a, b = Net(law), Net(law); found, ends, rounds, note = T.grow(b, [], root, 60, {}, Tok(), (16,)); one = B.grow(a, [], root, 60 - 12, {}, Tok(), (16,))[0]
    x, y = ({v['text']: v['p'] for v in B.merge(f, Tok(), most=16)} for f in (found, one)); differ += list(x) != list(y) or max(abs(x[t] - y[t]) for t in x) > 1e-6; assert b.rows <= 60
check('a model whose answers do not depend on the order: the four orders give the chances of one, and the tree is the same', gap < 1e-5 and differ == 0 and extra < 1e-4, f'largest change of a chance {gap:.1e}, {differ} of 30 lists differ')

# 2. a model that undervalues some openings as long as it sees nothing behind them
found, lost, more = [], [], []
for trial in range(30):
    g = np.random.default_rng(100 + trial); law = language(g, 80); heads = collections.Counter()
    for a, p in law.items(): heads[a[0]] += p
    shy = {t: .002 for t, _ in heads.most_common(12)[2:12:3]}; net = Net(law, shy); root = B.look(net, [], 16); hidden = {Tok().decode(a) for a in sorted((a for a in law if a[0] in shy), key=lambda a: -law[a])[:3]}
    one = {x['text'] for x in B.merge(B.grow(Net(law, shy), [], root, 112, {}, Tok(), (16,))[0], Tok(), most=16)}; own = Net(law, shy); two = {x['text'] for x in B.merge(T.grow(own, [], root, 112, {}, Tok(), (16,))[0], Tok(), most=16)}
    assert own.rows <= 112; found.append(len(two & hidden) / len(hidden)); lost.append(len(one & hidden) / len(hidden)); mass = lambda S: sum(p for a, p in law.items() if Tok().decode(a) in S); more.append(mass(two) - mass(one))
check('a model that hides openings from the usual order: at the same number of rows four orders bring them back', np.mean(found) > .6 > .1 > np.mean(lost), f'{100 * np.mean(found):.0f}% of the hidden answers in the list, {100 * np.mean(lost):.0f}% with one order; the list holds {np.mean(more):+.2f} of the true chance')

# 3. the way back: the chance of the question given the answer, against full enumeration
g = np.random.default_rng(5); C, A = [(1, 2, 3, 4), (1, 5, 3, 6), (7, 2, 3, 4), (7, 5, 8, 6)], [(20,), (21, 22), (23,), (24, 25, 26)]; J = g.dirichlet(np.ones(16)).reshape(4, 4); prompt = [90, 0, 0, 0, 0, 91]
class Joint:
    def __init__(self): self.rows = self.calls = 0
    each = B.Net.each
    def __call__(self, rows):
        self.rows += len(rows); z = torch.full((len(rows), len(rows[0]), 126464), -40.)
        for i, x in enumerate(rows):
            fit = {(c, a): J[c, a] for c in range(4) for a in range(4) if all(x[1 + k] in (MASK, C[c][k]) for k in range(4)) and (x[6] == MASK or tuple(x[6:6 + len(A[a])]) == A[a] and x[6 + len(A[a])] == STOP)}; s = sum(fit.values())
            for k in range(4):
                n = collections.Counter()
                for (c, a), p in fit.items(): n[C[c][k]] += p / s
                for t, p in n.items(): z[i, 1 + k, t] = math.log(p)
        return z
bad = 0.
for c in range(4):
    out = T.back(Joint(), [90, *C[c], 91], [1, 2, 3, 4], A)
    for a in [*range(4), None]:
        v = out[4 if a is None else a]; w = J.sum(1) if a is None else J[:, a]
        for h, got in ((range(2), v[0][:2]), (range(2, 4), v[0][2:]), (range(4), v[1])):
            for k, x in zip(h, got): see = [d for d in range(4) if len(h) == 4 or all(C[d][m] == C[c][m] for m in range(4) if m not in h)]; bad = max(bad, abs(x - math.log(sum(w[d] for d in see if C[d][k] == C[c][k]) / sum(w[d] for d in see))))
check('the way back gives the chance of every hidden word given the answer', bad < .011, f'largest gap to full enumeration {bad:.3f} (numbers are stored with two digits)')

# 4. the places of the question's words, on a tokenizer that puts the blank in front of a word
class Words:
    def __init__(self): self.v = {}
    def enc(self, s):
        import re; return [self.v.setdefault(w, len(self.v)) for w in re.findall(r'<\w+>| ?\w+| ?[^\w\s]|\s', s)]
    def decode(self, ids, **k): r = {i: w for w, i in self.v.items()}; return ''.join(r[i] for i in ids)
t = Words(); q = 'Which film was directed by John Woo?'; ids = t.enc(f'<user>{q} Give one answer only.<reply>'); at = T.words(t, ids, q)
check('exactly the words of the question are masked, not the instruction behind them', t.decode([ids[k] for k in at]) == q, f'{len(at)} of {len(ids)} tokens')
print('ALL FINE' if all(done) else 'SOMETHING FAILS')

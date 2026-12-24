"""Self-check of opening.py on a small language: the law of one draft is the stated one, drafts that left the opening have different texts, stop probabilities stay those of the reference.
usage: python -m experiments.reach_dev.pool.lfcode.check_opening arm"""
import collections, random, sys
import torch
from experiments.reach_dev.pool.lfcode import opening as O

V, EOS, N = 12, 11, 1200
O.STOPS, O.MASK = (EOS,), 99
R = random.Random(0)


def raw(prefix):
    r = random.Random(repr(prefix)); w = [r.random() ** 4 for _ in range(V)]
    w[EOS] = 0 if not prefix else .25 * sum(w[:EOS])
    if prefix == ():
        w = [.55, .2, .1, .05, .03, .03, .02, .02, 0, 0, 0, 0]
    return [x / sum(w) for x in w]


def ref(prefix):  # temperature .6, top-p .95
    w = [x ** (1 / .6) for x in raw(prefix)]; s = sum(w); o = sorted(range(V), key=lambda i: -w[i]); c, out = 0, [0.] * V
    for i in o:
        if c >= .95 * s: break
        out[i], c = w[i], c + w[i]
    return [x / c for x in out]


yes = lambda prefix, tokens: [.3 + .06 * ((7 * t + len(prefix)) % 11) for t in tokens]


def target(opt):
    law, m = {}, O.Opening({}, None, yes, **opt)
    def go(prefix, p, on, mass):
        if len(prefix) == 3 or EOS in prefix:
            law[prefix] = law.get(prefix, 0) + p; return
        q, n = ref(prefix), 0
        if on:
            t, w, n = m.law(torch.tensor(q), torch.tensor(raw(prefix)), list(prefix)); assert abs(sum(float(x) for a, x in zip(t.tolist(), w) if a == EOS) - q[EOS]) < 1e-6
            q = [0.] * V
            for a, x in zip(t.tolist(), w.tolist()): q[a] += x
        for t in range(V):
            if q[t] > 0:
                go(prefix + (t,), p * q[t], on and mass * q[t] > (1 + 1e-6) / 8 and not (opt.get('once') and n > 1), mass * q[t])
    go((), 1., True, 1.)
    return law


opt = O.ARMS[sys.argv[1]]; want, got, distinct, same, g = target(opt), collections.Counter(), 0, 0, torch.Generator().manual_seed(1)
P, Q = {}, {}
for _ in range(N):
    x = torch.full((8, 3), 99); s = O.Opening({'x': x}, g, yes, **opt)
    def host(logits, **kw):
        p, q = torch.full((8, 3, V), 1 / V), torch.full((8, 3, V), 1 / V)
        for k, row in enumerate(x.tolist()):
            if 99 in row:
                j = row.index(99); a = tuple(row[:j]); P[a], Q[a] = P.get(a) or raw(a), Q.get(a) or ref(a); p[k, j], q[k, j] = torch.tensor(P[a]), torch.tensor(Q[a])
        x0 = torch.multinomial(q.view(-1, V), 1, generator=g).view(8, 3)
        return dict(x0=x0, raw_probs=p, sample_probs=q, rank_probs=q)
    f, left = s.tokens(host), [None] * 8
    while (x == 99).any():
        x0 = f(torch.zeros(8, 3, V))['x0']
        for k, row in enumerate(x.tolist()):
            if not s.on[k] and left[k] is None: left[k] = tuple(t for t in row if t != 99)
            if 99 in row and (s.on[k] or R.random() < .6):
                j = row.index(99); x[k, j] = x0[k, j]
                if x0[k, j] == EOS: x[k, j:] = EOS
    texts = [tuple(r[:r.index(EOS) + 1] if EOS in r else r) for r in x.tolist()]; got.update(texts); distinct += len(set(texts))
    own = [t for t, m in zip(left, s.mass) if t and m <= (1 + 1e-6) / 8 and EOS not in t]; same += len(own) - len(set(own))
err = max(abs(got[t] / (8 * N) - p) for t, p in want.items())
assert not set(got) - set(want) and err < .015, err
if opt.get('spread', True): assert same == 0, same
print(f"{sys.argv[1]:13s} law of one draft: largest error {err:.4f} over {len(want)} texts; distinct texts of 8 {distinct / N:.2f}, independent drafts of that law {sum(1 - (1 - p) ** 8 for p in want.values()):.2f}; repeats among drafts that left with mass <= 1/8: {same}")

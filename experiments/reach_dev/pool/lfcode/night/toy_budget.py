# the budget version on the small language of check_opening.py: planned number of drafts per option, stop probability kept, no draft lost
import collections, random, sys
sys.argv = ['x', 'open']
src = open('experiments/reach_dev/pool/lfcode/check_opening.py').read().split('opt = O.ARMS')[0]
exec(src)
from experiments.reach_dev.pool.lfcode import budget as B
W = dict(p=.4, token=.35, whole=.22); look = lambda prefix, t: [.2 + .07 * ((5 * a + len(prefix)) % 11) for a in t]
P, Q, R0 = {}, {}, random.Random(0); g = torch.Generator().manual_seed(1); first = collections.Counter(); ends = collections.Counter(); n = 400; stops = 0; same = own_all = 0
for _ in range(n):
    x = torch.full((8, 3), 99); s = B.Budget({'x': x}, g, yes, look, weights=W)
    def host(logits, **kw):
        p, q = torch.full((8, 3, V), 1 / V), torch.full((8, 3, V), 1 / V)
        for k, row in enumerate(x.tolist()):
            if 99 in row:
                j = row.index(99); a = tuple(row[:j]); P[a], Q[a] = P.get(a) or raw(a), Q.get(a) or ref(a); p[k, j], q[k, j] = torch.tensor(P[a]), torch.tensor(Q[a])
        return dict(x0=torch.multinomial(q.view(-1, V), 1, generator=g).view(8, 3), raw_probs=p, sample_probs=q, rank_probs=q)
    f = s.tokens(host); left = [None] * 8
    while (x == 99).any():
        x0 = f(torch.zeros(8, 3, V))['x0']
        for k, row in enumerate(x.tolist()):
            if not s.on[k] and left[k] is None: left[k] = tuple(t for t in row if t != 99)
            if 99 in row and (s.on[k] or R0.random() < .6):
                j = row.index(99); x[k, j] = x0[k, j]
                if x0[k, j] == EOS: x[k, j:] = EOS
    first[tuple(sorted(collections.Counter(x[:, 0].tolist()).items()))] += 1
    own = [t for t, m in zip(left, s.mass) if t and m <= (1 + 1e-6) / 8 and EOS not in t]; own_all += len(own); same += len(own) - len(set(own))
v, w, k = B.Budget({}, None, yes, look, weights=W).law(torch.tensor(ref(())), torch.tensor(raw(())), [])
print('planned drafts per first token', {int(a): round(float(b) * 8, 3) for a, b in zip(v, w)}, '| seen', first.most_common(3)); print('drafts alone', own_all, 'equal to another', same)
a = tuple([int(v[int(w.argmax())])]); t, w2, _ = B.Budget({}, None, yes, look, weights=W).law(torch.tensor(ref(a)), torch.tensor(raw(a)), list(a), 6.)
print('next token: stop share', round(sum(float(b) for i, b in zip(t.tolist(), w2) if i == EOS), 4), 'reference', round(ref(a)[EOS], 4), 'total', round(float(w2.sum()), 6))

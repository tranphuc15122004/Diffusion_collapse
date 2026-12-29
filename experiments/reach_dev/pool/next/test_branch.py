"""Tests with a made-up model whose answers and probabilities are known. usage, from the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/test_branch.py"""
import math, types
import numpy as np, torch
from experiments.reach_dev.pool.lfcode import opening
opening.MASK, opening.STOPS = 200, (201, 202)
from experiments.reach_dev.pool.next import branch as B

class Tok:  # one token for each character
    def __call__(self, s, add_special_tokens=False): return {'input_ids': [ord(c) if ord(c) < 200 else 199 for c in s]}
    def decode(self, ids, **k): return ''.join(chr(i) for i in ids if i < 200)
    def apply_chat_template(self, turns, **k): return ''.join(f"<{t['role'][0]}>{t['content']}" for t in turns) + '<a>'
ANS = {'gdoc': .40, 'gmeet': .25, 'gsheet': .15, 'zoom': .12, 'zip': .08}
class Model:
    device = 'cpu'
    def __call__(self, x):
        z = torch.full((*x.shape, 210), -30.)
        for r, row in enumerate(x.tolist()):
            if 200 not in row: continue
            i = row.index(200); start = i
            while start and row[start - 1] < 200 and start > PROMPT: start -= 1
            pre = ''.join(chr(t) for t in row[start:i]); fit = {a: p for a, p in ANS.items() if a.startswith(pre)} or {pre: 1.}
            for j in range(i, len(row)):
                law = {}
                for a, p in fit.items(): t = ord(a[j - start]) if j - start < len(a) else 201; law[t] = law.get(t, 0) + p
                s = sum(law.values())
                for t, p in law.items(): z[r, j, t] = math.log(p / s)
        return types.SimpleNamespace(logits=z)
tok, prompt = Tok(), [65, 66, 67]; PROMPT = len(prompt)
net = B.Net(Model()); found = B.grow(net, prompt, B.look(net, prompt, 16), 64)[0]; got = B.merge(found, tok)
assert {a['text'] for a in got} == set(ANS), got
assert all(abs(a['p'] - ANS[a['text']]) < 1e-3 for a in got), [(a['text'], a['p']) for a in got]
at = {a['text']: a['at'] for a in got}; assert at == {'gdoc': (1, 2), 'gmeet': (1, 2), 'gsheet': (1, 2), 'zoom': (1, 2), 'zip': (1, 2)}, at
print('tree: right answers, probabilities and branch points; rows read', found[-1]['used'], 'for', len(got), 'answers')
ANS = {'one docs': .6, 'one meet': .4}; net = B.Net(Model()); found = B.grow(net, prompt, B.look(net, prompt, 16), 64)[0]; got = B.merge(found, tok); assert [a['at'] for a in got] == [(5,), (5,)] and found[-1]['used'] == 3; print('a shared opening is written without a choice, the only branch point is cell 5')
# share: against a direct search, and its two limits
rng = np.random.default_rng(0)
for lam in (0, .3, 2):
    r = rng.uniform(.05, .95, 12); q = np.array(B.share(r.tolist(), 8, lam)); value = lambda q: float((r * (1 - (1 - q) ** 8 + lam * 8 * q)).sum()); best = value(q)
    other = max(value(np.abs(v) / np.abs(v).sum()) for v in (q + rng.normal(0, s, 12) * (q > 0 if s < .02 else 1) for s in (.001, .01, .05, .2) for _ in range(3000))); assert best >= other - 1e-9, (lam, best, other); assert abs(q.sum() - 1) < 1e-9
assert np.allclose(B.share([.5] * 5), .2); assert B.share([.9, .1], 8, 1e6)[0] > .999
print('share: no other division of the drafts holds more right answers; equal chances are shared equally')
a = B.Ask(B.Net(Model()), tok, 'Name a metal.'); names = ['iron', 'tin', 'gold']
assert len(a.single(B.CONDITIONS, names)) == 3 and [len(v) for v in a.side(names, 4)] == [3] * 4 and len(a.like('x', names)) == 3 and len(a.reverse(names)) == 3
o = a.orders(3, 8); assert all(sorted(x) == [0, 1, 2] for x in o) and o == a.orders(3, 8)
print('checks run; the reading orders depend on the question alone')

"""checks on made-up models. PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/lines/test_core.py"""
import math, types
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next import branch as B, fake
from experiments.reach_dev.pool.next.lines import core, job
from experiments.reach_dev.pool.next.orders import core as tree
torch.set_num_threads(4); ANS = {'Ada': .60, 'Bern': .2, 'Cork': .12, 'Dora K': .05, 'Eve': .03}; bad = []
def ok(name, good): print('ok  ' if good else 'BAD ', name); bad.extend([] if good else [name])
for family in ('llada', 'dream'):
    kit = fake.kit(family, ANS); plain = kit.model.forward; seen = []
    def lists(input_ids, *a, **k):
        """on a canvas with several lines the first line prefers the usual answer and the others are even"""
        out = plain(input_ids, *a, **k); z = out.logits.roll(1, 1) if family == 'dream' else out.logits.clone()
        for r, x in enumerate(input_ids.tolist()):
            starts = [i + 3 for i in range(len(x) - 2) if x[i:i + 3] == [ord(c) for c in '[a]']]; s = starts[-1]
            if x[s:].count(10) == 7:
                seen.append(x[s:]); line = 0
                for i in range(s, len(x)):
                    if x[i] == 10: line += 1
                    elif i == s or x[i - 1] == 10:
                        z[r, i] = -30.
                        for name, p in ANS.items(): z[r, i, ord(name[0])] = math.log(p if line == 0 else 1 / len(ANS))
        return types.SimpleNamespace(logits=z.roll(-1, 1) if family == 'dream' else z)
    kit.model.forward = lists; net = B.Net(kit.model); ask = B.Ask(net, kit.tok, 'Who?'); many, first = core.lines(net, ask); law = {n: round(float(many[ord(n[0])].exp()), 3) for n in ANS}; one = {n: round(float(first[ord(n[0])].exp()), 3) for n in ANS}
    ok(f'{family}: the first line gives the usual law, eight lines the mean of all of them {law}', all(abs(one[n] - ANS[n]) < 1e-3 and abs(law[n] - (ANS[n] + 7 / 5) / 8) < 1e-3 for n in ANS)); ok(f'{family}: seven rows, widths 2 to 8, no word written', net.rows == 7 and sorted({len(x) for x in seen}) == [8 * w + 8 for w in range(2, 9)] and all(t == opening.MASK or t == 10 or t in opening.STOPS for x in seen for t in x))
    prompt = kit.tok('[u]Who?[a]')['input_ids']; f = {kit.tok.decode(x['ids']): math.exp(x['logp']) for x in tree.grow(core.Root(net, len(prompt), many), prompt, 'left', 100) if x['ended']}; ok(f'{family}: only the first token of the tree changes', all(abs(f.get(n, 0) - law[n]) < 2e-3 for n in ANS))
    x = job.one(kit, dict(id='q', question='Who?')); ok(f'{family}: a whole question', set(x['trees']) == {'usual', 'first', 'lines'} and len(x['say']) == len(x['verdict']) == len(x['marks']['conditions~']) == len(x['marks']['dialog~']) and len(x['opening']) == 24)
# a model without contradictions: answers with their chances and the chance of a Yes behind each. The verdict read first has to give the log odds of the usual check
RIGHT = {'Ada': .9, 'Bern': .2, 'Cork': .7, 'Dora K': .5, 'Eve': .05}
class Exact:
    def __init__(self, left): self.left = left
    def __call__(self, rows):
        z = torch.full((len(rows), len(rows[0]), 151936), -30.)
        for r, row in enumerate(rows):
            n = next(i for i in range(self.left, len(row)) if row[i] == ord('[')) - self.left; cells = row[self.left:self.left + n]; end = len(row) - 2; W = {}
            for a, p in ANS.items():
                if len(a) == n and all(t == opening.MASK or t == ord(c) for t, c in zip(cells, a)):
                    for word, q in ((198, RIGHT[a]), (199, 1 - RIGHT[a])):
                        if row[end] in (opening.MASK, word): W[a, word] = p * q
            total = sum(W.values())
            for i in range(n):
                law = {}
                for (a, _), w in W.items(): law[ord(a[i])] = law.get(ord(a[i]), 0) + w / total
                for t, w in law.items(): z[r, self.left + i, t] = math.log(w)
            for word in (198, 199): z[r, end, word] = math.log(max(sum(w for (_, v), w in W.items() if v == word) / total, 1e-30))
        return z
ask = B.Ask(None, fake.make('dream', ANS)[1], 'Who?'); net = Exact(len('[u]Who?.[a]')); got = {n: a - b + c for n, (a, b, c) in zip(ANS, core.verdict(net, ask, [[ord(c) for c in n] for n in ANS]))}
ok('the verdict read first equals the log odds of the usual check, for answers of every length ' + str({n: round(v, 2) for n, v in got.items()}), all(abs(got[n] - math.log(q / (1 - q))) < 2e-3 for n, q in RIGHT.items()))
print('ALL FINE' if not bad else f'FAILED {bad}')

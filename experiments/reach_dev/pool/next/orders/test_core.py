"""checks of the any-order tree on made-up models. PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/orders/test_core.py"""
import math, types
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next import branch as B, fake
from experiments.reach_dev.pool.next.orders import core
torch.set_num_threads(4)
ANS = {'Ada': .30, 'Adam': .16, 'Bern': .2, 'Bonn': .12, 'Cork': .1, 'Dora K': .08, 'Eve': .04}; bad = []
def ok(name, good): print('ok  ' if good else 'BAD ', name); bad.extend([] if good else [name])
def tree(kit, found):
    out = {}
    for f in found:
        if f['ended']: t = kit.tok.decode(f['ids']); out[t] = out.get(t, 0.) + math.exp(f['logp'])
    return out
for family in ('llada', 'dream'):
    kit = fake.kit(family, ANS); prompt = kit.tok('[u]Who?[a]')['input_ids']; T = {}
    for rule in core.RULES:
        net = B.Net(kit.model); T[rule] = tree(kit, core.grow(net, prompt, rule, 400)); print('    ', family, rule, net.rows, 'rows', {k: round(v, 3) for k, v in sorted(T[rule].items(), key=lambda x: -x[1])})
    ok(f'{family}: a model without contradictions gives every answer its true chance in every order', all(abs(T[r].get(a, 0) - p) < 2e-3 for r in core.RULES for a, p in ANS.items() if p > .05) and all(set(T[r]) <= set(ANS) for r in core.RULES))
    old = B.Net(kit.model); f, _, rounds = B.grow(old, prompt, B.look(old, prompt, B.CELLS), 112, {}, kit.tok, ()); g = core.grow(B.Net(kit.model), prompt, 'left', 113)
    same = lambda v: sorted((tuple(x['ids']), round(x['logp'], 5), x['ended']) for x in v); ok(f'{family}: left is the tree that passed, answer by answer', same(f) == same(g))
    ok(f'{family}: the budget is kept', all((lambda n: (core.grow(n, prompt, r, 9), n.rows)[1])(B.Net(kit.model)) <= 9 for r in core.RULES))
    # a model that forgets an opening while the canvas is empty and knows it as soon as another word stands: Dora is invisible from the left
    plain, MASK, start = kit.model.forward, opening.MASK, len(prompt)
    def forgets(input_ids, *a, **k):
        out = plain(input_ids, *a, **k); z = out.logits.roll(1, 1) if family == 'dream' else out.logits
        for r, x in enumerate(input_ids.tolist()):
            if all(t == MASK for t in x[start:]): z[r, start, ord('D')] = -30.
        return types.SimpleNamespace(logits=z.roll(-1, 1) if family == 'dream' else z)
    kit.model.forward = forgets; F = {r: tree(kit, core.grow(B.Net(kit.model), prompt, r, 400)) for r in core.RULES}; print('     forgetful:', {r: round(F[r].get('Dora K', 0), 3) for r in F}); ok(f'{family}: what the left order cannot see, another order brings back', 'Dora K' not in F['left'] and F['open'].get('Dora K', 0) > .05)
    kit.model.forward = plain
E, X = core.EMPTY, core.END; ok('the end stands behind the last word, filler elsewhere', core.row((5, 6, X) + (E,) * 9) == [5, 6, opening.STOPS[-1]] + [opening.STOPS[0]] * 13 and core.row((5, E, X) + (E,) * 9)[:3] == [5, opening.MASK, opening.STOPS[0]])
print('ALL FINE' if not bad else f'FAILED {bad}')

"""python -m experiments.reach_dev.pool.next.blank.test_blank llada|dream      the jobs of plan.py on the made-up model of fake.py. One of its answers has two lines"""
import json, sys
import torch
from experiments.reach_dev.pool.lfcode import b200_arms as core
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next.blank import arms as A
from experiments.reach_dev.pool.next.final import test_arms as T
name = sys.argv[1]; T.LAW.update({'cairo\nor rome': .4}); kit = T.make(name); run.SIZE.update(covtest=(32, 16), inftest=(32, 16)); U, open_q = A.unified, dict(id='x2', query='Name a town.')
r = A.generate(kit, T.Q, 909, 'srd', (909,)); assert len(r['texts']) == 8 and len(set(r['texts'])) == 1, r['texts']; print(name, 'srd', r['texts'][0])
kit.mode, plain, mark = core.PLAIN, kit.model.forward, [ord(c) for c in '[a]']


def forward(input_ids, *a, **k):
    """the made-up model looks for the start of the answer at [a]; here a prompt in plain text ends in Answer: or Response:"""
    x = input_ids.clone()
    for r, row in enumerate(x.tolist()):
        at = max((i + len(w) for w in ('Answer:', 'Response:') for i in range(len(row)) if row[i:i + len(w)] == [ord(c) for c in w]), default=None)
        if at: x[r, at - 3:at] = torch.tensor(mark)
    return plain(x, *a, **k)


kit.model.forward = forward; item, short = U.before.request(kit, open_q, 0), U.before.request(kit, T.Q, 0)
assert A.lines(kit, item).stops == A.opening.STOPS and set(A.lines(kit, short).stops) > set(A.opening.STOPS) and U.before.reader is A.reader
assert A.lines(kit, item).prompt == kit.tok(kit.proto['prompts']['open_fewshot_prefix'].format(query='Name a town.').rstrip(), add_special_tokens=False)['input_ids']
r = A.generate(kit, open_q, 0, 'twig', (404, 505)); json.dumps(r, allow_nan=False); assert set(r['drafts']) == {'404', '505'} and all(len(v) == 8 and set(v) <= set(T.LAW) for v in r['drafts'].values()) and U.before.reader is A.reader
old = U.generate(kit, open_q, 0, 'twig', (404, 505)); found = {t for t, *_ in old['finished']}; assert 'cairo' in found and 'cairo\nor rome' not in found and 'cairo\nor rome' not in {t for t, *_ in r['finished']}  # 13 letters: longer than the tree
print(name, 'twig, open request, Base:', sorted({t for v in r['drafts'].values() for t in v}), 'finished', round(r['ended'], 3))
a, b = A.generate(kit, T.Q, 0, 'twig', (404,)), U.generate(kit, T.Q, 0, 'twig', (404,)); assert a['drafts'] == b['drafts']; print(name, 'short questions as before. BLANK PASSED')

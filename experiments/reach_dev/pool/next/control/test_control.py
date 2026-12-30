"""python -m experiments.reach_dev.pool.next.control.test_control llada:0|dream:0 law, llada|dream fake      on made-up models, no weights
law    a model whose laws are random and depend on the whole canvas: the first step equals the one of the baseline's own code, and the drafts hold their first token at its cell
fake   a model with known answers: both arms run through the package's own entry"""
import hashlib, json, sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from src.data_utils import format_prompt
from src.official_baselines import egi_paper as E
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next.final import test_arms as T
from experiments.reach_dev.pool.next.control import arms as A
from experiments.reach_dev.pool.next.open import leaves as L


def law(name):
    name, n = name.split(':'); kit = T.make(name); V, ends, roll = kit.model.config.vocab_size, list(opening.STOPS), -1 if name == 'dream' else 0; run.SIZE.update(inftest=(16, 8))
    def forward(input_ids=None, attention_mask=None, **k):
        z = torch.full((*input_ids.shape, V), -20.)
        for r, row in enumerate(input_ids.tolist()): g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(repr(row).encode()).digest()[:7], 'big')); z[r, :, 97:123] = torch.randn(len(row), 26, generator=g) * 1.5; z[r, :, ends[-1]] = torch.randn(len(row), generator=g) - 4
        return SimpleNamespace(logits=z.roll(roll, 1))
    kit.model.forward = forward
    q = dict(id=f'x{n}', query=f'Write about town {n}.'); item = A.before.request(kit, q, 404); at, v, p = A.first(kit, item, 16); seen, plain = [], torch.multinomial
    def spy(x, *a, **k): seen.append(x.clone()); return plain(x, *a, **k)
    with patch.object(torch, 'multinomial', spy): out = E.generate_egi_paper_batch(kit.model, kit.tok, [format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok)] * 8, arch=name, max_new_tokens=16, steps=2, mask_token_id=opening.MASK, stop_token_ids=opening.STOPS)
    assert set(out['egi_step1_positions']) == {at}; mine = torch.zeros(V); mine[v] = torch.tensor(p, dtype=torch.float32); assert seen[0].shape == (8, V) and float((seen[0] - mine).abs().max()) < 1e-6
    rows = []; plain_said = L.said
    def keep(*a): r = plain_said(*a); rows.append(r['ids']); return r
    with patch.object(L, 'said', keep): r = A.generate(kit, q, 404, 'egi_lead')
    assert r['cell'] == at and len(r['texts']) == 8 and all(t in v for t in r['firsts']); assert not rows or all(x[at] == t for x, t in zip(rows[-1], r['firsts'])); assert r['texts'] == A.generate(kit, q, 404, 'egi_lead')['texts'] != A.generate(kit, q, 505, 'egi_lead')['texts']; json.dumps(r, allow_nan=False)
    print(name, 'cell of the first step', at, 'of 16,', len(v), 'tokens, LAW PASSED')


def fake(name):
    kit = T.make(name); run.SIZE.update(inftest=(24, 12), covtest=(24, 12))
    for q in (dict(id='x2', query='Name a town.'), T.Q):
        for arm in ('egi_lead', 'lead'): r = A.generate(kit, q, 606, arm); assert len(r['texts']) == 8 and all(t in T.LAW for t in r['texts']), r['texts']; json.dumps(r, allow_nan=False); print('  ', name, arm, r['texts'][:4])
    print(name, 'FAKE PASSED')


if __name__ == '__main__': globals()[sys.argv[2]](sys.argv[1])

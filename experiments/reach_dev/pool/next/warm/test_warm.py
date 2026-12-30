"""python -m experiments.reach_dev.pool.next.warm.test_warm llada|dream law|jobs|clock      on made-up models, no weights
law     the new sampler against the old one on random numbers: which cells are chosen cannot change, the drawn token follows temperature 1, chunks keep their order
jobs    every arm of the package through its own entry; .6 gives the drafts of Prefix; nothing stays patched
clock   the four timed arms"""
import json, math, sys
from unittest.mock import patch
import torch
from src import llada_sampler as llada, model_loader as ml
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B
from experiments.reach_dev.pool.next.final import test_arms as T
from experiments.reach_dev.pool.next.warm import arms as A


def law(name):
    z = torch.randn(8, 14, 500, generator=torch.Generator().manual_seed(1)) * 3; z[..., 7] = -torch.inf; z[:, 3] = z[:, 2]; z[:, 5, 11] = 9.; kw = dict(A.USUAL, keep_full_probs=True, rank_chunk_size=1)
    def go(f): torch.manual_seed(5); return f(z, **kw), torch.rand(1)
    (old, r0), (same, r1), (hot, r2), (near, r3) = (go(f) for f in (A.run_first.lean, A.sampler(.6, 0, []), A.sampler(1., 0, []), A.sampler(1., 12, []))); assert r0 == r1 == r2 == r3, 'other random numbers are used'
    assert old.keys() == same.keys() == hot.keys() == near.keys() and all(torch.equal(old[k], same[k]) for k in old)
    for out in (hot, near): assert all(torch.equal(old[k], out[k]) for k in old if k not in A.DRAWN) and not torch.equal(old['x0'], out['x0'])  # rank_probs, raw_probs, sample_probs, max_prob, margin, neg_entropy
    p = llada._top_p_logits(z, .95).softmax(-1); torch.manual_seed(5); x = torch.cat([torch.distributions.Categorical(probs=c).sample() for c in p.split(2)]); assert torch.equal(x, hot['x0']) and torch.allclose(hot['chosen_sample_probs'], p.gather(-1, x[..., None])[..., 0], atol=1e-6)
    assert torch.allclose(hot['tok_entropy_bits'], -(torch.special.xlogy(p, p) / math.log(2)).sum(-1), atol=1e-4) and all(torch.equal(near[k][:, :12], hot[k][:, :12]) and torch.equal(near[k][:, 12:], old[k][:, 12:]) for k in A.DRAWN)
    try: A.sampler(1., 0, [])(z, **dict(kw, temperature=.9)); raise SystemExit('another temperature was let through')
    except AssertionError: print(name, 'LAW PASSED')


def jobs(name):
    kit = T.make(name); run.SIZE.update(covtest=(16, 8)); now = lambda: (llada.sample_candidates_and_rank_stats, ml.sample_candidates_and_rank_stats, llada._top_p_logits); held = now()
    for seed in (404, 505):
        r = A.generate(kit, T.Q, seed, 'same06'); assert r['same'] and r['again'], r; cold, hot = (A.generate(kit, T.Q, seed, a) for a in ('lead', 'prefix_t1')); assert cold['texts'] == r['texts'] and len(hot['texts']) == 8 and hot['cost']['sequences'] == cold['cost']['sequences'] == 64
        net = A.before.reader(kit, A.before.request(kit, T.Q, seed)); say = list(dict.fromkeys(t.strip().rstrip('.') for t in hot['texts'])); assert [dict(zip(say, net.check(say)))[t.strip().rstrip('.')] for t in hot['texts']] == hot['marks'] and hot['check']['rows'] == len(say)
        again = A.generate(kit, T.Q, seed, 'check_lead', hot['texts']); assert again['marks'] == hot['marks'] and again['digest'] == hot['digest']; assert len(A.generate(kit, T.Q, seed, 'prefix_t1_first12')['texts']) == 8
        c = A.generate(kit, T.Q, seed, 'prefix_t1_checked'); assert c['texts'] == [hot['texts'][i] for i in c['pick']]; [json.dumps(x, allow_nan=False) for x in (r, cold, hot, again, c)]
    seen = {t for s in range(6) for t in A.generate(kit, T.Q, s, 'prefix_t1')['texts']}; assert held == now(); print(name, 'at temperature 1:', sorted(seen))
    m = A.generate(kit, T.Q, 1, 'check_lead', ['', '-', 'Rome.', 'Rome', ' rome', None, '...', 'Oslo'])['marks']; assert [x is None for x in m] == [True, True, False, False, False, True, True, False] and m[2] == m[3]; assert A.generate(kit, T.Q, 1, 'check_lead', [''] * 8)['marks'] == [None] * 8
    assert 7 not in A.pick(dict(id='a'), 1, [5.] * 7 + [None]) and len(set(A.pick(dict(id='a'), 1, [None] * 8))) > 1
    with patch.object(A.core, 'generate', lambda *a: dict(texts=[''] * 8, ids=[[0]] * 8, cost={})):  # a program that does not reach the new sampler must be noticed
        try: A.drafts(kit, {}, 1, 1.); raise SystemExit('not noticed')
        except RuntimeError: pass
    assert held == now(); print(name, 'JOBS PASSED')


def clock(name):
    kit = T.make(name); run.SIZE.update(covtest=(16, 8))
    for a in ('twig', 'lead', 'prefix_t1', 'prefix_t1_checked'): r = A.clocked(kit, T.Q, 909, a, T.Q); json.dumps(r, allow_nan=False); print('  ', a, r['seconds'], r['passed']); assert a == 'twig' or r['passed']['rows'] == (64 if a != 'prefix_t1_checked' else 64 + r['check']['rows']), r
    print(name, 'CLOCK PASSED')


if __name__ == '__main__': globals()[sys.argv[2]](sys.argv[1])

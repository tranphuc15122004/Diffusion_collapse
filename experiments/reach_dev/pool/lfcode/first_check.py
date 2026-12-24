"""Development questions only. Are the eight drafts of first.py independent? Every question is run twice with the same seed; the second time the random numbers of drafts 2 to 8 are replaced (tokens, positions and first-token codes).
Draft 1 must come out the same, token by token. Also compares the counted cost with 256 (512) sequences.
usage: python -u -m experiments.reach_dev.pool.lfcode.first_check plan part"""
from unittest.mock import patch
import torch
from src import llada_sampler as llada, model_loader as ml
from experiments.reach_dev.pool.lfcode import run_first as rf, run_night as night
from experiments.reach_dev.pool.m3lf import run

PLANS = {f'{m}_swap': [(f'first_check{t}', 'dev50', night.T, [1], 'swap', None, 4), (f'first_check{t}', 'infchat', night.T, [101], 'swap', 'dev_touched', 1)] for m, t in (('llada', ''), ('dream', '_dream'))}


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    go = lambda: rf.counted(model, tok, proto, table, seen, item, seed, rf.MAIN, data, mode)
    a = go(); draw, rand = llada.sample_candidates_and_rank_stats, torch.rand; g = torch.Generator(device=model.device).manual_seed(7)

    def others(logits, **kw):
        out = draw(logits, **kw); p = out['sample_probs'][1:]; x = out['x0'].clone(); x[1:] = torch.stack([torch.multinomial(q, 1, generator=g)[:, 0] for q in p]); out['x0'] = x
        for n in ('raw', 'sample', 'rank'): out[f'chosen_{n}_probs'] = out[f'{n}_probs'].gather(-1, x[..., None])[..., 0]
        return out

    def shifted(*size, **kw):
        u = rand(*size, **kw)
        if u.dim() and len(u) == 8: u[1:] = (u[1:] + .37) % 1
        return u
    with patch.object(llada, 'sample_candidates_and_rank_stats', others), patch.object(ml, 'sample_candidates_and_rank_stats', others), patch.object(torch, 'rand', shifted): b = go()
    same = [x == y for x, y in zip(a['ids'], b['ids'])]; print(item['id'], 'draft 1 unchanged:', same[0], '| others changed:', 7 - sum(same[1:]), 'of 7 | cost', a['cost'], 'expected sequences', 8 * run.SIZE[data][1], flush=True)
    return dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], seconds=a['seconds'], same=same, cost=a['cost'], expected=8 * run.SIZE[data][1])


if __name__ == '__main__':
    import sys
    llada.sample_candidates_and_rank_stats = ml.sample_candidates_and_rank_stats = rf.lean
    night.PLANS, night.generate, torch.empty = PLANS, generate, rf.room
    night.main(*sys.argv[1:3])

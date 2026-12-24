"""Control: the same guarantee on a random open position before the first stop instead of the leftmost one. If the gain comes from freeing the start of the
answer, this control should not have it; if any extra writing before the stop is enough, it should. usage: python -u -m experiments.reach_dev.pool.m3lf.run_ctrl part parts"""
import sys
from unittest.mock import patch
import torch
from src import rac_sampler as rac
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.m3lf.policy import REFERENCE, RULES, pair_law

ETA = RULES['m3_lf']['eta']


def floor_at(t, idx, i, j, q, c, b, size):
    """Closest law to q in KL that writes open position number t with probability at least ETA x its content probability."""
    has = (i == t) | (j == t); p = q[has].sum()
    target = ETA * c[idx[t]].double().clamp(0, 1) if int(idx[t]) < b < size else torch.zeros_like(p)
    if p < target:
        q = torch.where(has, q * target / p.clamp_min(1e-300), q * (1 - target) / (1 - p))
    return q, float(p), float(target)


def rand_rule(log):
    def f(conf, e, c, w, mask, b, k, **kw):
        if k != 2 or int(mask.sum()) <= 2:
            return REFERENCE(conf, e, c, w, mask, b, k, **kw)
        idx, i, j, q, _, _ = pair_law(conf, e, c, w, mask.bool(), int(b), kw['gen_tokens_row'], kw['stop_token_ids'], **{**RULES['m3_lf'], 'eta': 0.})
        n = int((idx < b).sum()); t = int(torch.randint(max(n, 1), (1,), generator=kw['generator'], device=q.device))
        q, p, target = floor_at(t, idx, i, j, q, c, int(b), len(mask))
        s = rac._sample_from_probs(q, kw['generator'])
        log.append((round(p, 4), round(target, 4), t in (int(i[s]), int(j[s]))))
        return {'selected_idx': torch.stack((idx[i[s]], idx[j[s]]))}
    return patch.object(rac, 'evaluate_rac_subset_policy', f)


def add_arm():
    plain = run.generate

    def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
        if arm != 'm3_rand':
            return plain(model, tok, proto, table, seen, item, seed, arm, data, mode)
        log = []
        with rand_rule(log):
            return dict(plain(model, tok, proto, table, seen, item, seed, 'm3', data, mode), arm=arm, floor=log)
    run.generate, run.ARMS = generate, [*run.ARMS, 'm3_rand']


if __name__ == '__main__':
    from experiments.reach_dev.pool.m3lf import run_many
    add_arm()
    run_many.run_ref.plain = run.generate  # run_many wraps run_ref.generate around this one
    O = '--data infchat --prompt chat_template --seeds 101 202 --arms m3_rand'
    run_many.STAGES = [('m3lf', '--data newq --prompt chat_template --seeds 1 2 --arms m3_rand'), ('m3lf', O), ('m3lf', '--data newq --prompt unified_fewshot --seeds 1 2 --arms m3_rand')]
    run_many.main(*sys.argv[1:3])

"""M3 with a two-sided boundary risk and a floor on the leftmost open position. Order only: tokens are sampled as in M3.

M3 charges a stop at j for the content it hides on its right. A stop also squeezes the open positions on its left:
the head law loses about 1/d of its entropy when the nearest stop is d away (pool/wall/PREREG_WALL.md).
Left term of a pair i<j before the boundary B, stop mass e, content mass c, open positions h:
    e_i L_i + (1 - e_i) e_j L_j(without i),   L_j = sum_{h<j} c_h [1/(j-h) - 1/(B-h)]
The bracket is the extra squeeze compared with the boundary already there, so successive stops telescope.
"""
from unittest.mock import patch
import torch
from src import rac_sampler as rac

ORIGINAL = rac.evaluate_rac_subset_policy


def pair_policy(max_prob, e_row, c_row, w_row, mask, b, *, alpha, gamma, left, floor, gen_tokens_row, stop_token_ids, guard=0):
    suf = rac.compute_committed_inclusive_risk_suffix(gen_tokens_row, mask, e_row, c_row, stop_token_ids, b, risk_mode='all')
    idx = suf['m_idx']
    e, c, w = (r[idx].double().clamp(0, 1) for r in (e_row, c_row, w_row))
    vis = (idx < b).double()
    i, j, logp = rac.compute_pl_pair_log_probs(rac._build_prior_log_weights(max_prob[idx].double(), 'pl15'))
    d = suf['d_tot']
    ei, ej, w = e[i], e[j], w * vis
    u = .5 * (w[i] + (1 - ei) * w[j])
    if float(d) > 1e-8:
        s = suf['s_right']
        r = (ei * s[i] + (1 - ei) * ej * s[j]) / (1e-6 + d)
        gap = (idx[None] - idx[:, None]).double()  # gap[h, j] = j - h
        squeeze = torch.where((gap > 0) & (idx[None] < b), 1 / gap.clamp_min(1) - 1 / (b - idx[:, None]).double().clamp_min(1), 0.) * c[:, None]
        total = squeeze.sum(0)
        lr = (ei * total[i] + (1 - ei) * ej * (total[j] - squeeze[i, j])) / (1e-6 + d)
    else:
        r = lr = torch.zeros_like(u)
    score = logp + alpha * u - gamma * r - left * lr
    head = (i == 0) if int(idx[0]) < b else torch.zeros_like(i, dtype=torch.bool)
    if guard and head.any():  # the next `guard` positions may only be written together with the leftmost open one
        near = idx <= idx[0] + guard
        score = score.masked_fill(~head & (near[i] | near[j]), -torch.inf)
    q = torch.softmax(score, 0)
    p = q[head].sum()
    target = floor * c[0]
    if head.any() and p < target:  # closest distribution in KL with P(leftmost open position in the pair) = target
        q = torch.where(head, q * target / p.clamp_min(1e-300), q * (1 - target) / (1 - p))
    return idx, i, j, q


def make_policy(state, left=0., floor=0., start=2, guard=0):
    def policy(max_prob_row, e_row, c_row, w_row, mask_row, boundary_pos, k_tok, **kw):
        m = int(mask_row.sum())
        if k_tok != 2 or m <= 2:
            return ORIGINAL(max_prob_row, e_row, c_row, w_row, mask_row, boundary_pos, k_tok, **kw)
        assert kw['prior_mode'] == 'pl15' and kw['risk_mode'] == 'all' and not kw['kl_cap'] and not kw['eta_h']
        idx, i, j, q = pair_policy(max_prob_row, e_row, c_row, w_row, mask_row.bool(), int(boundary_pos),
                                   alpha=kw['alpha'], gamma=kw['gamma'], left=left, floor=floor if state['step'] >= start else 0.,
                                   gen_tokens_row=kw['gen_tokens_row'], stop_token_ids=kw['stop_token_ids'], guard=guard)
        n = rac._sample_from_probs(q, kw['generator'])
        return {'selected_idx': torch.stack((idx[i[n]], idx[j[n]]))}
    return policy


def run_m3(rollout, llada, args, **h):
    """rollout(*args, 'm3') with the extended pair policy."""
    state = {'step': 0}
    select = llada.select_stage2_positions

    def stepped(**kw):
        state['step'] = kw['step_idx']
        return select(**kw)
    with patch.object(llada, 'select_stage2_positions', stepped), \
            patch.object(rac, 'evaluate_rac_subset_policy', make_policy(state, **h)):
        return rollout(*args, 'm3')

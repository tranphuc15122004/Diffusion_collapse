"""M3's pair law with LFstart2's floor: one order rule for short answers and open-ended text (PREREG.md). Order only, tokens are sampled as in M3.

    q0(S)  proportional to  PL(S) exp(alpha U(S) - gamma R(S))        reference; M3 is PL(confidence / .15), alpha 3, gamma 18
    q      = argmin KL(q || q0)  s.t.  P(L in S) >= eta c_L           once a stop token is on the canvas; before that q = q0

L is the leftmost open position before the first stop, c_L the probability that its token is not a stop. The projection rescales the pairs that
contain L and those that do not, nothing else. So q = q0 when no stop is written yet, when q0 already writes L often enough, and when the model
wants to stop at L (c_L near 0).
"""
from unittest.mock import patch
import torch
from src import rac_sampler as rac, rcd_sampler

REFERENCE = rac.evaluate_rac_subset_policy
PRIOR = {'pl15': lambda m: m / .15, 'tlc': lambda m: m.clamp_min(1e-12).log()}  # tlc: write a position in proportion to its confidence
RULES = {'m3_lf': dict(prior='pl15', alpha=3., gamma=18., eta=.05), 'tlc_lf': dict(prior='tlc', alpha=0., gamma=18., eta=.05)}


def pair_law(conf, e, c, w, mask, b, tokens, stops, *, prior, alpha, gamma, eta):
    suf = rac.compute_committed_inclusive_risk_suffix(tokens, mask, e, c, stops, b, risk_mode='all')
    idx, s, d = suf['m_idx'], suf['s_right'], suf['d_tot']
    conf, (e, c, w) = conf[idx].double(), (x[idx].double().clamp(0, 1) for x in (e, c, w))
    w = w * (idx < b)
    i, j, logp = rac.compute_pl_pair_log_probs(PRIOR[prior](conf))
    u = .5 * (w[i] + (1 - e[i]) * w[j])
    r = (e[i] * s[i] + (1 - e[i]) * e[j] * s[j]) / (1e-6 + d) if float(d) > 1e-8 else torch.zeros_like(u)
    q = torch.softmax(logp + alpha * u - gamma * r, 0)
    has = i == 0
    p = q[has].sum()
    target = eta * c[0] if int(idx[0]) < b < len(mask) else torch.zeros_like(p)
    if p < target:
        q = torch.where(has, q * target / p.clamp_min(1e-300), q * (1 - target) / (1 - p))
    return idx, i, j, q, float(p), float(target)


def pair_rule(log, **rule):
    """Replaces rac.evaluate_rac_subset_policy; draws one pair for one row."""
    def f(conf, e, c, w, mask, b, k, **kw):
        if k != 2 or int(mask.sum()) <= 2:
            return REFERENCE(conf, e, c, w, mask, b, k, **kw)
        idx, i, j, q, p, target = pair_law(conf, e, c, w, mask.bool(), int(b), kw['gen_tokens_row'], kw['stop_token_ids'], **rule)
        n = rac._sample_from_probs(q, kw['generator'])
        log.append((round(p, 4), round(target, 4), int(i[n]) == 0))
        return {'selected_idx': torch.stack((idx[i[n]], idx[j[n]]))}
    return patch.object(rac, 'evaluate_rac_subset_policy', f)


def lfstart2(start=2, eta=.05):
    """LFstart2 as in leftloop.policy, for any canvas length: floor on the leftmost open position from step `start`, on top of CP15 + Risk18."""
    solve, calls = rcd_sampler._solve_uniform_k_batch, []

    def f(**kw):
        on = len(calls) >= start
        calls.append(1)
        a = kw['a_rows'].clone()
        if on:
            a[:, 1:] = 0
        out = solve(**dict(kw, a_rows=a, eta=eta if on else 0., floor_mode='squared' if on else 'none'))
        assert out['converged'].all() and out['floor_viol'].max() <= 1e-6
        return out
    return patch.object(rcd_sampler, '_solve_uniform_k_batch', f)

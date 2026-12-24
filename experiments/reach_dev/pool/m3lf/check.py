"""CPU checks of policy.pair_law on random canvases, no model. usage: python -m experiments.reach_dev.pool.m3lf.check"""
import torch
from src import rac_sampler as rac
from experiments.reach_dev.pool.m3plus.policy import pair_policy
from experiments.reach_dev.pool.m3lf.policy import pair_law, RULES, PRIOR

STOPS, g = (126081, 126348), torch.Generator().manual_seed(0)
R = lambda *s: torch.rand(*s, generator=g)
worst = dict(reference=0., earlier=0., floor=0., shape=0., off=0.); bind = 0
for n in range(400):
    L = [64, 128][n % 2]
    mask = R(L) < .2 + .75 * R(1); mask[torch.randperm(L, generator=g)[:4]] = True
    tokens = torch.where(mask, 126336, torch.where(R(L) < .5 * (n % 4 > 0), 126081, 11))
    e = torch.where(R(L) < .5, R(L) ** 6, 1 - R(L) ** 6); c = 1 - e; w = c * R(L); conf = .05 + .95 * R(L)
    b = rac.compute_boundary_pos(tokens, mask, STOPS)
    for name, h in RULES.items():
        idx, i, j, q, p, t = pair_law(conf, e, c, w, mask, b, tokens, STOPS, **h)
        i0 = pair_law(conf, e, c, w, mask, b, tokens, STOPS, **{**h, 'eta': 0.})[3]
        assert abs(float(q.sum()) - 1) < 1e-9 and (q > 0).all()
        has = i == 0; bind += p < t
        worst['floor'] = max(worst['floor'], abs(float(q[has].sum()) - max(p, t)))
        worst['off'] = max(worst['off'], float((q - i0).abs().max()) if not (idx[0] < b < L) else 0.)
        for part in (has, ~has):  # the reference is unchanged inside both groups
            worst['shape'] = max(worst['shape'], float((q[part] / q[part].sum() - i0[part] / i0[part].sum()).abs().max()))
        if name == 'm3_lf':
            ref = rac.evaluate_rac_subset_policy(conf, e, c, w, mask, b, 2, prior_mode='pl15', alpha=3., gamma=18., gen_tokens_row=tokens, stop_token_ids=STOPS, risk_mode='all', prepare_only=True)
            _, _, lp = rac.compute_pl_pair_log_probs(PRIOR['pl15'](conf[idx].double()))
            worst['reference'] = max(worst['reference'], abs(float((i0 * (i0.log() - lp)).sum()) - ref['policy_kl_vs_q0']), abs(1 / float((i0 * i0).sum()) - ref['ess']) / ref['ess'])
            old = pair_policy(conf, e, c, w, mask, b, alpha=3., gamma=18., left=0., floor=.05 if b < L else 0., gen_tokens_row=tokens, stop_token_ids=STOPS)[3]
            worst['earlier'] = max(worst['earlier'], float((old - q).abs().max()))
print('largest differences', {k: f'{v:.1e}' for k, v in worst.items()}, '| floor active in', bind, 'of', 800)
assert max(worst.values()) < 1e-9
conf = torch.tensor([.9, .2, .5, .7]); m = torch.ones(4, dtype=torch.bool)  # tlc prior = TLC's own selector
i, j, lp = rac.compute_pl_pair_log_probs(PRIOR['tlc'](conf.double())); f = torch.zeros(4, 4)
for _ in range(40000):
    a, b = sorted(rac.select_tlc_faithful(conf, m, 2, t_pos=1., generator=g).tolist()); f[a, b] += 1 / 40000
print('tlc pair law against its sampler, largest gap', f'{float((f[i, j] - lp.exp()).abs().max()):.4f}'); assert (f[i, j] - lp.exp()).abs().max() < .01

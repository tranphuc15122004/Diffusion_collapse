"""First-token sampler for LFstart2. Order is untouched; only how position 0 is drawn changes.
    law of draw d:   q_d(v)^a * P(yes | question, v) when `verdict` is given, else q_d(v)
    draws:           independent, or stratified: u_d = (U + perm(d)) / 8 through the inverse CDF of draw d's own law
u_d is uniform for every d, so stratifying never changes the law of a single draw, only how the eight draws are spread.
"""
import torch

MASK = 126336


def make_head(original, seen, generator, strat=False, power=1., verdict=None):
    state = {}

    def f(logits, **kw):
        out = original(logits, **kw)
        masked = seen['x'][:, -logits.shape[1]:] == MASK
        if strat and 'u' not in state:  # fixed for the whole run, so it does not depend on when a draw commits its head
            n, r = logits.shape[0], dict(generator=generator, device=logits.device, dtype=torch.float64)
            state['u'] = (torch.rand(1, **r) + torch.rand(n, **r).argsort()) / n
        rows = torch.where(masked[:, 0])[0].tolist()
        if not rows:
            return out
        x0 = out['x0'].clone()
        for k in rows:
            q = out['sample_probs'][k, 0].double()
            v = torch.where(q > 0)[0]
            w = q[v] ** power
            if verdict is not None:
                w = w * torch.tensor(verdict(v.tolist()), dtype=w.dtype, device=w.device)
            if strat:
                cdf = w.cumsum(0)
                pick = torch.searchsorted(cdf, state['u'][k] * cdf[-1], right=True).clamp_max(len(v) - 1)
            else:
                pick = torch.multinomial(w / w.sum(), 1, generator=generator)[0]
            x0[k, 0] = v[pick]
        out['x0'] = x0
        for name in ('raw', 'sample', 'rank'):
            out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
        return out
    return f


if __name__ == '__main__':  # self-check: per-draw law kept, coverage up, committed heads and other positions untouched
    P = torch.rand(8, 40, generator=torch.Generator().manual_seed(1)) ** 4
    P[P < .05] = 0
    P /= P.sum(-1, keepdim=True)
    yes = dict(enumerate(torch.rand(40, generator=torch.Generator().manual_seed(2)).tolist()))
    probs = torch.stack((P, P.roll(1, -1)), 1)
    x = torch.full((8, 2), MASK)
    x[7, 0] = 3
    host = lambda logits, **kw: dict(x0=torch.full((8, 2), 5), **{f'{n}_probs': probs for n in ('raw', 'sample', 'rank')})
    for a, ver in ((1., None), (.5, lambda t: [yes[i] for i in t])):
        law = P.double() ** a * (P > 0)
        if ver:
            law = law * torch.tensor([yes[i] for i in range(40)])
        law /= law.sum(-1, keepdim=True)
        spread = {}
        for strat in (False, True):
            g, n, c, d = torch.Generator().manual_seed(3), 20000, torch.zeros(8, 40), 0
            for _ in range(n):
                y = make_head(host, {'x': x}, g, strat, a, ver)(torch.zeros(8, 2, 40))['x0']
                assert (y[:, 1] == 5).all() and y[7, 0] == 5
                c[range(7), y[:7, 0]] += 1
                d += len(set(y[:7, 0].tolist()))
            err = (c[:7] / n - law[:7]).abs().max().item()
            assert err < .02, err
            spread[strat] = d / n
        assert spread[True] > spread[False]
        print('power', a, 'verdict', bool(ver), 'max law error', round(err, 4), 'distinct', spread)

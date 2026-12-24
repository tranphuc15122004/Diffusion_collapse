"""LFstart2 with an opening. K = 8 drafts start from the same empty canvas; the opening writes the leftmost open position until a draft's text is its own, then LFstart2 runs unchanged.

    where      L, the leftmost open position. It is always in the pair during the opening; the other position is still chosen by LFstart2.
    law at L   content tokens: the 8 likeliest of the model's own nucleus (temperature 1, top-p .95), weight p(v)^.5 * P(yes | question, text so far, v)^4.
               stop tokens: keep the probability they have in the reference sampler (temperature .6, top-p .95), so the opening never changes when a text ends.
    spread     draft k carries u_k = (U + perm(k)) / K and takes the inverse CDF of its own law at u_k. The place of u_k inside the chosen interval is its code for
               the next token. u_k is uniform for every k, so one draft on its own follows the law above; the drafts are only spread evenly over it.
    until      the text so far has probability at most 1 / K. The u_k are 1 / K apart, so no other draft can then have the same text.
"""
from contextlib import ExitStack
from unittest.mock import patch
import torch
from src import llada_sampler as llada, rcd_sampler
from experiments.reach_dev.pool.m3lf.policy import lfstart2

MASK, STOPS, K = 126336, (126081, 126348), 8
ARMS = {'open': {}, 'open_once': dict(once=True), 'open_nocheck': dict(check=0), 'open_indep': dict(spread=False), 'open_b3': dict(check=3),
        'open_det': dict(host='det')}  # ablations: one split only, no check, independent codes, weaker check, confidence order instead of LFstart2 after the opening


class Opening:
    def __init__(self, seen, generator, judge, prior=.5, check=4, spread=True, once=False, host='lfstart2'):
        self.host = host
        self.seen, self.g, self.judge, self.prior, self.check, self.spread, self.once = seen, generator, judge, prior, check, spread, once
        self.on, self.last, self.mass, self.u, self.log = [True] * K, [None] * K, [1.] * K, None, [[] for _ in range(K)]

    def law(self, q, p, prefix):
        """q: reference law, p: the model's own law. Returns tokens, probabilities, number of content tokens on offer."""
        stop = torch.isin(torch.arange(len(q), device=q.device), torch.tensor(STOPS, device=q.device))
        s = q.double() * stop
        if s.sum() >= q.double().sum() * (1 - 1e-9):
            v = torch.where(s > 0)[0]
            return v, s[v] / s.sum(), 0
        o = p.double().argsort(descending=True)
        inside = p.double()[o].cumsum(0) - p.double()[o] < .95 * p.double().sum()
        v = o[inside & ~stop[o] & (p[o] > 0)][:K]
        if not len(v):  # every likely token is a stop, but the reference may still go on
            v = torch.where((q > 0) & ~stop)[0]
        w = p[v].double() ** self.prior
        if len(v) > 1 and self.check:
            w = w * torch.tensor(self.judge(prefix, v.tolist()), dtype=w.dtype, device=w.device) ** self.check
        v, i = v.sort()
        t = torch.where(s > 0)[0]
        rest = 1 - s.sum() / q.double().sum()
        return torch.cat((v, t)), torch.cat((w[i] / w.sum() * rest, s[t] / q.double().sum())), len(v)

    def settle(self, canvas):
        """A code moves on only when the token it proposed was written."""
        for k, z in enumerate(self.last):
            if z is None or canvas[k][z['pos']] == MASK:
                continue
            assert canvas[k][z['pos']] == z['token']
            self.u[k] = min(max((self.u[k] - z['lo']) / z['p'], 0.), 1 - 2 ** -53)
            self.mass[k] *= z['p']
            self.log[k].append((z['pos'], z['token'], z['n'], round(z['p'], 4)))
            if self.mass[k] <= (1 + 1e-6) / K or z['token'] in STOPS or self.once and z['n'] > 1:
                self.on[k] = False

    def tokens(self, original):
        def f(logits, **kw):
            out, n = original(logits, **kw), logits.shape[1]
            canvas = self.seen['x'][:, -n:].tolist()
            if self.u is None:
                r = dict(generator=self.g, device=logits.device, dtype=torch.float64)
                self.u = ((torch.rand(1, **r) + torch.rand(K, **r).argsort()) / K if self.spread else torch.rand(K, **r)).tolist()
            self.settle(canvas)
            self.last, x0 = [None] * K, out['x0'].clone()
            for k, row in enumerate(canvas):
                if not self.on[k]:
                    continue
                pos = row.index(MASK) if MASK in row else n
                if pos == n or any(t in STOPS for t in row[:pos]):  # the text is finished
                    self.on[k] = False
                    continue
                v, w, offered = self.law(out['sample_probs'][k, pos], out['raw_probs'][k, pos], row[:pos])
                cdf = w.cumsum(0)
                i = int(torch.searchsorted(cdf, self.u[k] * cdf[-1], right=True).clamp_max(len(v) - 1))
                x0[k, pos] = v[i]
                self.last[k] = dict(pos=pos, token=int(v[i]), lo=float((cdf[i] - w[i]) / cdf[-1]), p=float(w[i] / cdf[-1]), n=offered)
            out['x0'] = x0
            for name in ('raw', 'sample', 'rank'):
                out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
            return out
        return f

    def order(self, solve):
        def f(**kw):
            det = self.host == 'det'
            u = kw['m_rows'] * 1e5 if det else kw['u_rows'].clone()  # det: the two most confident positions
            u[torch.tensor(self.on, device=u.device), 0] += 1e6 if det else 32.  # column 0 is the leftmost open position
            return solve(**dict(kw, u_rows=u, **(dict(eta=0., floor_mode='none') if det else {})))
        return f

    def __enter__(self):
        self.ctx = ExitStack()
        self.ctx.enter_context(patch.object(llada, 'sample_candidates_and_rank_stats', self.tokens(llada.sample_candidates_and_rank_stats)))
        self.ctx.enter_context(patch.object(rcd_sampler, '_solve_uniform_k_batch', self.order(rcd_sampler._solve_uniform_k_batch)))
        self.ctx.enter_context(lfstart2())
        return self

    def __exit__(self, *e):
        return self.ctx.__exit__(*e)

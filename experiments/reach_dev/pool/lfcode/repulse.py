"""Self-Repulsion (Helcig and Jaggi, arXiv 2609.39560, Algorithm 1), the baseline whose drafts look at each other. Written from the paper for the comparison with `budget`.

    penalty   at an open position a token loses g x (number of other drafts that hold it at this position), g = strength / (K - 1). It is taken from the logits, before the temperature.
    turns     within a step the drafts write one after the other, so a draft also sees what the earlier ones wrote in this same step.
    window    the penalty is on during the first three quarters of the steps of a block, as published.
    order     'own'   the authors' decoder: positions are ranked by the unpenalised probability (temperature 1) of the token just drawn, so a draft that is pushed off a token may write there later.
              'host'  another method chooses the positions, here LFstart2. It never looks at the drawn tokens, so its positions are known before the tokens are drawn and the turns stay exact.
    exempt    stop tokens are not counted (the paper's Appendix D.9 has both versions; counting them is the published default).

Our tables use temperature .6, as the paper does, and top-p .95 for every method, which the paper does not; here it is applied after the penalty.
`off` counts tokens on the canvas that differ from what this class expected after the step before. It must stay 0: otherwise the turns were not the real ones.
"""
from contextlib import ExitStack
from unittest.mock import patch
import torch
from src import llada_sampler as llada, model_loader as ml
from experiments.reach_dev.pool.lfcode import opening

SCOPE = .75


class Repulsion:
    def __init__(self, seen, generator, strength=64., exempt=False, order='own', steps=32, block=None, count=None):
        self.seen, self.rng, self.strength, self.exempt, self.order, self.steps, self.block, self.count = seen, generator, strength, exempt, order, steps, block, count
        self.step, self.canvas, self.off, self.moved, self.drawn = 0, None, 0, 0, 0  # moved: draws under a penalty that gave another token than the plain draw; drawn: all draws under a penalty

    def redraw(self, k, places):
        """New draw for draft k where other drafts hold a token. Elsewhere the penalty is zero and the plain draw already follows the right law."""
        if not self.on or not len(places):
            return
        others = torch.cat((self.canvas[:k], self.canvas[k + 1:]))[:, places].T  # places x (K - 1)
        held = others != opening.MASK
        if self.exempt:
            held &= ~torch.isin(others, others.new_tensor(opening.STOPS))
        some = held.any(1)
        if not some.any():
            return
        j, z = places[some], self.logits[k, places[some]].float()
        z = z - self.strength / (len(self.canvas) - 1) * torch.zeros_like(z).scatter_add_(1, others[some], held[some].to(z.dtype))
        q, _ = llada.compute_rank_distribution_probs(z, temperature=self.heat['temperature'], top_p=self.heat['top_p'])
        if not self.strength:  # check only: a new draw would follow the plain law, so the plain draw is kept and the drafts must be those of the host
            assert torch.allclose(q, self.plain[k, j], atol=1e-5); self.drawn += len(j); return
        new = torch.multinomial(q, 1, generator=self.rng)[:, 0]
        self.moved += int((new != self.x0[k, j]).sum()); self.drawn += len(j)
        self.x0[k, j] = new

    def tokens(self, original):
        def f(logits, **kw):
            out, n = original(logits, **kw), logits.shape[1]
            now = self.seen['x'][:, -n:]
            self.off += 0 if self.canvas is None else int((now != self.canvas).sum())
            self.canvas, self.logits, self.x0, self.plain, self.heat = now.clone(), logits, out['x0'], out['sample_probs'], kw
            size = self.block or n; span = self.steps * size // n; part, inner = divmod(self.step, span)
            self.on = inner < int(SCOPE * span); self.step += 1
            if self.order == 'own':
                lo, hi = part * size, (part + 1) * size
                m = self.count(self.step - 1, self.canvas) if self.count else size // span
                for k in range(len(now)):
                    free = self.canvas[k, lo:hi] == opening.MASK
                    self.redraw(k, torch.where(free)[0] + lo)
                    sure = out['rank_probs'][k, lo:hi].gather(-1, self.x0[k, lo:hi, None])[:, 0].masked_fill(~free, -torch.inf)
                    take = (torch.where(free)[0] if m >= int(free.sum()) else sure.topk(m).indices) + lo
                    self.canvas[k, take] = self.x0[k, take]
                for name in ('raw', 'sample', 'rank'):
                    out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, self.x0[..., None])[..., 0]
            return out
        return f

    def places(self, original):
        def f(**kw):
            r = original(**kw)
            for k, i in enumerate(r['selected_idx']):
                self.redraw(k, i)
                self.canvas[k, i] = self.x0[k, i]  # x0 is the tensor the host writes from
            return r
        return f

    def __enter__(self):
        self.ctx = ExitStack()
        for m in (llada, ml):
            self.ctx.enter_context(patch.object(m, 'sample_candidates_and_rank_stats', self.tokens(m.sample_candidates_and_rank_stats)))
            if self.order == 'host':
                self.ctx.enter_context(patch.object(m, 'select_rcd_positions_batch', self.places(m.select_rcd_positions_batch)))
        return self

    def __exit__(self, *e):
        self.logits = self.x0 = self.plain = None
        return self.ctx.__exit__(*e)


def dream_count(steps, eps=1e-3):
    """how many positions Dream's own schedule writes at a step (model_loader._generate_dream_custom_batch)"""
    def f(step, canvas):
        t = torch.linspace(1., eps, steps + 1, device=canvas.device); m = (canvas == opening.MASK).sum() / len(canvas)
        return int(m * (1. - t[step + 1] / t[step])) if step < steps - 1 else int(m)
    return f


if __name__ == '__main__':  # one position, equal logits, temperature near zero: the turns must give the counts that maximise sum c l - g sum c (c - 1) / 2 (Proposition 2 of the paper)
    import itertools
    opening.MASK, opening.STOPS, K, V = 9, (8,), 6, 10
    for seed in range(40):
        g = torch.Generator().manual_seed(seed); l = torch.randn(4, generator=g) * 3; full = torch.full((K, 1, V), -torch.inf); full[:, 0, :4] = l
        strength = float(torch.rand(1, generator=g) * 12); seen = {'x': torch.full((K, 1), 9)}
        plain = lambda z, **kw: dict(x0=z.argmax(-1), **{f'{n}_probs': z.softmax(-1) for n in ('raw', 'sample', 'rank')})
        r = Repulsion(seen, g, strength, steps=4, count=lambda s, c: 1); out = r.tokens(plain)(full, temperature=1e-4, top_p=1.)
        got = torch.bincount(out['x0'][:, 0], minlength=4)[:4].tolist(); gate = strength / (K - 1); value = lambda c: sum(a * b for a, b in zip(c, l.tolist())) - gate * sum(a * (a - 1) / 2 for a in c)
        best = max(value(c) for c in itertools.product(range(K + 1), repeat=4) if sum(c) == K)
        assert abs(value(got) - best) < 1e-4, (seed, got, value(got), best)
        assert torch.equal(r.canvas, out['x0'])
    seen = {'x': torch.tensor([[8, 9], [9, 9], [9, 9]])}; z = torch.zeros(3, 2, V); z[..., 8] = 5; z[..., 9] = -torch.inf  # a stop token held by draft 0 is not counted when exempt
    for exempt, want in ((True, 8), (False, None)):
        r = Repulsion(seen, torch.Generator().manual_seed(0), 700., exempt, steps=4, count=lambda s, c: 1); x = r.tokens(plain)(z.clone(), temperature=1e-4, top_p=1.)['x0']
        assert (x[1, 0] == 8) if exempt else (x[1, 0] != 8)
    print('turns ok')

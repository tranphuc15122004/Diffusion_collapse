"""LFstart2 with a split opening. Order: LFstart2, except that the leftmost open position is always in the pair until the first real choice of words is written.

    opening   L = leftmost open position. While the nucleus of L holds one content token there is nothing to choose: write it and move on.
    fork      first L whose nucleus holds two or more content tokens. The token is drawn from q(v)^power * P(yes | question, text so far, v) over the content
              tokens; the probability of a stop token stays q(stop). Then the opening ends and LFstart2 takes over.
    codes     draw k carries u_k = (U + perm(k)) / 8, uniform for every k. A left-to-right token is the inverse CDF of the draw's own law at u_k, and the
              position of u_k inside the chosen interval is its code for the next one. So each draw keeps its law, and draws with the same text so far are
              spread over the next choice. Everything that is not the leftmost open position is drawn independently, as before.
power 1 without a check leaves every token law of LFstart2 as it is (arm `codes` does that and also keeps LFstart2's order).
"""
from contextlib import ExitStack
from unittest.mock import patch
import torch
from src import llada_sampler as llada, rcd_sampler
from experiments.reach_dev.pool.m3lf.policy import lfstart2

MASK, STOPS = 126336, (126081, 126348)
ARMS = {  # opening, power, check, codes after the fork
    'split': (True, .5, True, True), 'split_one': (True, .5, True, False), 'split_nocheck': (True, .5, False, True), 'split_law': (True, 1., False, True), 'codes': (False, 1., False, True)}


class Split:
    def __init__(self, seen, generator, check=None, opening=True, power=.5, codes=True, rows=8):
        self.seen, self.g, self.check, self.power, self.codes = seen, generator, check, power, codes
        self.opening, self.last, self.bits, self.u = [opening] * rows, [None] * rows, [0.] * rows, None
        self.forks = [None] * rows  # (step, position, token, content tokens offered), for the log
        self.step = 0

    def settle(self, canvas):
        """The code moves on only when the token it proposed was written."""
        for k, last in enumerate(self.last):
            if last is None or canvas[k][last['pos']] == MASK:
                continue
            assert canvas[k][last['pos']] == last['token']
            self.u[k] = min(max((self.u[k] - last['lo']) / last['p'], 0.), 1 - 2 ** -53)
            self.bits[k] -= torch.log2(torch.tensor(last['p'])).item()
            if last['fork']:
                self.forks[k] = (self.step, last['pos'], last['token'], last['fork'])
            if last['fork'] or last['token'] in STOPS:
                self.opening[k] = False

    def law(self, q, prefix, opening):
        v = torch.where(q > 0)[0]
        w = q[v].double()
        w, content = w / w.sum(), ~torch.isin(v, torch.tensor(STOPS, device=v.device))
        n = int(content.sum())
        if not opening or n < 2:
            return v, w, 0
        c = w[content] ** self.power
        if self.check is not None:
            c = c * torch.tensor(self.check(prefix, v[content].tolist()), dtype=c.dtype, device=c.device)
        w[content] = c / c.sum() * w[content].sum()
        return v, w, n

    def sampler(self, original):
        def f(logits, **kw):
            out, n = original(logits, **kw), logits.shape[1]
            canvas = self.seen['x'][:, -n:].tolist()
            if self.u is None:
                r = dict(generator=self.g, device=logits.device, dtype=torch.float64)
                m = len(canvas)
                self.u = ((torch.rand(1, **r) + torch.rand(m, **r).argsort()) / m).tolist()
            self.settle(canvas)
            self.last, x0 = [None] * len(canvas), out['x0'].clone()
            for k, row in enumerate(canvas):
                pos = row.index(MASK) if MASK in row else n
                if pos == n or any(t in STOPS for t in row[:pos]):  # nothing open before the first stop
                    self.opening[k] = False
                    continue
                if not self.opening[k] and (not self.codes or self.bits[k] > 36):  # float64 has 52 bits; after 36 the draws go on independently
                    continue
                v, w, fork = self.law(out['sample_probs'][k, pos], row[:pos], self.opening[k])
                cdf = w.cumsum(0)
                i = int(torch.searchsorted(cdf, self.u[k] * cdf[-1], right=True).clamp_max(len(v) - 1))
                x0[k, pos] = v[i]
                self.last[k] = dict(pos=pos, token=int(v[i]), lo=float((cdf[i] - w[i]) / cdf[-1]), p=float(w[i] / cdf[-1]), fork=fork)
            out['x0'] = x0
            for name in ('raw', 'sample', 'rank'):
                out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
            return out
        return f

    def order(self, solve):
        def f(**kw):
            u = kw['u_rows'].clone()
            on = torch.tensor(self.opening, device=u.device)
            u[on, 0] += 32.  # column 0 is the leftmost open position
            self.step += 1
            return solve(**dict(kw, u_rows=u))
        return f

    def __enter__(self):
        self.ctx = ExitStack()
        self.ctx.enter_context(patch.object(llada, 'sample_candidates_and_rank_stats', self.sampler(llada.sample_candidates_and_rank_stats)))
        self.ctx.enter_context(patch.object(rcd_sampler, '_solve_uniform_k_batch', self.order(rcd_sampler._solve_uniform_k_batch)))
        self.ctx.enter_context(lfstart2())
        return self

    def __exit__(self, *e):
        return self.ctx.__exit__(*e)


class Check:
    """P(yes) of m3plus.verdict with the text so far in front of the candidate token. Rows are counted: they are the only extra cost."""

    def __init__(self, model, tok, question, seen):
        from experiments.reach_dev.pool.m3plus.verdict import Verdict
        self.make, self.by_prefix, self.rows = lambda: Verdict(model, tok, question, seen), {}, 0

    def __call__(self, prefix, tokens):
        v = self.by_prefix.get(tuple(prefix))
        if v is None:
            v = self.by_prefix[tuple(prefix)] = self.make()
            v.pre = v.pre + list(prefix)
        before = v.rows
        p = v(tokens)
        self.rows += v.rows - before
        return p


if __name__ == '__main__':  # self-check on a small language: three positions, a law per prefix, writes left to right or skipped at random
    import collections, itertools, random
    V, EOS = 6, 5
    STOPS, MASK = (EOS,), 9  # noqa: the module's names are read at call time
    R = random.Random(0)
    def table(prefix, seed=R.random()):
        r = random.Random(repr(prefix) + str(seed))
        w = [r.random() ** 3 for _ in range(V)]
        if prefix == ():
            w = [0, 0, 1, 0, 0, 0]  # forced first token
        elif prefix == (2,):
            w[EOS] = .3 * sum(w[:EOS]); w[0] = 0
        return [x / sum(w) for x in w]
    yes = lambda prefix, tokens: [.2 + .15 * t for t in tokens]
    def target(power, check, opening):  # exact law of a full text for one draw
        law = {}
        def go(prefix, p, on):
            if len(prefix) == 3 or EOS in prefix:
                law[prefix] = law.get(prefix, 0) + p; return
            q = table(prefix)
            c = [t for t in range(V) if q[t] > 0 and t != EOS]
            fork = on and len(c) > 1
            if fork:
                w = {t: q[t] ** power * (yes(prefix, [t])[0] if check else 1) for t in c}
                s, m = sum(w.values()), sum(q[t] for t in c)
                q = [w[t] / s * m if t in w else q[t] for t in range(V)]
            for t in range(V):
                if q[t] > 0:
                    go(prefix + (t,), p * q[t], on and not fork)
        go((), 1., opening)
        return law
    for name, (opening, power, check, codes) in ARMS.items():
        want, got, distinct, N, g = target(power, check, opening), collections.Counter(), 0, 4000, torch.Generator().manual_seed(1)
        for _ in range(N):
            x = torch.full((8, 3), MASK)
            s = Split({'x': x}, g, yes if check else None, opening, power, codes)
            def host(logits, **kw):
                p = torch.zeros(8, 3, V)
                for k, row in enumerate(x.tolist()):
                    j = row.index(MASK) if MASK in row else 0
                    p[k, j] = torch.tensor(table(tuple(row[:j]) if MASK in row else ()))
                    p[k, [i for i in range(3) if i != j]] = 1 / V
                x0 = torch.multinomial(p.view(-1, V), 1, generator=g).view(8, 3)
                return dict(x0=x0, raw_probs=p, sample_probs=p, rank_probs=p)
            f = s.sampler(host)
            while (x == MASK).any():
                x0 = f(torch.zeros(8, 3, V))['x0']
                for k, row in enumerate(x.tolist()):
                    if MASK in row and (s.opening[k] or R.random() < .6):  # later writes may skip a turn, as LFstart2 does
                        j = row.index(MASK); x[k, j] = x0[k, j]
                        if x0[k, j] == EOS: x[k, j:] = EOS
            texts = [tuple(r[:r.index(EOS) + 1] if EOS in r else r) for r in x.tolist()]
            got.update(texts); distinct += len(set(texts))
        err = max(abs(got[t] / (8 * N) - p) for t, p in want.items())
        assert not set(got) - set(want) and err < .012, (name, err)
        q = list(want.values())
        print(f'{name:14s} largest error of one draw\'s law {err:.4f}; distinct texts of 8: {distinct / N:.2f}, independent draws {sum(1 - (1 - p) ** 8 for p in q):.2f}')

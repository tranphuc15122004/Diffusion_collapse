"""LFstart2 whose first undecided token is written first. The eight drafts are independent: each has its own random number and none reads another.

    first     the leftmost open position is in the pair from the first step on, until one token is written where the model still has a choice (two or more content tokens in its nucleus). Then LFstart2 runs unchanged.
    law       this one token: the 8 likeliest content tokens of the model's own nucleus (temperature 1, top-p .95), weight p(v)^(1 / heat); with `ask` also times (the model's own odds that the answer is right)^power.
              No check when fewer than half of the options complete to an answer that ends: an unfinished text cannot be judged, and its Yes is noise that would pull all drafts to one opening. The heat is then `bare`.
              A stop token keeps the probability it has in the reference sampler. All other tokens: temperature .6, top-p .95, as in every baseline.
    lead      until the text ends, its first `lead` cells are written one by one from the left, and the other cell of the pair is taken from behind them. This is an order only: no token's law changes, and a cell is chosen
              without looking at the token drawn for it. Without it a stop is often written two cells after the first token long before the token in between, and the answer is cut (Dream: 'Trinidad', 'Ig').
    ask       an option is completed by two greedy passes on 16 masks, then the model is asked if the completed answer is correct (budget.Look). That is 24 sequences for a question, as many as three steps of eight drafts. The
              numbers depend on the question alone, so they are the same for every draft. The runner takes three steps (six cells) off the decoder for them, so 256 (512) sequences go through the model for a question, as in
              every baseline. The options are asked two at a time to save memory, so the model is called more often than 32 (64) times. Once 24 sequences are spent, nothing more is asked.
"""
import torch
from experiments.reach_dev.pool.lfcode import opening

PASSES = 3  # decoding steps that pay for the check
EACH = 3  # sequences for one option: two completion passes and one question
SHOWN = 12  # budget.Look shows the first 12 tokens of a completion to the check; a completion that long has not ended


class First(opening.Opening):
    def __init__(self, seen, generator, heat=None, ask=None, power=1., lead=0, ends=True, bare=None, host='lfstart2'):
        super().__init__(seen, generator, None, spread=False, once=True, host=host)
        self.heat, self.ask, self.power, self.lead, self.ends, self.bare, self.n, self.known = heat, ask, power, lead, ends, bare or heat, 0, {}

    def tokens(self, original):
        draw = super().tokens(original) if self.heat else original  # no heat: every token keeps the reference law, only the order changes

        def f(logits, **kw):
            self.n = logits.shape[1]
            return draw(logits, **kw)
        return f

    def order(self, solve):
        if not self.lead:
            return super().order(solve)

        def f(**kw):
            det = self.host == 'det'
            u = kw['m_rows'] * 1e5 if det else kw['u_rows'].clone()
            far = 1e6 if det else 32.
            for k, row in enumerate(self.seen['x'][:, -self.n:].tolist()):
                free = [i for i, t in enumerate(row) if t == opening.MASK]
                if free and free[0] < self.lead and not any(t in opening.STOPS for t in row[:free[0]]):  # the answer has not ended inside its first cells
                    u[k, 0] += far
                    u[k, 1:sum(i < self.lead for i in free)] -= far
            return solve(**dict(kw, u_rows=u, **(dict(eta=0., floor_mode='none') if det else {})))
        return f

    def odds(self, prefix, v):
        known = self.known.setdefault(tuple(prefix), {})
        new = [t for t in v if t not in known]
        if self.ask.rows + EACH * len(new) > EACH * opening.K:  # only what was paid for: eight options
            return None
        for i in range(0, len(new), 2):  # two options at a time, only to save memory: the numbers do not depend on it
            known.update(zip(new[i:i + 2], self.ask(prefix, new[i:i + 2])))
        if self.ends and 2 * sum(len(self.ask.fills[tuple(prefix), t]) < SHOWN for t in v) < len(v):  # an open-ended request: most completions do not end, so there is no finished answer to judge
            return None
        y = torch.tensor([known[t] for t in v], dtype=torch.float64).clamp(1e-3, 1 - 1e-3)
        return y / (1 - y)

    def law(self, q, p, prefix):
        stop = torch.isin(torch.arange(len(q), device=q.device), torch.tensor(opening.STOPS, device=q.device))
        s = q.double() * stop / q.double().sum()
        if s.sum() >= 1 - 1e-9:
            v = torch.where(s > 0)[0]
            return v, s[v] / s.sum(), 0
        p = p.double() / p.double().sum()
        o = p.argsort(descending=True)[:512]
        v = o[(p[o].cumsum(0) - p[o] < .95) & ~stop[o] & (p[o] > 0)][:opening.K]
        if not len(v):  # every likely token is a stop, but the reference may still go on
            v = torch.where((q > 0) & ~stop)[0]
        v = v.sort()[0]
        odds = self.odds(prefix, v.tolist()) if len(v) > 1 and self.ask else None
        w = p[v].clamp_min(1e-12) ** (1 / (self.heat if odds is not None or not self.ask else self.bare))
        if odds is not None:
            w = w * odds.to(w) ** self.power
        t = torch.where(s > 0)[0]
        return torch.cat((v, t)), torch.cat((w / w.sum() * (1 - s.sum()), s[t])), len(v)

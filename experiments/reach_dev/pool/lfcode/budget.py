"""LFstart2 with an opening, second version: the eight drafts are a budget that is divided along the text. Everything not named here is opening.py (first version).

    where     L, the leftmost open position, is in the pair during the opening.
    options   content tokens at L: the 8 likeliest of the model's own nucleus (temperature 1, top-p .95).
    score     an option is completed by two greedy passes on 16 masks. Its score is a fixed weighted sum of three numbers the model gives:
              log p(option), the log-odds of its Yes to the text so far with the option, the log-odds of its Yes to the completed answer.
    divide    a text so far that holds n drafts gives one draft to every option whose score is within GAP of the best (best first) and all the others to the best option.
              Stop tokens keep the probability they have in the reference sampler; the drafts are divided over the rest.
    until     a draft is alone, or its text has ended. Then LFstart2 goes on unchanged.

Only differences to the best option count, so the rule needs no level that is right for questions with known answers and wrong for open-ended prompts.
The division is written as a law (share of option i = its drafts / n) and drawn with the evenly spread codes of opening.py, so exactly the planned number of drafts takes each option.
"""
import math
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.lfcode.opening import Opening

GAP, LENGTH, PASSES = 1.2, 16, 2
WEIGHTS = dict(p=.4, token=.35, whole=.22)  # budget_weights.json: fitted once on development questions (fit_budget.py), then fixed for both models


def logit(x):
    x = min(max(float(x), 1e-4), 1 - 1e-4)
    return math.log(x / (1 - x))


def divide(z, n, rest, gap=GAP):
    """shares of the options with scores z when n drafts hold this text and content tokens have probability rest"""
    o = sorted(range(len(z)), key=lambda i: -z[i])
    m = min(sum(z[i] >= z[o[0]] - gap for i in o), max(1, math.floor(n * rest + 1e-6)))
    w = [0.] * len(z)
    for i in o[1:m]:
        w[i] = 1 / n
    w[o[0]] = rest - (m - 1) / n
    return w


class Budget(Opening):
    def __init__(self, seen, generator, judge, look=None, gap=GAP, weights=None, **kw):
        super().__init__(seen, generator, judge, **kw)
        self.look, self.gap, self.weights, self.known = look, gap, weights or WEIGHTS, {}

    def scores(self, prefix, v, p):
        known = self.known.setdefault(tuple(prefix), {})
        new = [t for t in v if t not in known]
        if new:
            yes = self.judge(prefix, new)
            whole = self.look(prefix, new) if self.look and self.weights.get('whole') else [.5] * len(new)
            known.update({t: (a, b) for t, a, b in zip(new, yes, whole)})
        w = self.weights
        return [w['p'] * math.log(max(q, 1e-9)) + w['token'] * logit(known[t][0]) + w['whole'] * logit(known[t][1]) for t, q in zip(v, p)]

    def law(self, q, p, prefix, n=opening.K):
        stop = torch.isin(torch.arange(len(q), device=q.device), torch.tensor(opening.STOPS, device=q.device))
        s = q.double() * stop / q.double().sum()
        if s.sum() >= 1 - 1e-9:
            v = torch.where(s > 0)[0]
            return v, s[v] / s.sum(), 0
        p = p.double() / p.double().sum()
        o = p.argsort(descending=True)[:512]
        inside = p[o].cumsum(0) - p[o] < .95
        v = o[inside & ~stop[o] & (p[o] > 0)][:opening.K]
        if not len(v):  # every likely token is a stop, but the reference may still go on
            v = torch.where((q > 0) & ~stop)[0]
        v = v.sort()[0]
        rest = float(1 - s.sum())
        w = divide(self.scores(prefix, v.tolist(), p[v].tolist()), n, rest, self.gap) if len(v) > 1 else [rest]
        t = torch.where(s > 0)[0]
        w = torch.tensor(w, dtype=torch.float64, device=q.device)
        keep = w > 1e-12
        return torch.cat((v[keep], t)), torch.cat((w[keep], s[t])), len(v)

    def tokens(self, original):
        """as in opening.py, but the law of a draft depends on how many drafts its text holds"""
        def f(logits, **kw):
            out, n = original(logits, **kw), logits.shape[1]
            canvas = self.seen['x'][:, -n:].tolist()
            if self.u is None:
                r = dict(generator=self.g, device=logits.device, dtype=torch.float64)
                self.u = ((torch.rand(1, **r) + torch.rand(opening.K, **r).argsort()) / opening.K).tolist()
            self.settle(canvas)
            self.last, x0 = [None] * opening.K, out['x0'].clone()
            for k, row in enumerate(canvas):
                if not self.on[k]:
                    continue
                pos = row.index(opening.MASK) if opening.MASK in row else n
                if pos == n or any(t in opening.STOPS for t in row[:pos]):  # the text is finished
                    self.on[k] = False
                    continue
                v, w, offered = self.law(out['sample_probs'][k, pos], out['raw_probs'][k, pos], row[:pos], opening.K * self.mass[k])
                cdf = w.cumsum(0)
                i = int(torch.searchsorted(cdf, self.u[k] * cdf[-1], right=True).clamp_max(len(v) - 1))
                x0[k, pos] = v[i]
                self.last[k] = dict(pos=pos, token=int(v[i]), lo=float((cdf[i] - w[i]) / cdf[-1]), p=float(w[i] / cdf[-1]), n=offered)
            out['x0'] = x0
            for name in ('raw', 'sample', 'rank'):
                out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
            return out
        return f


class Look:
    """P(yes | question, completed answer): the option is completed by greedy passes on a short canvas, left to right for PASSES tokens, the rest in parallel."""
    wrap = staticmethod(lambda model: model)  # Dream: its logits are shifted by one position (run_open_dream.Shifted)

    def __init__(self, model, tok, question, prompt, seen):
        from experiments.reach_dev.pool.m3plus.verdict import Verdict
        self.model, self.prompt, self.seen, self.rows, self.fills = type(self).wrap(model), prompt, seen, 0, {}
        self.verdict = Verdict(model, tok, question, seen)

    def __call__(self, prefix, tokens):
        from experiments.reach_dev.pool.lf2plus.probe import judge_all
        keep = self.seen.get('x')
        pre = torch.tensor(self.prompt + list(prefix), device=self.verdict.model.device)
        x = torch.cat((pre.expand(len(tokens), -1), torch.full((len(tokens), LENGTH), opening.MASK, device=pre.device)), 1)
        x[:, len(pre)] = torch.tensor(tokens, device=pre.device)
        for j in range(1, PASSES + 1):
            z = torch.cat([self.model(b).logits[:, len(pre):] for b in x.split(8)])
            z[..., opening.MASK] = -torch.inf
            best = z.argmax(-1); now = x[:, len(pre):]
            if j == PASSES:
                now = torch.where(now == opening.MASK, best, now)
                break
            done = torch.isin(now[:, j - 1], torch.tensor(opening.STOPS, device=pre.device))
            x[~done, len(pre) + j] = best[~done, j]
        answers = []
        for row in now.tolist():
            end = next((i for i, t in enumerate(row) if t in opening.STOPS), len(row))
            answers.append((list(prefix) + row[:end])[:12])
        self.rows += PASSES * len(tokens) + len(answers)
        self.fills.update({(tuple(prefix), t): a for t, a in zip(tokens, answers)})
        yes = judge_all(self.verdict, answers)
        self.seen['x'] = keep
        return [0. if y is None else y for y in yes]


if __name__ == '__main__':  # self-check of the division
    assert divide([2., 1.5, -1.], 8, 1.) == [7 / 8, 1 / 8, 0]
    assert divide([.3] * 8, 8, 1.) == [1 / 8] * 8
    w = divide([0., 2., 1.6, 1.4], 5, .5)  # two and a half drafts to place: two options at most
    assert abs(sum(w) - .5) < 1e-12 and [x > 0 for x in w] == [False, True, True, False]
    assert divide([1., 1.], 3, .1) == [.1, 0.]
    print('division ok')

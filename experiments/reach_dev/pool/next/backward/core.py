"""One canvas, two orders. A diffusion model may write any cell first, so the same weights can be asked in both directions:

    forward    the branch token first, then the rest of the answer, with the question in view: p(answer | question), read by branch.grow. Right answers part at the branch point and have to share one unit of probability,
               so a popular one leaves little for the others.
    backward   the answer first, the question last: the question is masked and the model writes it again with the answer in view: p(question | answer). Every right answer leads back to the same question; they do not compete.

    read       log p(question | answer) - log p(question | empty canvas) for every answer: how much easier the question becomes once the answer is written.

Two controls, never a part of the method. Both are published ways to score the same answers and stand in the same place of the same formula:

    usual      the same number by Bayes' rule in the usual order: log p(answer | question) - log p(answer | question masked), the domain conditional PMI of Holtzman et al. (2021). They use it because a causal model cannot
               read a question behind its answer. If what the model says did not depend on the order, it would be equal to `read`. So what separates the two is what the choice of order brings.
    again      DiSE (Zhong et al., 2026), a self-check for diffusion models: nothing is masked, and the model writes the last ten tokens of prompt and answer once more.

Words of the question that the answer repeats stay in view in both: they would come back by copying ('Who directed the film that V. Priya produced?' - 'V. Priya'). Nothing here is tuned and nothing reads a reference answer."""
import math, re
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next import branch as B


def places(tok, prompt, question):
    """[(place in the prompt, the words of the question that this token is a part of)], for every token inside the question's own text"""
    question = question.strip(); text = lambda n: tok.decode(prompt[:n], clean_up_tokenization_spaces=False); ends = [len(text(k)) for k in range(len(prompt) + 1)]; a = text(len(prompt)).index(question); b = a + len(question)
    spell, out = [(w.start() + a, w.end() + a, w.group().lower()) for w in re.finditer(r'\w+', question)], []
    for k in range(len(prompt)):
        lo, hi = min(ends[k], ends[k + 1] - 1), ends[k + 1]  # a token may also be the last bytes of a letter
        if lo >= a - 1 and a < hi <= b: out.append((k, frozenset(w for s, e, w in spell if s < hi and lo < e)))
    return out


def hidden(cells, answer):
    """the places that are masked for this answer: the question without the words that the answer repeats"""
    said = set(re.findall(r'\w+', answer.lower())); return tuple(k for k, w in cells if not w & said)


def canvas(a):
    """the cells of a finished answer: its tokens, its end, and nothing behind it"""
    return ([*a][:B.SHOWN] + [opening.STOPS[-1]] + [opening.STOPS[0]] * B.CELLS)[:B.CELLS]


def halving(n):
    """the middle of n things, then the middles of what is left on both sides, and so on: about log2(n) steps. What is read in one step is kept apart by what the steps before have written"""
    out, parts = [], [(0, n)] if n else []
    while parts: out.append([(a + b) // 2 for a, b in parts]); parts = [p for a, b in parts for p in ((a, (a + b) // 2), ((a + b) // 2 + 1, b)) if p[0] < p[1]]
    return out


def chances(net, rows, wants, cap=12000):
    """wants[i]: [(cell, token)] of row i. The log chance of every wanted token; the mask itself is no token. All rows have one length"""
    out, b = [], max(1, cap // len(rows[0])) if rows else 1
    for k in range(0, len(rows), b):
        z, part, got = net(rows[k:k + b]), wants[k:k + b], []; flat = [(i, c, t) for i, w in enumerate(part) for c, t in w]
        for j in range(0, len(flat), 512):
            i, c, t = torch.tensor(flat[j:j + 512], device=z.device).T; v = z[i, c].float(); v[:, opening.MASK] = -torch.inf; got += (v.gather(1, t[:, None])[:, 0] - v.logsumexp(-1)).tolist()
        got = iter(got); out += [[max(next(got), -40.) for _ in w] for w in part]
    return out


def read(net, prompt, cells, answers):
    """answers: [(tokens, text)]. dict(sets, of, answer, empty): the masked places that occur; which of them belongs to each answer; for each answer, and for the empty canvas with each set, the log chance of every masked token
    of the question, twice: steps (the chain rule in the order of `halving`: their sum is the log chance that the model writes the question), whole (all masked at once, one row)"""
    hide = [hidden(cells, t) for _, t in answers]; sets = list(dict.fromkeys(hide)); blank = [opening.MASK] * B.CELLS
    tasks = [(canvas(a), h) for (a, _), h in zip(answers, hide)] + [(blank, h) for h in sets]; rows, wants, spot = [], [], []
    for n, (cell, h) in enumerate(tasks):
        steps, seen = halving(len(h)), set()
        for s, now in enumerate(steps):
            left = {k for j, k in enumerate(h) if j not in seen}; rows.append([opening.MASK if k in left else t for k, t in enumerate(prompt)] + cell); look = range(len(h)) if s == 0 else now
            wants.append([(h[j], prompt[h[j]]) for j in look]); spot.append([(n, 'steps' if j in now else None, 'whole' if s == 0 else None, j) for j in look]); seen |= set(now)
    out = [{k: [0.] * len(h) for k in ('steps', 'whole')} for _, h in tasks]
    for line, got in zip(spot, chances(net, rows, wants)):
        for (n, a, b, j), v in zip(line, got):
            for name in (a, b):
                if name: out[n][name][j] = round(v, 3)
    return dict(sets=[list(h) for h in sets], of=[sets.index(h) for h in hide], answer=out[:len(answers)], empty=out[len(answers):])


def usual(net, prompt, cells, answers):
    """(seen, blind): the log chance of every answer with its end, written from the left one token a row, with the question in view and with it masked as in `read`"""
    out = []
    for hide in ([()] * len(answers), [hidden(cells, t) for _, t in answers]):
        rows = {}
        for (a, _), h in zip(answers, hide):
            for i in range(len(a) + 1): rows.setdefault((h, tuple(a[:i])), {}).update(dict.fromkeys(a[i:i + 1] or opening.STOPS))
        keys = list(rows); got = chances(net, [[opening.MASK if k in h else t for k, t in enumerate(prompt)] + list(p) + [opening.MASK] * (B.CELLS - len(p)) for h, p in ((set(h), p) for h, p in keys)], [[(len(prompt) + len(p), t) for t in rows[h, p]] for h, p in keys])
        table = {k: dict(zip(rows[k], v)) for k, v in zip(keys, got)}; end = lambda v: math.log(sum(math.exp(v[t]) for t in opening.STOPS))
        out.append([round(sum(table[h, tuple(a[:i])][a[i]] for i in range(len(a))) + end(table[h, tuple(a)]), 4) for (a, _), h in zip(answers, hide)])
    return out


def again(net, prompt, answers, last=10):
    """for every answer the log chance of its last ten tokens, those of the prompt included, when the model sees all of them. Ten is the number of the paper"""
    ends = [len(prompt) + min(len(a), B.SHOWN) for a, _ in answers]; rows = [prompt + canvas(a) for a, _ in answers]; return [round(sum(v), 4) for v in chances(net, rows, [[(k, r[k]) for k in range(e - last, e)] for r, e in zip(rows, ends)])]

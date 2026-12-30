"""One canvas, any order. The tree of complete answers (branch.grow) always opens the leftmost empty cell, as an autoregressive model has to. A diffusion model may open any cell. Here the rule that names the next cell is
the only thing that changes; the rows, the nucleus, the search and the formula stay.

    left     the leftmost empty cell: the order of an autoregressive model
    sure     the cell with the most certain token: the usual order of a diffusion model, which leaves the choice between answers for the end
    open     the cell with the largest entropy: the place where most is still open is written first, wherever it stands

The rule reads only what is on the canvas, so every complete canvas is reached in one way and its chance is the product of the chances of its tokens in that order. Different canvases with one text are added up. If what the
model says did not depend on the order, all three rules would give every answer the same chance. Reads the prompt only; no reference answer."""
import math
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next import branch as B
EMPTY, END = -1, -2
RULES = dict(left=lambda i, sure, wide: -i, sure=lambda i, sure, wide: (sure[i], -i), open=lambda i, sure, wide: (wide[i], -i))


def row(state):
    """the 16 cells of a canvas: behind the end of the text stands filler; the end itself is written once the word before it stands"""
    e = state.index(END) if END in state else None; out = [opening.MASK if t == EMPTY else t for t in state] + [opening.MASK] * (B.CELLS - len(state))
    if e is not None: out[e:] = [opening.STOPS[0]] * (B.CELLS - e); out[e] = opening.STOPS[-1] if e == 0 or state[e - 1] != EMPTY else opening.STOPS[0]
    return out


def grow(net, prompt, rule, limit, wide=B.WIDE, rest=None):
    """[dict(ids, logp, used, ended)], in the order found. used: the number of the row that led to the answer, so that the tree cut at n rows is the tree that n rows grow. rest: a list that gets the unfinished canvases (state, logp)"""
    pick, left, found, used, stops = RULES[rule], {}, [], 0, list(opening.STOPS)

    def chances(z):
        """for every row and cell: the likeliest tokens with their chances, the chance of the largest choice and the entropy; all ends of the text count as one choice"""
        z = z.float().clone(); z[..., opening.MASK] = -torch.inf; p = z.softmax(-1); w, v = p.topk(B.TOP); end = p[..., stops].sum(-1, keepdim=True); p[..., stops] = 0.; p = torch.cat((p, end), -1)
        return list(zip(w.tolist(), v.tolist(), p.amax(-1).tolist(), (-torch.special.xlogy(p, p).sum(-1)).tolist()))

    def nucleus(w, v):
        mass, stop, go = 0., 0., []
        for t, x in zip(v, w):
            if mass >= B.NUCLEUS: break
            mass += x
            if t in stops: stop += x
            else: go.append((t, x))
        return go + ([(END, stop)] if stop else [])

    def done(state, logp, n):
        """is the text complete? Then it is noted down"""
        e = state.index(END) if END in state else len(state)
        if EMPTY in state[:e]: return False
        if e: found.append(dict(ids=list(state[:e]), logp=logp, used=n, ended=e < len(state)))
        return True

    def read(state, logp, n, w, v, sure, spread):
        text, wrote = list(state), False
        while not done(text, logp, n):
            cells = [i for i in range(text.index(END) if END in text else len(text)) if text[i] == EMPTY]; i = max(cells, key=lambda i: pick(i, sure, spread)); choice = nucleus(w[i], v[i])
            if len(choice) == 1: text[i] = choice[0][0]; logp += math.log(choice[0][1]); wrote = True; continue  # nothing to choose
            if wrote: left[tuple(text)] = logp; return  # words were written since this row was read: read again before the choice
            for t, x in choice:
                new = (*text[:i], t, *text[i + 1:])
                if not done(new, logp + math.log(x), n): left[new] = logp + math.log(x)
            return

    left[(EMPTY,) * B.SHOWN] = 0.
    while left and used < limit:
        take = sorted(left, key=lambda s: -left[s])[:min(wide, limit - used)]; z = net([prompt + row(s) for s in take])[:, len(prompt):len(prompt) + B.SHOWN]
        for r, (s, c) in enumerate(zip(take, chances(z))): read(s, left.pop(s), used + 1 + r, *c)
        used += len(take)
    if rest is not None: rest += left.items()
    return found

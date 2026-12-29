"""One model, more than one order. A diffusion model may write any cell first, so the same weights can be asked from the left and from the right. Two uses, both from the prompt alone:

    openings   the chance of every token u at the first branch point, read in four orders. Left first: p(u). Right first: one of the next three cells, j, is written first, with one of its four likeliest tokens v, and
               the branch cell is read with v in view. sum_v p_j(v) p(u | v) is the part of p(u) that these four tokens explain. If the answers of the model did not depend on the order, no such part could be larger
               than p(u), and the largest of the four readings would be p(u) itself: nothing changes. Where it is larger, the usual order undervalues this opening. The tree then grows as before (branch.grow).
    back       the answer is written first and the question after it: one half of the question's words is masked, the answer stands on the canvas, and the model fills the words in again. The usual direction mixes how well
               an answer fits with how popular it is; this direction asks only how well it explains the question.

Both need a model that can write a later cell before an earlier one. The formula, its constants and the independent draws of the drafts are those of method.py."""
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next import branch as B
AHEAD, EACH = 3, 4  # cells behind the branch point that are written first, and tokens tried in each: twelve rows, one call


def law(z):
    z = z.float().clone(); z[..., opening.MASK] = -torch.inf
    return z.softmax(-1)


def gap(net, prompt, root, known):
    """(tokens in front of the first branch point, what the model shows once they are written); None when the text never branches. Reads the cells as branch.grow does; a row it has to read is put into `known`, so
    that the tree does not read it again"""
    p, z = (), root
    while True:
        w, v = law(z).topk(B.TOP); text, choice = [], False
        for i in range(len(p), B.SHOWN):
            mass, stop, go = 0., 0., []
            for t, x in zip(v[i].tolist(), w[i].tolist()):
                if mass >= B.NUCLEUS: break
                mass += x
                if t in opening.STOPS: stop += x
                else: go.append(t)
            if len(go) == 1 and not stop: text.append(go[0]); continue
            choice = bool(go); break
        if not choice: return None
        if not text: return p, z
        p = (*p, *text)
        if p not in known: known[p] = net([prompt + list(p) + [opening.MASK] * (B.CELLS - len(p))])[0, len(prompt):len(prompt) + B.SHOWN].float()
        z = known[p]


def openings(net, prompt, p, z):
    """(the row z with the chances at the branch cell read in four orders, note). An end of the text at the branch cell keeps the chance of the usual order"""
    d, left = len(p), law(z); rows, weight = [], []
    for j in range(d + 1, min(d + 1 + AHEAD, B.SHOWN)):
        x, v = left[j].topk(EACH)
        for a, b in zip(v.tolist(), x.tolist()): rows.append([*p] + [opening.MASK] * (j - d) + [a] + [opening.MASK] * (B.CELLS - j - 1)); weight.append(b)
    seen = law(net([prompt + r for r in rows])[:, len(prompt) + d]); part = (seen * torch.tensor(weight, device=seen.device)[:, None]).view(-1, EACH, seen.shape[-1]).sum(1)
    every = torch.cat((left[d:d + 1], part)); best, order = every.max(0); stops = list(opening.STOPS); best[stops], order[stops] = left[d][stops], 0
    out = z.clone(); out[d] = best.log(); total = float(best.sum()); w, t = (best / total).topk(B.TOP)
    return out, dict(at=d + 1, extra=round(total - 1, 4), ahead=[[len(r) and next(k for k in range(d, len(r)) if r[k] != opening.MASK) + 1, next(x for x in r[d:] if x != opening.MASK), round(b, 5)] for r, b in zip(rows, weight)],
                     first=[[a, round(float(left[d][a]), 6), round(b, 6), int(order[a])] for a, b in zip(t.tolist(), w.tolist())])


def grow(net, prompt, root, limit, known, tok, most):
    """branch.grow with the chances at the first branch point read in four orders; `limit` counts these rows too"""
    root, known, before = root.float(), {p: z.float() for p, z in known.items()}, net.rows; g = gap(net, prompt, root, known)
    if g is None: return (*B.grow(net, prompt, root, limit - (net.rows - before), known, tok, most), None)
    p, z = g; row, note = openings(net, prompt, p, z)
    if p: known[p] = row
    else: root = row
    return (*B.grow(net, prompt, root, limit - (net.rows - before), known, tok, most), dict(note, rows=net.rows - before))


def words(tok, prompt, question):
    """the places in the prompt whose tokens lie inside the question's own text"""
    question = question.strip(); text = lambda n: tok.decode(prompt[:n], clean_up_tokenization_spaces=False); a = text(len(prompt)).index(question); b = a + len(question); ends = [len(text(k)) for k in range(len(prompt) + 1)]
    return [k for k in range(len(prompt)) if ends[k] >= a - 1 and a < ends[k + 1] <= b]


def back(net, prompt, places, answers):
    """for every answer, and last for an empty canvas: the log chance of each word of the question when it is masked together with the rest of its half (first half, then second half), and when the whole question is masked"""
    n = len(places) // 2; hide, rows = [places[:n], places[n:], places], []
    for a in [*answers, None]:
        canvas = [opening.MASK] * B.CELLS if a is None else ([*a][:B.SHOWN] + [opening.STOPS[-1]] + [opening.STOPS[0]] * B.CELLS)[:B.CELLS]
        rows += [[opening.MASK if k in h else t for k, t in enumerate(prompt)] + canvas for h in map(set, hide)]
    def read(z, i):
        h = hide[i % 3]; w = law(z[h]).log(); return [round(max(float(w[k, prompt[j]]), -40.), 2) for k, j in enumerate(h)]
    out = net.each(rows, read); return [[out[3 * k] + out[3 * k + 1], out[3 * k + 2]] for k in range(len(answers) + 1)]

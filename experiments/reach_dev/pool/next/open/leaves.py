"""TWIG with open leaves: one rule for short and for long answers. Reads the prompt only; no reference answer.

    tree     The canvas is filled from the left, as in TWIG. After the last read every branch counts: an answer that has ended is one leaf, a branch that has not ended is another. Every text the model may write inside
             its nucleus passes through exactly one leaf, so the leaves share out all of the probability. The locked TWIG kept the ended ones only.
    fill     An open leaf is completed by two reads of the whole canvas (the next word, then all cells at once), so that there is a text to check.
    check    One Yes/No question for each leaf, as in TWIG.
    draw     q in proportion to p x odds over all leaves, eight independent draws.
    write    An ended leaf is the draft. Behind an open leaf the usual decoder writes on."""
import contextlib, hashlib, math
from types import SimpleNamespace
from unittest.mock import patch
import torch
from src.data_utils import decode_ids_clipped_at_stop, strip_generation_text
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next import branch as B, write as W
from experiments.reach_dev.pool.next.open.lazy import Ended, lazy
from experiments.reach_dev.pool.m3lf import run


@contextlib.contextmanager
def few(model, a, b):
    """the output layer runs on places a to b of each row only: the same numbers there, without the other cells x 126,000 words"""
    head = getattr(model, 'get_output_embeddings', lambda: None)()
    if head is None: yield False; return
    with patch.object(head, 'forward', lambda h, plain=head.forward: plain(h[:, a:b])): yield True


def grow(net, prompt, cells, limit, wide=B.WIDE, model=None):
    """[dict(ids, logp, ended, used)]: the ended answers in the order found, then the open branches, likeliest first. cells: masks on the canvas (16 as in the locked TWIG, or the decoder's own)"""
    left, ended, cut, used, stops, at = {(): 0.}, [], [], 0, set(opening.STOPS), len(prompt)

    def read(text, logp, w, v):
        text, wrote = list(text), False
        while True:
            i = len(text)
            if i == B.SHOWN: cut.append(dict(ids=text, logp=logp, ended=False, used=used)); return
            mass, stop, go = 0., 0., []
            for t, x in zip(v[i], w[i]):
                if mass >= B.NUCLEUS: break
                mass += x
                if t in stops: stop += x
                else: go.append((t, x))
            if len(go) + bool(stop) == 1:  # nothing to choose
                if stop: end(text, logp + math.log(stop)); return
                text.append(go[0][0]); logp += math.log(go[0][1]); wrote = True; continue
            if wrote: left[tuple(text)] = logp; return  # words were written since this row was read: read again before the choice
            for t, x in go:
                new = (*text, t)
                if len(new) == B.SHOWN: cut.append(dict(ids=list(new), logp=logp + math.log(x), ended=False, used=used))
                else: left[new] = logp + math.log(x)
            if stop: end(text, logp + math.log(stop))
            return

    def end(text, logp):
        if text: ended.append(dict(ids=list(text), logp=logp, ended=True, used=used))

    while left and used < limit:
        take = sorted(left, key=lambda s: -left[s])[:min(wide, limit - used)]
        with few(model, at - 1, at + B.SHOWN) as slim: z = net([prompt + list(s) + [opening.MASK] * (cells - len(s)) for s in take])
        z = (z[:, 1:1 + B.SHOWN] if slim else z[:, at:at + B.SHOWN]).float().clone(); z[..., opening.MASK] = -torch.inf; w, v = z.softmax(-1).topk(B.TOP); used += len(take)
        for s, a, b in zip(take, w.tolist(), v.tolist()): read(s, left.pop(s), a, b)
    return ended + sorted(cut + [dict(ids=list(s), logp=p, ended=False, used=used) for s, p in left.items()], key=lambda f: -f['logp'])


def fill(net, prompt, heads, cells, wide=16):
    """the tokens of every opening, completed to its end or to the end of the canvas: one read for the next word, one for all other cells"""
    out, at = [], len(prompt)
    for k in range(0, len(heads), wide):
        x = [list(h) + [opening.MASK] * (cells - len(h)) for h in heads[k:k + wide]]
        for last in (False, True):
            z = net([prompt + r for r in x])[:, at:].float(); z[..., opening.MASK] = -torch.inf
            for r, best, h in zip(x, z.argmax(-1).tolist(), heads[k:k + wide]):
                if last: r[:] = [v if t == opening.MASK else t for t, v in zip(r, best)]
                elif best[len(h)] not in opening.STOPS: r[len(h)] = best[len(h)]
        out += [r[:next((i for i, t in enumerate(r) if t in opening.STOPS), cells)] for r in x]
    return out


def judged(kit, prompt, question, cells, limit, most=128):
    """(leaves with text and log odds, rows read). The `most` likeliest open leaves are kept"""
    net = B.Net(kit.model); found = grow(net, prompt, cells, limit); tree = net.rows; ended, cut = [f for f in found if f['ended']], [f for f in found if not f['ended']]
    lost = sum(math.exp(f['logp']) for f in cut[most:]); cut = cut[:most]
    for f, ids in zip(cut, fill(net, prompt, [f['ids'] for f in cut], cells)): f['full'] = ids
    for f in ended + cut: f['text'] = kit.tok.decode(f.get('full', f['ids'])).strip()
    found = [f for f in ended + cut if B.key(f['text']) not in ('', '-')]; say = list(dict.fromkeys(f['text'].rstrip('.') for f in found))
    marks = dict(zip(say, B.Ask(net, kit.tok, question).checks(['conditions~'], say)['conditions~'])) if say else {}
    for f in found: f['odds'] = marks[f['text'].rstrip('.')]
    return found, dict(tree=tree, all=net.rows, calls=net.calls, lost=round(lost, 4))


def one_rule(kit, prompt, question, cells, limit=112):
    """the unified version: every leaf of the tree on the decoder's own canvas. An ended leaf has the log odds of its check; an unfinished one has nothing to check yet and stands at the floor, -CAP"""
    net = B.Net(kit.model); found = grow(net, prompt, cells, limit, model=kit.model); tree = net.rows
    for f in found: f['text'] = kit.tok.decode(f['ids']).strip()
    found = [f for f in found if B.key(f['text']) not in ('', '-')]; say = list(dict.fromkeys(f['text'].rstrip('.') for f in found if f['ended']))
    marks = dict(zip(say, B.Ask(net, kit.tok, question).checks(['conditions~'], say)['conditions~'])) if say else {}
    for f in found: f['odds'] = marks[f['text'].rstrip('.')] if f['ended'] else -B.CAP
    return found, dict(tree=tree, all=net.rows, calls=net.calls, lost=0.)


def short(net, prompt, cells, rows=32, most=16):
    """the share of the chance that belongs to texts ending inside the first twelve cells, once the likeliest leaves are filled in on the decoder's own canvas. Above one half the request has a short answer"""
    found = sorted(grow(net, prompt, cells, rows), key=lambda f: -f['logp'])[:most]; cut = [f for f in found if not f['ended']]
    for f, ids in zip(cut, fill(net, prompt, [f['ids'] for f in cut], cells)): f['ended'] = len(ids) < B.SHOWN
    return sum(math.exp(f['logp']) for f in found if f['ended']) / sum(math.exp(f['logp']) for f in found)


def table(found, use_odds=True):
    """what write.draft reads: the tokens that a draft has to write itself (an ended answer with its end) and the chance of each leaf. No tokens: a leaf leaves cell 1 open, so the runner cannot ask for it in step 1"""
    s = torch.tensor([f['logp'] + (max(-B.CAP, min(B.CAP, f['odds'])) if use_odds else 0.) for f in found], dtype=torch.float64).softmax(0)
    paths = [f.get('path') or f['ids'] + ([opening.STOPS[-1]] if f['ended'] else []) for f in found]  # path: the leaf of a tree in another order, -1 where a cell is still open
    return SimpleNamespace(paths=paths, tokens=[] if any(p[0] < 0 for p in paths) else [p[0] for p in paths], answers=[f['ids'] for f in found], p=[math.exp(f['logp']) for f in found], odds=[f['odds'] for f in found], kind='leaves', rows=0, w=s)


class Whole(W.Write):
    """The tokens of a leaf are known before decoding starts, so its cells are written before all others, as many a step as the decoder writes. Otherwise cells behind the leaf would be written by a model that does not see
    the leaf yet, and a stop there cuts the draft."""
    def tokens(self, original):
        def f(logits, **kw):
            out = original(logits, **kw); self.n, self.step, t = logits.shape[1], self.step + 1, self.table
            if self.step == 1:
                u = torch.rand(opening.K, generator=self.g, device=logits.device, dtype=torch.float64)
                self.pick = torch.searchsorted(t.w.to(logits.device).cumsum(0), u, right=True).clamp_max(len(t.paths) - 1).tolist()
                self.log = [[(0, t.paths[j][0], len(t.paths), round(float(t.w[j]), 4))] for j in self.pick]
            self.on = [False] * opening.K; x0 = out['x0'].clone()
            for k, j in enumerate(self.pick): at = [i for i, p in enumerate(t.paths[j]) if p >= 0]; x0[k, at] = torch.tensor([t.paths[j][i] for i in at], dtype=x0.dtype, device=x0.device)
            out['x0'] = x0
            for name in ('raw', 'sample', 'rank'): out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
            return out
        return f

    def order(self, solve):
        def f(**kw):
            u = kw['u_rows'].clone()
            for k, (row, j) in enumerate(zip(self.seen['x'][:, -self.n:].tolist(), self.pick)):
                path, free = self.table.paths[j], [i for i, x in enumerate(row) if x == opening.MASK]; mine = [n for n, i in enumerate(free) if i < len(path) and path[i] >= 0]; u[k, mine] += 1e4  # column n is the n-th open cell
                if mine and -1 in path: u[k, [n for n, i in enumerate(free) if i < self.lead and n not in mine]] -= 1e4  # a gap in the leaf is filled once the whole leaf stands on the canvas
            return solve(**dict(kw, u_rows=u))
        return super().order(f)


def drawn(kit, item, seed, t):
    """the leaf of every draft, from the random numbers that the decoder would use for it"""
    g = torch.Generator(device=kit.model.device).manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big')); u = torch.rand(opening.K, generator=g, device=kit.model.device, dtype=torch.float64)
    return torch.searchsorted(t.w.to(u.device).cumsum(0), u, right=True).clamp_max(len(t.paths) - 1).tolist()


def said(kit, item, rows):
    """rows of tokens as texts, the way the decoder's own runner does it"""
    return dict(ids=rows, texts=[strip_generation_text(decode_ids_clipped_at_stop(kit.tok, r, opening.STOPS), item['dataset']) for r in rows])


def drafts(kit, item, seed, data, found, use_odds=True, skip=False):
    """skip: do only the work that can change a word; the drafts stay the same. Eight ended leaves are eight finished drafts, so the decoder does not start; otherwise lazy.py leaves out reads and stops at the last word"""
    made, plain, t = [], Whole, table(found, use_odds)
    def new(*a, **k): made.append(plain(*a, **k)); return made[-1]
    if skip:
        full, pick = opening.K * run.SIZE[data][1], drawn(kit, item, seed, t)
        if all(found[j]['ended'] for j in pick): return dict(said(kit, item, [t.paths[j] for j in pick]), pick=pick, reads=dict(rows=full, read=0))
    with patch.object(W, 'Write', new):
        if not skip: return W.draft(kit, item, seed, data, t)
        with lazy(kit.model, run.SIZE[data], lambda: made[-1] if made else None, leave=True) as cost:
            try: row = W.draft(kit, item, seed, data, t)
            except Ended as e: row = said(kit, item, e.rows)
    if made[-1].pick != pick or any(p not in (-1, x) for r, j in zip(row['ids'], pick) for x, p in zip(r, t.paths[j])): raise RuntimeError('the decoder did not write the leaves that were drawn')
    return dict(row, pick=pick, reads=dict(rows=full, read=cost['read']))

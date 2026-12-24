"""Roster: before the eight drafts are written, their openings are agreed on one shared canvas. Everything not named here is LFstart2.

    offer    the K likeliest answers that could come next on the canvas: its likeliest first tokens (content tokens of the nucleus, top-p .95), each completed greedily from left to right, MOST tokens at most.
    check    c = P(Yes | question, answer), the model's own reply to "is the proposed answer correct?", asked about each answer alone.
    write    every new answer that passes becomes a line of a numbered list on the canvas, best first. New: it does not repeat the words of a line. The next label is always put on the canvas, so a stop token can end a line but never the list.
    repeat   offer again, now after all lines that are already there, until nothing new passes or the canvas has K lines.
    divide   every line opens one draft; the other drafts open with the first line, the best answer of round one.
    finish   the opening is written at the start of the draft's own canvas, two tokens per step, and LFstart2 goes on unchanged.

Round one is the canvas of a single draft: its answers are what a draft would say by itself, and they pass if their odds of Yes are at least ODDS x those of the best one. Later rounds read what is already said; there an answer passes only if the model believes it as much as the first line (SAME x its c).
Eight drafts drawn apart keep giving the same answer although the model knows more of them. A list alone would show the same, but in these models it ends after one or two answers because a stop token wins.
"""
import math
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.lfcode.budget import Look
from experiments.reach_dev.pool.lfcode.opening import Opening
from src.metrics.knowledge import normalize_text

K, MOST, WIDTH, ODDS, SAME, LABEL, CUT = opening.K, 10, 24, 1 / 3, .98, '%d.', ' ...'


def repeats(a, b):
    """the shorter answer's words are also the first words of the longer one, in any order: 'Serena Williams', 'Williams, Serena', 'Serena Williams (2019)'"""
    a, b = normalize_text(a).split(), normalize_text(b).split(); n = min(len(a), len(b)); return sorted(a[:n]) == sorted(b[:n])


def passes(c, best, odds=ODDS):
    f = lambda v: math.log(max(v, 1e-6) / max(1 - v, 1e-6)); return f(c) >= f(best) + math.log(odds) - 1e-9


class Canvas:
    """The shared canvas of one question. rows: canvases read by the model so far."""
    def __init__(self, model, tok):
        self.net, self.tok, self.device, self.rows, self.breaks = Look.wrap(model), tok, model.device, 0, {}
        self.enc = lambda s: tok(s, add_special_tokens=False)['input_ids']

    def ends(self, t):
        """a line ends at a line break or a stop token"""
        if t not in self.breaks: self.breaks[t] = t in opening.STOPS or '\n' in self.tok.decode([t])
        return self.breaks[t]

    def law(self, rows, at):
        self.rows += len(rows); z = self.net(torch.tensor(rows, device=self.device)).logits[:, at].float(); z[:, opening.MASK] = -torch.inf
        return z.log_softmax(-1)

    def offer(self, x, k=K):
        """the k likeliest answers that begin at the end of x: {text: [tokens, p of the first token]}"""
        p = self.law([x + [opening.MASK] * WIDTH], len(x))[0].exp(); q, o = p.topk(200); out = []
        for t, inside in zip(o.tolist(), (q.cumsum(0) - q < .95).tolist()):
            if (inside or not out) and not self.ends(t) and self.tok.decode([t]).strip(): out.append(([t], float(p[t])))
            if len(out) == k: break
        going = [i for i, _ in out]
        while going and len(going[0]) < MOST:
            n = len(going[0]); best = self.law([x + i + [opening.MASK] * (WIDTH - n) for i in going], len(x) + n).argmax(-1).tolist()
            for i, t in zip(going, best): i.extend([] if self.ends(t) else [t])
            going = [i for i in going if len(i) > n]
        return {t: v for t, v in ((self.tok.decode(i, skip_special_tokens=True).strip(), [i, p]) for i, p in reversed(out)) if normalize_text(t)}

    def lines(self, prompt, yes, own=True, shared=True, free=False, odds=ODDS, same=SAME):
        """yes(texts) -> c of each, or None (ablation: c is the probability of the answer's first token). Ablations: own=False, round one is already a numbered list; shared=False, round one only; free, the list ends when a stop token is the model's likeliest next token.
        Returns the lines as [text, c, round] and all offers, round by round, as [text, p, c]"""
        x, out, log, known = list(prompt), [], [], {}
        while len(out) < K:
            if free and out and int(self.law([x + [opening.MASK] * WIDTH], len(x))[0].argmax()) in opening.STOPS: break
            P = self.offer(x if own and not out else x + self.enc(('\n' if out else '') + LABEL % (len(out) + 1))); new = [t for t in P if t not in known]; known.update(zip(new, yes(new) if yes and new else [P[t][1] for t in new]))
            log.append([[t, round(p, 4), known[t]] for t, (_, p) in P.items()]); n = len(out); best = out[0][1] if out else max((known[t] for t in P), default=0)
            for t in sorted(P, key=lambda t: -known[t]):
                if len(out) < K and (known[t] >= same * best if n else passes(known[t], best, odds)) and not any(repeats(t, u[0]) for u in out):
                    ids = self.enc(' ' + t)[:MOST]; x += self.enc(('\n' if out else '') + LABEL % (len(out) + 1)) + ids + (self.enc(CUT) if len(ids) >= MOST else []); out.append([t, known[t], len(log)])  # a line that was cut is marked as such, or the next one would go on with its sentence
            if len(out) == n or not shared: break
        return out, log


class Openings(Opening):
    """plan[k]: tokens that draft k starts with. They fill the leftmost positions first; nothing else is written before they are on the canvas, unless their number is odd."""
    def __init__(self, seen, plan, host='lfstart2'):
        super().__init__(seen, None, None, host=host); self.plan, self.left = plan, [0] * opening.K

    def tokens(self, original):
        def f(logits, **kw):
            out, n = original(logits, **kw), logits.shape[1]; canvas = self.seen['x'][:, -n:].tolist(); x0 = out['x0'].clone()
            for k, p in enumerate(self.plan):
                todo = [j for j, t in enumerate(p) if canvas[k][j] == opening.MASK]; self.left[k] = len(todo)
                assert all(canvas[k][j] == t for j, t in enumerate(p) if j not in todo)
                for j in todo: x0[k, j] = p[j]
            out['x0'] = x0
            for name in ('raw', 'sample', 'rank'): out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
            return out
        return f

    def order(self, solve):
        def f(**kw):
            det = self.host == 'det'; u = kw['m_rows'] * 1e5 if det else kw['u_rows'].clone()
            for k, m in enumerate(self.left): u[k, :m] += 1e6 if det else 32.  # the open positions of a row come in ascending order, so the first m are those of the opening
            return solve(**dict(kw, u_rows=u, **(dict(eta=0., floor_mode='none') if det else {})))
        return f


if __name__ == '__main__':  # self-check of the parts without a model
    assert repeats('Serena Williams', 'Williams, Serena') and repeats('Serena Williams (2019)', 'Serena Williams') and not repeats('Serena Williams', 'Venus Williams') and not repeats('New York', 'New Jersey')
    class Toy(Canvas):
        def __init__(self): self.enc, self.seen, self.rows = lambda s: [s], [], 0
        def offer(self, x): self.seen.append(''.join(x)); return SAY.pop(0)
    Y = {'Serena Williams': .8, 'Venus Williams': .9, 'Osaka': .3, 'Serena Williams (2019)': .95, 'Graf': .89, 'Seles': .2, 'Henin': .91}; c = lambda T: [Y[t] for t in T]
    say = [{'Serena Williams': [0, .5], 'Venus Williams': [0, .3], 'Osaka': [0, .1]}, {'Serena Williams (2019)': [0, .5], 'Graf': [0, .4], 'Venus Williams': [0, .1], 'Henin': [0, .1]}, {'Graf': [0, .5], 'Seles': [0, .1]}]
    SAY = list(say); w = Toy(); out, log = w.lines(['Q '], c); assert out == [['Venus Williams', .9, 1], ['Serena Williams', .8, 1], ['Henin', .91, 2], ['Graf', .89, 2]], out
    assert w.seen == ['Q ', 'Q 1. Venus Williams\n2. Serena Williams\n3.', 'Q 1. Venus Williams\n2. Serena Williams\n3. Henin\n4. Graf\n5.'] and len(log) == 3, w.seen
    SAY = list(say); assert len(Toy().lines(['Q '], c, shared=False)[1]) == 1; SAY = list(say); assert [l[0] for l in Toy().lines(['Q '], None)[0]] == ['Serena Williams', 'Venus Williams']
    SAY = say[1:]; w = Toy(); assert w.lines(['Q '], c, own=False)[0][0] == ['Serena Williams (2019)', .95, 1] and w.seen[0] == 'Q 1.', w.seen
    print('roster ok', out)

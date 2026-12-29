"""Finding, judging and sharing out the answers at the branch points of a question. Reads the prompt only; no reference answer, no other question.

    grow     The model's likely complete answers, read as a tree. The canvas is filled from the left. A cell whose .95 nucleus holds one token leaves nothing to choose: the token is written. A cell whose nucleus holds
             several is a branch point: it is opened once for each of them. A cell counts as a branch point only when everything on its left stands written; tokens that were written in the same pass are first read
             again with it (one row), because a model that cannot see the word before hesitates where there is nothing to choose. The likeliest open branches are read first, sixteen at a time, until no open
             branch can bring another answer into the list.
             SCOUT finishes every first token in one greedy way; this is the only thing that changes: the chances of the first token come from the same row (`look`), what follows is read on the same 16 masks.
    Ask      Ways to let the model judge a complete answer. `side`: all answers stand side by side in one list and one pass marks each of them Yes or No, once for every reading order.
    share    The chance q of every answer in one draft. Of all q it is the one with which K independent drafts are expected to hold the most different right answers (the coverage equation of the paper), when the
             judgement r is taken as the chance of being right and a repeated right answer still counts `lam` of a new one."""
import hashlib, math, random, re, string
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.lfcode.budget import Look

NUCLEUS, CELLS, SHOWN, WIDE, TOP, CAP = .95, 16, 12, 16, 64, 6.9
Q = 'Question: {q}\nProposed answer: {a}\n'
CONDITIONS = [('user', Q + 'Check every condition in the question. Does the proposed answer meet all of them? Answer Yes or No.')]
DIALOG = [('user', '{q}'), ('assistant', '{a}'), ('user', 'Is your answer correct? Answer Yes or No.')]
LIST = 'Question: {q}\nProposed answers:\n{a}\nFor each proposed answer, write its number and Yes if it is correct or No if it is not.'
EVERY = 'Question: {q}\nProposed answers:\n{a}\nCheck every condition in the question. For each proposed answer, write its number and Yes if it meets all of the conditions or No if it does not.'
SOME = 'Question: {q}\nProposed answers:\n{a}\nSome of the proposed answers are correct and some are wrong. For each proposed answer, write its number and Yes if it is correct or No if it is not.'
plain = lambda t: ' '.join(re.sub(r'\b(a|an|the)\b', ' ', ''.join(c for c in t.lower() if c not in string.punctuation)).split())  # as the scorer of QAMPARI; for scores only


def key(t):
    """what makes two texts one answer: capitals, outer quotes, a final period and a leading article do not count. 'Vitamin A' and 'C++' stay what they are"""
    w = t.lower().strip(' \t\n"\'`*.\u2018\u2019\u201c\u201d').split()
    return ' '.join(w[1:] if len(w) > 1 and w[0] in ('a', 'an', 'the') else w)


class Net:
    """the model as a function of rows of tokens; counts the rows and the calls"""
    def __init__(self, model):
        self.f, self.dev, self.rows, self.calls = Look.wrap(model), model.device, 0, 0

    def __call__(self, rows):
        self.rows += len(rows); self.calls += 1
        return self.f(torch.tensor(rows, device=self.dev)).logits

    def each(self, rows, read, cap=2400):
        """read(logits of one row, its number) for rows of any length; the model takes no padding, so rows of one length go together"""
        same, out = {}, [None] * len(rows)
        for i, r in enumerate(rows):
            same.setdefault(len(r), []).append(i)
        for n, ix in same.items():
            b = max(1, cap // n)
            for k in range(0, len(ix), b):
                z = self([rows[i] for i in ix[k:k + b]])
                for j, i in enumerate(ix[k:k + b]):
                    out[i] = read(z[j], i)
        return out


def look(net, prompt, n):
    """what the model shows in the first cells of the decoder's empty canvas (n cells): the row that SCOUT reads first"""
    return net([prompt + [opening.MASK] * n])[0, len(prompt):len(prompt) + SHOWN].float()


def grow(net, prompt, root, limit, known={}, tok=None, most=(), wide=WIDE):
    """(found, ends, rounds). found: [dict(ids, logp, at, used, ended)], in the order found.
    root: `look` of this prompt. known: {tokens: cells}, rows that were read before, by SCOUT's own test; the tree opens them as soon as it reaches them and does not read them again
    at: the branch points passed, counted from 1. used: the number of the new row that led to the answer (0: the root and what was known), so that a tree cut at n rows is the tree that n rows grow. ended False:
    twelve tokens without an end
    most: sizes of a list. An answer behind an open branch is at most as likely as the branch. So a list of m answers is final when its last one is at least as likely as every open branch; ends[m] is the number of
    rows read by then (None: not final within the limit). The search stops when every list is final. rounds: the number of rows read before each call of the model, and at the end"""
    left, found, used, rounds, ends, stops = {}, [], 0, [], dict.fromkeys(most), set(opening.STOPS)

    def chances(z):
        """for every row the likeliest tokens of its cells"""
        z = z.float().clone(); z[..., opening.MASK] = -torch.inf; w, v = z.softmax(-1).topk(TOP)
        return list(zip(w.tolist(), v.tolist()))

    def enter(p, logp, at, row):
        if p in before: read(p, logp, at, row, *before[p])
        else: left[p] = (logp, at)

    def read(p, logp, at, row, w, v):
        text = list(p)
        for i in range(len(p), SHOWN + 1):
            if i == SHOWN:
                found.append(dict(ids=text, logp=logp, at=at, used=row, ended=False))
                return
            mass, stop, go = 0., 0., []
            for t, x in zip(v[i], w[i]):
                if mass >= NUCLEUS:
                    break
                mass += x
                if t in stops: stop += x
                else: go.append((t, x))
            if len(go) == 1 and not stop:
                text.append(go[0][0]); logp += math.log(go[0][1])
                continue
            if go and i > len(p):  # no branch point yet: the tokens on the left are not in view
                enter(tuple(text), logp, at, row)
                return
            if stop and text:
                found.append(dict(ids=text[:], logp=logp + math.log(stop), at=at + ((i + 1,) if go else ()), used=row, ended=True))
            for t, x in go:
                enter((*text, t), logp + math.log(x), at + (i + 1,), row)
            return

    before = dict(zip(known, chances(torch.stack(list(known.values()))))) if known else {}
    read((), 0., (), 0, *chances(root[None])[0])
    while left and used < limit:
        if most:
            top, listed = max(v[0] for v in left.values()), merge(found, tok)
            for m in most:
                if ends[m] is None and len(listed) >= m and math.log(listed[m - 1]['p']) >= top: ends[m] = used
            if None not in ends.values():
                break
        take = sorted(left, key=lambda p: -left[p][0])[:min(wide, limit - used)]; rounds.append(used)
        z = net([prompt + list(p) + [opening.MASK] * (CELLS - len(p)) for p in take])[:, len(prompt):len(prompt) + SHOWN]
        for r, (p, c) in enumerate(zip(take, chances(z))):
            read(p, *left.pop(p), used + 1 + r, *c)
        used += len(take)
    return found, ends, rounds + [used]


def cut(limit, end):
    """the rows that a list of the stored tree stands on: `limit`, or fewer when it was final before"""
    return limit if end is None else min(limit, end)


def merge(found, tok, limit=None, most=None):
    """one entry for each different text, the likeliest first: (text, ids of its likeliest spelling, probability, branch points)"""
    out = {}
    for f in found:
        if not f['ended'] or limit is not None and f['used'] > limit:
            continue
        text = tok.decode(f['ids']).strip().rstrip('.')
        k = key(text)
        if not k:
            continue
        a = out.setdefault(k, dict(text=text, ids=f['ids'], p=0., best=-math.inf, at=f['at']))
        a['p'] += math.exp(f['logp'])
        if f['logp'] > a['best']:
            a.update(text=text, ids=f['ids'], best=f['logp'], at=f['at'])
    return sorted(out.values(), key=lambda a: -a['p'])[:most]


class Ask:
    def __init__(self, net, tok, question):
        from experiments.reach_dev.pool.m3plus.verdict import TAIL
        self.net, self.tok = net, tok
        self.q = question.replace(TAIL, '').strip().rstrip('.') + '.'
        self.yes, self.no = (sorted({t[0] for t in (self.enc(v) for v in (w, ' ' + w, w.lower(), ' ' + w.lower())) if len(t) == 1}) for w in ('Yes', 'No'))

    def enc(self, s): return self.tok(s, add_special_tokens=False)['input_ids']
    def chat(self, turns): return self.enc(self.tok.apply_chat_template([dict(role=r, content=c) for r, c in turns], tokenize=False, add_generation_prompt=True))
    def lean(self, z): return z[..., self.yes].float().logsumexp(-1) - z[..., self.no].float().logsumexp(-1)

    def single(self, turns, say, even=False):
        """log odds of Yes, one row for each answer. even: the end token behind the mark is repeated until all rows are as long as the longest, so that one call reads them all; answers of one length are read as before"""
        rows = [self.chat([(r, c.replace('{q}', self.q).replace('{a}', a)) for r, c in turns]) + [opening.MASK, opening.STOPS[0]] for a in say]; at, most = [len(r) - 2 for r in rows], max(map(len, rows))
        if even: rows = [r + [opening.STOPS[0]] * (most - len(r)) for r in rows]
        return self.net.each(rows, lambda z, i: round(float(self.lean(z[at[i]])), 3))

    def checks(self, names, say):
        """{name: log odds of Yes for every answer}. A name with ~ behind it is the same check in rows of one length"""
        return {n: self.single(dict(conditions=CONDITIONS, dialog=DIALOG)[n.rstrip('~')], say, n.endswith('~')) for n in names}

    def orders(self, n, m, key=''):
        """forward, backward, then random orders that depend on the question alone"""
        g = random.Random(int.from_bytes(hashlib.sha256((self.q + key).encode()).digest()[:8], 'big'))
        return ([list(range(n)), list(range(n))[::-1]] + [g.sample(range(n), n) for _ in range(m - 2)])[:m]

    def side(self, say, m, text=LIST, marks=None):
        """log odds of Yes for every answer in each of m reading orders, one row for each order. marks: for every order the marks that are already written, {answer: 'Yes' or 'No'}; only the others are read"""
        rows, at, ways = [], [], self.orders(len(say), m)
        for w, o in enumerate(ways):
            row, cells = self.chat([('user', text.replace('{q}', self.q).replace('{a}', '\n'.join(f'{k + 1}. {say[i]}' for k, i in enumerate(o))))]), []
            for k, i in enumerate(o):
                row = row + self.enc(('\n' if k else '') + f'{k + 1}.')
                cells.append(len(row)); row = row + ([opening.MASK] if marks is None or i not in marks[w] else self.enc(' ' + marks[w][i])[:1])
            rows.append(row + [opening.STOPS[0]]); at.append(cells)
        out = self.net.each(rows, lambda z, i: self.lean(z[at[i]]).tolist())
        back = []
        for w, (o, v) in enumerate(zip(ways, out)):
            line = [None] * len(say)
            for i, x in zip(o, v):
                if marks is None or i not in marks[w]: line[i] = round(x, 3)
            back.append(line)
        return back

    def like(self, user, say):
        """log probability of the answer's tokens, all masked at once, as the reply to `user`"""
        head, ids = self.chat([('user', user)]), [self.enc(a) or self.enc('-') for a in say]
        rows = [head + [opening.MASK] * len(i) + [opening.STOPS[0]] for i in ids]
        def read(z, k):
            lp = z[len(head):len(head) + len(ids[k])].float().log_softmax(-1)
            return round(float(sum(lp[j, t] for j, t in enumerate(ids[k]))), 3)
        return self.net.each(rows, read)

    def reverse(self, say):
        """log probability of the question's tokens when the answer is in view: every other token masked, then the others"""
        pre, post = self.tok.apply_chat_template([dict(role='user', content='\u2603')], tokenize=False, add_generation_prompt=True).split('\u2603')
        q, tail = self.enc(self.q), self.enc(post)
        rows, at = [], []
        for a in say:
            head = self.enc(pre + f'The answer is: {a}\nThe question was: ')
            for half in (0, 1):
                hide = [j for j in range(len(q)) if j % 2 == half]
                rows.append(head + [opening.MASK if j % 2 == half else t for j, t in enumerate(q)] + tail); at.append((len(head), hide))
        def read(z, i):
            n, hide = at[i]
            lp = z[[n + j for j in hide]].float().log_softmax(-1)
            return float(sum(lp[k, q[j]] for k, j in enumerate(hide)))
        v = self.net.each(rows, read)
        return [round(v[2 * i] + v[2 * i + 1], 3) for i in range(len(say))]


def verdict(one, orders, judge):
    """the judgement s of every answer, as in SCOUT: the mean over the named checks of the log odds of Yes, each cut at the log odds of .999. list:m is one check, averaged over m reading orders before the cut.
    one: {check: log odds of every answer}; orders: for each reading order the log odds of every answer; judge: 'conditions+dialog+list:2' is SCOUT's own, 'conditions~+dialog~+list:2' the same in fewer calls"""
    cut, parts = lambda v: max(-CAP, min(CAP, v)), []
    for h in judge.split('+'):
        name, _, m = h.partition(':')
        parts.append([cut(sum(v) / len(v)) for v in zip(*orders[:int(m)])] if name == 'list' else [cut(v) for v in one[name]])
    return [sum(v) / len(parts) for v in zip(*parts)]


def formula(p, s, T=4., beta=2.5):
    """SCOUT's formula on complete answers: q in proportion to p^(1/T) e^(beta s). When every answer is one token long this is SCOUT itself"""
    x = [math.log(a) / T + beta * b for a, b in zip(p, s)]; top = max(x); e = [math.exp(v - top) for v in x]; total = sum(e)
    return [v / total for v in e]


def share(r, k=8, lam=0.):
    """q with r_a [(1 - q_a)^(k-1) + lam] = mu wherever q_a > 0: the largest sum of r_a [1 - (1 - q_a)^k + lam k q_a] / k"""
    lo, hi = 0., max(r) * (1 + lam)
    for _ in range(80):
        mu = (lo + hi) / 2
        q = [1 - min(1., max(0., mu / x - lam)) ** (1 / (k - 1)) if x > 0 else 0. for x in r]
        if sum(q) > 1: lo = mu
        else: hi = mu
    s = sum(q)
    return [x / s for x in q] if s > 0 else [1 / len(r)] * len(r)

"""OpenFirst: the first token of each draft comes from a table that is made before decoding, from the prompt alone. The eight drafts are independent: each has its own random number and none reads another.

    look      one sequence, the empty canvas: the model's own law of the first token (temperature 1). Options: its likeliest content tokens inside top-p .95, at most 16.
    finish    every option is completed by two greedy passes on 16 masks, the 8 likeliest first. If fewer than half of these end within 12 tokens, the request is open-ended: there is no finished answer to judge,
              the check is left out and the table is p^(1/4) of the 8 options.
    check     the model judges every completed answer in three ways: does it meet every condition; as a turn of a dialog, is it correct; in a list with the other answers (read in both directions), Yes or No.
    table     p^(1/4) x (geometric mean of the three odds)^2.5: the q that maximises 2.5 E_q[log-odds] - KL(q || p^(1/4)). With one option there is nothing to decide and the token keeps the reference law.
    write     step 1 writes the first token of every draft, whatever was drawn. A draft that the reference sampler ends right there keeps that stop, so the table never changes how often a text ends; all others draw from
              the table. Until the text ends, its first 16 cells are written one by one from the left and the other cell of each step comes from behind them.
              Everything else is LFstart2. All tokens after the first: temperature .6, top-p .95, as in every baseline.
    cost      a question has 256 (512) sequences, as in every baseline. What the table used is taken off the decoding steps, rounded up to whole steps of eight drafts.
"""
import math
import torch
from experiments.reach_dev.pool.lfcode import first, opening
from experiments.reach_dev.pool.lfcode.budget import Look

MOST, OPEN, LENGTH, SHOWN = 16, 8, 16, 12  # options; options of an open-ended request; masks used to complete an option; an answer this long has not ended
HEAT, POWER, CAP = 4., 2.5, 6.9  # 6.9: log-odds of .999
Q = 'Question: {q}\nProposed answer: {a}\n'
ASK = ([('user', Q + 'Check every condition in the question. Does the proposed answer meet all of them? Answer Yes or No.')], [('user', '{q}'), ('assistant', '{a}'), ('user', 'Is your answer correct? Answer Yes or No.')])
LIST = 'Question: {q}\nProposed answers:\n{a}\nFor each proposed answer, write its number and Yes if it is correct or No if it is not.'


class Table:
    """options of the first token, their weights, and the number of sequences used to find them"""
    def __init__(self, model, tok, question, prompt, n, heat=HEAT, power=POWER, check=True, bare=HEAT):
        from experiments.reach_dev.pool.m3plus.verdict import TAIL
        self.net, self.tok, self.dev, self.prompt, self.rows = Look.wrap(model), tok, model.device, list(prompt), 0
        self.q = question.replace(TAIL, '').strip().rstrip('.') + '.'
        z = self.run([self.prompt + [opening.MASK] * n])[0, len(prompt)].float()
        z[opening.MASK] = -torch.inf
        p, o = z.softmax(-1).topk(512)
        keep = [(t, w) for t, w, before in zip(o.tolist(), p.tolist(), (p.cumsum(0) - p).tolist()) if before < .95 and w > 0 and t not in opening.STOPS][:MOST]
        self.tokens, self.p, self.answers, self.odds, self.kind = [t for t, _ in keep], [w for _, w in keep], [], None, 'closed'
        if len(keep) < 2:
            self.tokens, self.kind = [], 'decided'
            return
        if check:
            self.answers = self.finish(self.tokens[:OPEN])
            if 2 * sum(len(a) < SHOWN for a in self.answers) < len(self.answers):
                self.tokens, self.p, self.kind, heat = self.tokens[:OPEN], self.p[:OPEN], 'open', bare
            else:
                self.answers += self.finish(self.tokens[OPEN:])
                self.odds = self.judge([self.tok.decode(a).strip().rstrip('.') or '-' for a in self.answers])
        w = torch.tensor(self.p, dtype=torch.float64).log() / heat + power * torch.tensor(self.odds or [0.] * len(self.p), dtype=torch.float64)
        self.w = w.softmax(0)

    def run(self, rows):
        self.rows += len(rows)
        return self.net(torch.tensor(rows, device=self.dev)).logits

    def finish(self, tokens):
        x = [[t] + [opening.MASK] * (LENGTH - 1) for t in tokens]
        for j in (1, 2):
            for b in range(0, len(x), 8):
                z = self.run([self.prompt + r for r in x[b:b + 8]])[:, len(self.prompt):].float()
                z[..., opening.MASK] = -torch.inf
                for r, best in zip(x[b:b + 8], z.argmax(-1).tolist()):
                    if j == 2:
                        r[:] = [v if t == opening.MASK else t for t, v in zip(r, best)]
                    elif r[0] not in opening.STOPS:
                        r[1] = best[1]
        return [r[:next((i for i, t in enumerate(r) if t in opening.STOPS), LENGTH)][:SHOWN] for r in x]

    def judge(self, say):
        """mean over the three checks of the log-odds of Yes, each cut at the log-odds of .999"""
        enc = lambda s: self.tok(s, add_special_tokens=False)['input_ids']
        chat = lambda turns: enc(self.tok.apply_chat_template([dict(role=r, content=c) for r, c in turns], tokenize=False, add_generation_prompt=True))
        yes, no = (sorted({t[0] for t in (enc(v) for v in (w, ' ' + w, w.lower(), ' ' + w.lower())) if len(t) == 1}) for w in ('Yes', 'No'))
        lean = lambda z: (z[..., yes].float().logsumexp(-1) - z[..., no].float().logsumexp(-1)).tolist()
        cut = lambda v: max(-CAP, min(CAP, v))
        total = [0.] * len(say)
        for turns in ASK:
            rows, same = [chat([(r, c.replace('{q}', self.q).replace('{a}', a)) for r, c in turns]) + [opening.MASK, opening.STOPS[0]] for a in say], {}
            for i, r in enumerate(rows):
                same.setdefault(len(r), []).append(i)
            for ix in same.values():  # the model takes no padding: one call for each length, at most eight sequences
                for b in range(0, len(ix), 8):
                    for i, v in zip(ix[b:b + 8], lean(self.run([rows[i] for i in ix[b:b + 8]])[:, -2])):
                        total[i] += cut(v)
        names, both = list(dict.fromkeys(say)), {}
        for part in (names, names[::-1]):
            row, at = chat([('user', LIST.replace('{q}', self.q).replace('{a}', '\n'.join(f'{k + 1}. {t}' for k, t in enumerate(part))))]), []
            for k in range(len(part)):
                row += enc(('\n' if k else '') + f'{k + 1}.')
                at.append(len(row))
                row += [opening.MASK]
            for t, v in zip(part, lean(self.run([row + [opening.STOPS[0]]])[0, at])):
                both[t] = both.get(t, 0.) + v / 2
        return [(v + cut(both[t])) / 3 for v, t in zip(total, say)]


class OpenFirst(first.First):
    def __init__(self, seen, generator, table, lead=16, host='lfstart2'):
        super().__init__(seen, generator, lead=lead, host=host)
        self.table, self.step, self.on = table, 0, [bool(table.tokens)] * opening.K  # on: this step still belongs to the table

    def tokens(self, original):
        def f(logits, **kw):
            out = original(logits, **kw)
            self.n, self.step = logits.shape[1], self.step + 1
            if self.step > 1 or not self.table.tokens:
                self.on = [False] * opening.K
                return out
            u = torch.rand(opening.K, generator=self.g, device=logits.device, dtype=torch.float64)
            t = torch.tensor(self.table.tokens, device=logits.device)
            i = torch.searchsorted(self.table.w.to(logits.device).cumsum(0), u, right=True).clamp_max(len(t) - 1)
            x0 = out['x0'].clone()
            stop = torch.isin(x0[:, 0], torch.tensor(opening.STOPS, device=x0.device))
            x0[:, 0] = torch.where(stop, x0[:, 0], t[i])
            out['x0'] = x0
            for name in ('raw', 'sample', 'rank'):
                out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
            q = out['sample_probs'][0, 0].double()
            q = q / q.sum()
            go = 1 - float(q[list(opening.STOPS)].sum())
            self.log = [[(0, a, len(t), round(float(q[a]) if s else go * float(self.table.w[j]), 4))] for a, j, s in zip(x0[:, 0].tolist(), i.tolist(), stop.tolist())]
            return out
        return f

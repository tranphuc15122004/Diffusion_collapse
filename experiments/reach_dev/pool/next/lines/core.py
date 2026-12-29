"""What only a diffusion model can read at the branch point, both from the prompt alone and before anything is written.

    lines     the canvas is laid out as K lines, one answer on each, all of them masked. One row shows the first token of every line at once. On a single line all right answers share one unit of probability; on K lines there
              are K units, and a line that comes after others leaves the usual first answer behind. The law of the first token is the mean over the K lines. An autoregressive model has to write the lines before the fifth
              to see the fifth. The width of a line is not known, so the mean is also taken over the widths 2 to 8. Control: the first line alone, which an autoregressive model can read as well.
    verdict   the self-check is written before the answer: the canvas holds 'Is your answer correct?' and the reply Yes behind the masked answer, and once more with No. By Bayes' rule
              log p(answer | question, Yes) - log p(answer | question, No) + the log odds of Yes behind a masked answer of this length is the log odds of Yes behind the answer. The same quantity as the
              usual check, read in the other order.

Nothing here is tuned and nothing reads a reference answer."""
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next import branch as B
from experiments.reach_dev.pool.next.backward.core import chances
K, WIDTHS = opening.K, range(2, 9)
MANY = '{q} Give eight different correct answers, one on each line. Only provide the answers without numbers, explanation or punctuation.'
MARK = '\u00a4\u00a4\u00a4'


class Root:
    """the model with another law of the first token on the empty canvas; every other row is read as it is"""
    def __init__(self, net, start, law): self.net, self.start, self.law = net, start, law
    def __call__(self, rows):
        z = self.net(rows)
        for r, row in enumerate(rows):
            if all(t == opening.MASK for t in row[self.start:]): z = z.clone(); z[r, self.start] = self.law.to(z)
        return z


def lines(net, ask):
    """(log law of the first token as the mean over all lines, the same for the first line alone). Ends of the text and of the line are no answer"""
    prompt, br = ask.chat([('user', MANY.replace('{q}', ask.q))]), ask.enc('\n'); assert len(br) == 1, 'the end of a line is not one token'
    rows = [prompt + (([opening.MASK] * w + br) * K)[:-1] + [opening.STOPS[-1]] for w in WIDTHS]
    def read(z, i):
        w = WIDTHS[i]; v = z[[len(prompt) + k * (w + 1) for k in range(K)]].float().clone(); v[:, [opening.MASK, *opening.STOPS, *br]] = -torch.inf; return v.softmax(-1)
    p = torch.stack(net.each(rows, read)).mean(0); return p.mean(0).log(), p[0].log()


def verdict(net, ask, answers):
    """for every answer (its tokens): the log chance of its tokens with Yes and with No written behind it, from the left, on a canvas as long as the answer, and the log odds of Yes while the answer is still masked"""
    text = ask.tok.apply_chat_template([dict(role='user', content=ask.q), dict(role='assistant', content=MARK), dict(role='user', content='Is your answer correct? Answer Yes or No.')], tokenize=False, add_generation_prompt=True)
    left, right = text.split(MARK); left, right = ask.enc(left), ask.enc(right); out = [[0., 0., 0.] for _ in answers]
    for n in sorted({len(a) for a in answers}):
        blank = round(float(ask.lean(net([left + [opening.MASK] * n + right + [opening.MASK, opening.STOPS[-1]]])[0, len(left) + n + len(right)])), 4)
        for j, a in enumerate(answers): out[j][2] = blank if len(a) == n else out[j][2]
        for side, word in enumerate(('Yes', 'No')):
            rows = {}
            for a in answers:
                if len(a) == n: [rows.setdefault(tuple(a[:i]), {}).setdefault(a[i]) for i in range(n)]
            keys = list(rows); got = chances(net, [left + list(p) + [opening.MASK] * (n - len(p)) + right + ask.enc(word) + [opening.STOPS[-1]] for p in keys], [[(len(left) + len(p), t) for t in rows[p]] for p in keys])
            table = {p: dict(zip(rows[p], v)) for p, v in zip(keys, got)}
            for j, a in enumerate(answers):
                if len(a) == n: out[j][side] = round(sum(table[tuple(a[:i])][a[i]] for i in range(n)), 4)
    return out

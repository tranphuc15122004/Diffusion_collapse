"""OpenFirst: write the first token of a draft first, and draw it by the model's own check instead of its confidence.

    list    one pass on the empty canvas gives the likely first tokens: top-p .95, at most 16.
    check   each is completed greedily, and the model is asked whether the completed answer meets every condition of the question: s = log P(Yes) - log P(No).
    open    q = softmax(4 s). Every draft draws its first token from q, on its own; any decoder writes the rest.

If most completions do not end, the request is open-ended and has no answer to check: s = 0, and all first tokens get equal shares.
"""
import torch

MOST, SHARP = 16, 4.  # first tokens listed, sharpness of the check
SPAN, SHORT = 16, 12  # masks used to complete a first token; an answer this long has not ended
ASK = 'Question: {q}\nProposed answer: {a}\nCheck every condition in the question. Does the proposed answer meet all of them? Answer Yes or No.'


class OpenFirst:
    """net(ids).logits[:, i] must be the law of token i. `rows` counts the sequences used."""

    def __init__(self, net, tok, question, prompt, cells, mask, stops):
        self.net, self.tok, self.prompt, self.mask, self.stops, self.rows = net, tok, list(prompt), mask, stops, 0
        law = self.look([self.prompt + [mask] * cells], len(prompt))[0]
        law[list(stops)] = -torch.inf
        p, t = law.softmax(-1).sort(descending=True)
        self.tokens = t[p.cumsum(0) - p < .95][:MOST].tolist()
        answers = self.finish()
        self.answers = [tok.decode(a).strip().rstrip('.') or '-' for a in answers]
        self.closed = 2 * sum(len(a) < SHORT for a in answers) >= len(answers)
        self.s = self.check(question) if self.closed else torch.zeros(len(answers))
        self.q = (SHARP * self.s).softmax(-1)

    def look(self, ids, at):
        """logits at the given cells, eight sequences at a time"""
        self.rows += len(ids)
        z = torch.cat([self.net(torch.tensor(ids[i:i + 8], device=self.net.device)).logits[:, at].float() for i in range(0, len(ids), 8)])
        z[..., self.mask] = -torch.inf
        return z

    def finish(self):
        """two greedy passes for each first token: its second token, then all the others at once"""
        n = len(self.prompt)
        x = [self.prompt + [v] + [self.mask] * (SPAN - 1) for v in self.tokens]
        for r, v in zip(x, self.look(x, n + 1).argmax(-1).tolist()):
            r[n + 1] = v
        full = [r[n:n + 2] + rest for r, rest in zip(x, self.look(x, slice(n + 2, n + SPAN)).argmax(-1).tolist())]
        return [a[:next((i for i, t in enumerate(a) if t in self.stops), SPAN)][:SHORT] for a in full]

    def check(self, question):
        ids = lambda text: self.tok(text, add_special_tokens=False)['input_ids']
        chat = lambda a: self.tok.apply_chat_template([dict(role='user', content=ASK.replace('{q}', question).replace('{a}', a))], tokenize=False, add_generation_prompt=True)
        yes, no = (sorted({t[0] for t in map(ids, (w, ' ' + w, w.lower(), ' ' + w.lower())) if len(t) == 1}) for w in ('Yes', 'No'))
        x, s = [ids(chat(a)) + [self.mask, self.stops[0]] for a in self.answers], torch.zeros(len(self.answers))
        for n in {len(r) for r in x}:  # the models take no padding: one call for each length
            k = [i for i, r in enumerate(x) if len(r) == n]
            z = self.look([x[i] for i in k], -2)
            s[k] = (z[:, yes].logsumexp(-1) - z[:, no].logsumexp(-1)).cpu()
        return s

    def draw(self, drafts, generator=None):
        return [self.tokens[i] for i in torch.multinomial(self.q, drafts, replacement=True, generator=generator).tolist()]


class Opened:
    """The tokenizer, but the prompts it hands to a decoder end with the first token of each draft, so no decoder has to be changed."""

    def __init__(self, tok, prompts):
        self.tok, self.prompts = tok, prompts

    def __call__(self, *_, **__):
        x = torch.tensor(self.prompts)
        return dict(input_ids=x, attention_mask=torch.ones_like(x))

    def __getattr__(self, name):
        return getattr(self.tok, name)

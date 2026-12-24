"""Self-verdict on the first answer token. Each draw reweights its OWN head law q by the model's answer to "is this correct?":
    q'(v) proportional to q(v)^a * P(yes | question, v),  v in the draw's nucleus.
Draws never look at each other. Only the first token is shown to the verifier; the rest of the answer is still masked.
"""
import torch

MASK, EOS, STOPS = 126336, 126081, (126081, 126348)
YES, NO = [8647, 9228, 13746], [4127, 2968, 4938]  # Yes/ Yes/yes and No/ No/no
ASK = 'Question: %s\nProposed answer: %s\nIs the proposed answer correct? Answer Yes or No.'
TAIL = ' Only provide the answer without explanation or punctuation.'


class Verdict:
    def __init__(self, model, tok, question, seen):
        self.model, self.seen, self.p, self.rows = model, seen, {s: .5 for s in STOPS}, 0
        enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
        core = question.replace(TAIL, '').strip().rstrip('.')
        # two sentinels that tokenize differently locate the slot without assuming how the tokenizer merges its neighbours
        a, b = (enc(tok.apply_chat_template([{'role': 'user', 'content': ASK % (core + '.', c)}], tokenize=False, add_generation_prompt=True))
                for c in ('\u241f', '\u2603'))
        i = next(k for k in range(len(a)) if a[k] != b[k])
        j = next(k for k in range(1, len(a)) if a[-k] != b[-k])
        while i and tok.decode(a[:i]).endswith((' ', '\ufffd')):  # the head token carries its own leading space
            i -= 1
        self.pre, self.post = a[:i], a[len(a) - j + 1:]

    def __call__(self, tokens):
        new = [t for t in tokens if t not in self.p]
        if new:
            keep = self.seen.get('x')
            x = torch.tensor([self.pre + [t] + [MASK] * 3 + self.post + [MASK, EOS] for t in new], device=self.model.device)
            for part, ids in zip(x.split(8), torch.tensor(new).split(8)):
                z = self.model(part).logits[:, -2].float()
                p = torch.sigmoid(z[:, YES].logsumexp(-1) - z[:, NO].logsumexp(-1))
                self.p.update(zip(ids.tolist(), p.tolist()))
            self.seen['x'], self.rows = keep, self.rows + len(new)
        return [self.p[t] for t in tokens]


def make_head(original, seen, generator, power, verdict=None):
    def f(logits, **kw):
        out = original(logits, **kw)
        masked = seen['x'][:, -logits.shape[1]:] == MASK
        if not masked[:, 0].any():
            return out
        x0 = out['x0'].clone()
        for k in torch.where(masked[:, 0])[0].tolist():
            q = out['sample_probs'][k, 0].float()
            v = torch.where(q > 0)[0]
            w = q[v].double() ** power
            if verdict is not None:
                w = w * torch.tensor(verdict(v.tolist()), dtype=w.dtype, device=w.device)
            x0[k, 0] = v[torch.multinomial(w / w.sum(), 1, generator=generator)[0]]
        out['x0'] = x0
        for name in ('raw', 'sample', 'rank'):
            out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
        return out
    return f

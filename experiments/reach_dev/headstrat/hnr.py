"""Head-only nucleus repulsion (HNR): the method under test (PREREG_HNR.md).

Only the answer head (generation position 0) is changed. Each draw samples its head from its own untilted head law
(T=0.6, top-p 0.95), restricted to that nucleus and tilted away from heads other draws already hold:
    q'_k(v) ∝ q_k(v) * exp(-g * c_k(v) / T),  v in nucleus_k,   g = 64/7 (Self-Repulsion's lambda/(K-1)),
c_k(v) = number of other draws whose committed head is v, including draws processed earlier in the same step (cascade)
when the commit set is predictable (strict_tpp: top-2 masked positions by max_prob). With g this large, draws take
distinct nucleus tokens until the nucleus is used up, then repeat in proportion to q. Tokens outside the nucleus are never
used, and positions >= 1 are untouched.
"""
import torch

MASK = 126336
G, T = 64.0 / 7, 0.6


def make_hnr(original, seen, generator, predict=True, per_step=2, soft=None, rho=0.0, cold_tail=False):
    """soft=None: the locked HNR penalty exp(-g*c/T). soft=a: q/(1+c)^a, the exploratory fallback.
    rho: only heads with q >= rho * max q are allowed (0 = whole nucleus, the locked HNR).
    cold_tail: once a draw's head is committed, its other positions take the most likely token."""
    def f(logits, **kw):
        out = original(logits, **kw)
        gen = seen['x'][:, -logits.shape[1]:]
        masked = gen == MASK
        if cold_tail and not masked[:, 0].all():
            done = ~masked[:, 0]
            out['x0'] = out['x0'].clone()
            out['x0'][done, 1:] = out['sample_probs'][done, 1:].argmax(-1)
            if not masked[:, 0].any():
                for name in ('raw', 'sample', 'rank'):
                    out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, out['x0'][..., None])[..., 0]
        if not masked[:, 0].any():
            return out
        q0 = out['sample_probs'][:, 0].float()  # untilted head law, already T=0.6 + top-p
        q0 = q0 * (q0 >= rho * q0.amax(-1, keepdim=True))
        picks = out['max_prob'].masked_fill(~masked, -torch.inf).topk(per_step, dim=-1).indices
        heads = gen[:, 0].clone()
        x0 = out['x0'].clone()
        for k in range(gen.shape[0]):
            if not masked[k, 0]:
                continue
            others = torch.cat([heads[:k], heads[k + 1:]])
            others = others[others != MASK]
            counts = torch.bincount(others, minlength=q0.shape[1]).float()
            w = q0[k] * (torch.exp(-G * counts / T) if soft is None else (1 + counts) ** -soft)
            if w.sum() <= 0:
                w = q0[k]
            x0[k, 0] = torch.multinomial(w / w.sum(), 1, generator=generator)[0]
            if predict and (picks[k] == 0).any():
                heads[k] = x0[k, 0]
        out['x0'] = x0
        for name in ('raw', 'sample', 'rank'):
            out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
        return out
    return f

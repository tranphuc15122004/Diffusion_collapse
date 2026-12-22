"""Self-Repulsion (Helcig & Jaggi, arXiv 2609.39560) as a wrapper around LLaDA candidate sampling.

Paper recipe, constants as published: logits l_k[j,v] -= g * c_k[j,v] before temperature, g = lambda/(K-1),
lambda = 64, c_k[j,v] = number of other paths whose canvas holds token v at position j (committed earlier, or
committed earlier in this step by a path processed before k: the cascade). Paths are processed in fixed order
0..K-1. Unmasking order is ranked by the untilted distribution. The penalty is active in the first 3/4 of steps.
Our protocol keeps top-p 0.95 (the paper does not use top-p).

Inside the wrapper the commit set of each path is predicted as the top `per_step` masked positions by the ranking
score (max_prob for strict_tpp). The prediction is checked against the realised order after each rollout.
"""
import torch

MASK = 126336
LAMBDA, SCOPE = 64.0, 0.75


def make_sr(original, seen, state, compute, per_step=2, steps=32, protect=None, generator=None, exempt=()):
    """state collects 'step' and predicted commits; compute = llada.compute_rank_distribution_probs.
    per_step=0: no within-step cascade (hosts whose commits max_prob does not predict). exempt: token ids never penalised."""
    def f(logits, **kw):
        out = original(logits, **kw)
        step = state.setdefault('step', 0)
        state['step'] = step + 1
        gen = seen['x'][:, -logits.shape[1]:]
        if protect is not None:
            out['max_prob'] = protect(out['max_prob'], gen)
        masked = gen == MASK
        score = out['max_prob'].masked_fill(~masked, -torch.inf)
        picks = score.topk(per_step, dim=-1).indices  # predicted commits per path
        state.setdefault('pred', []).append(picks.cpu())
        if step >= int(SCOPE * steps):
            return out
        k_paths = logits.shape[0]
        g = LAMBDA / (k_paths - 1)
        canvas = gen.clone()
        x0 = out['x0'].clone()
        for k in range(k_paths):
            others = torch.cat([canvas[:k], canvas[k + 1:]])  # (K-1, L)
            counts = torch.zeros_like(logits[k], dtype=torch.float32)  # (L, V)
            ok = others != MASK
            if ok.any():
                pos = torch.arange(others.shape[1], device=others.device).expand_as(others)[ok]
                counts.index_put_((pos, others[ok]), torch.ones_like(pos, dtype=torch.float32), accumulate=True)
            if exempt:
                counts[:, list(exempt)] = 0
            tilted = logits[k].float() - g * counts
            sample_probs, _ = compute(tilted[None], temperature=kw['temperature'], top_p=kw['top_p'],
                                      rank_temperature=kw.get('rank_temperature'),
                                      rank_apply_top_p=kw.get('rank_apply_top_p', True))
            draw = torch.multinomial(sample_probs[0], 1, generator=generator)[:, 0]
            row = masked[k]
            x0[k, row] = draw[row]
            commit = picks[k][masked[k, picks[k]]]
            canvas[k, commit] = x0[k, commit]  # later paths see this path's commits of this step
        out['x0'] = x0
        for name in ('raw', 'sample', 'rank'):
            out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
        return out
    return f

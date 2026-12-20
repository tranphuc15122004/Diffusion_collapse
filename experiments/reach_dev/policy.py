"""DEV-only, one intervention on a still masked lead. Reuses v2 conditional DP."""
import torch


def remember(probs, lex_mask):
    """O(8L) state retained per draw, in absolute canvas coordinates."""
    values, ids = (probs * lex_mask).topk(min(8, probs.shape[-1]), dim=-1)
    return values, ids


def score(probs, past):
    values, ids = past
    shared = torch.minimum(values, probs.gather(-1, ids)).double()
    # Ordered distinct pairs, without subtracting close second moments.
    return 2 * (shared[..., 1:] * shared.cumsum(-1)[..., :-1]).sum(-1)


def project(pi, b, a, c, rbar, rexact):
    """All inputs [batch, feasible leads], float64. Return q and achieved gain.

    Maximize expected b over the union of segments from pi to individual leads,
    under the v2 hard budgets. No cost term for paying KL twice.
    """
    def mean(x):
        return (pi * x).sum(-1, keepdim=True)

    hi = torch.full_like(pi, 0.25)
    for slope, budget in ((mean(a)-a, 0.05*mean(a)), (mean(c)-c, 0.15),
                          (rbar-mean(rbar), 0.01), (rexact-mean(rexact), 0.01)):
        hi = torch.where(slope > 0, torch.minimum(hi, budget/slope.clamp_min(1e-300)), hi)
    lo = torch.zeros_like(pi)
    for _ in range(32):
        w = (lo+hi)/2
        p = pi + w*(1-pi)
        kl = p*(p.log()-pi.log()) + (1-p)*torch.log1p(-w)
        ok = (pi > 0) & (kl <= 0.75)
        lo, hi = torch.where(ok, w, lo), torch.where(ok, hi, w)
    gains = lo*(b-mean(b))
    gain, j = gains.max(-1, keepdim=True)
    w = torch.where(gain >= 0.005, lo.gather(1, j), 0.)
    q = ((1-w)*pi).scatter_add(1, j, w)
    return q, (w*(b.gather(1, j)-mean(b))).squeeze(1)

"""Toy check: how decoding order and token temperature distort answer length in an EOS-padded dLLM.

CPU only, numpy only: `python3 scripts/toy_order_temperature.py`

Model: a canvas of L positions. Position i (1..L) holds a stop token iff i >= B, where B (first stop) is
drawn from a known length distribution; otherwise one of K equally likely content tokens. The "model" returns
the EXACT conditional given every committed token, so any length distortion is caused by the decoder alone.

This says nothing about how well a real model is calibrated; it isolates what the sampling rule does.
"""

import numpy as np

L, N = 64, 20000
GRID = np.arange(1, L + 1)


def lognormal_lengths():
    pmf = np.exp(-0.5 * ((np.log(GRID) - np.log(28)) / 0.55) ** 2) / GRID
    return pmf / pmf.sum()


def bimodal_lengths():
    pmf = np.zeros(L)
    pmf[7:11] = 0.125
    pmf[34:56] = 0.5 / 22
    return pmf / pmf.sum()


def coupled(p, K, T, top_p):
    """Standard sampler: temperature and top-p over the whole vocabulary (stop + K content tokens)."""
    a, b = p ** (1 / T), ((1 - p) / K) ** (1 / T)
    q_stop = a / (a + K * b)
    q_tok = b / (a + K * b)
    if top_p >= 1:
        return q_stop, q_tok, np.full(p.shape, K)
    safe = np.maximum(q_tok, 1e-300)
    stop_first = q_stop >= q_tok
    # Stop ranked first: keep it, then content tokens until the cumulative mass passes top_p.
    n1 = np.where(q_stop > top_p, 0, np.minimum(K, np.floor((top_p - q_stop) / safe) + 1))
    mass1 = q_stop + n1 * q_tok
    # Content ranked first: the stop token survives only if all content mass is still <= top_p.
    keep_stop = K * q_tok <= top_p
    n2 = np.where(keep_stop, K, np.minimum(K, np.floor(top_p / safe) + 1))
    mass2 = n2 * q_tok + np.where(keep_stop, q_stop, 0.0)
    n = np.where(stop_first, n1, n2)
    mass = np.where(stop_first, mass1, mass2)
    out_stop = np.where(stop_first, q_stop, np.where(keep_stop, q_stop, 0.0)) / mass
    out_tok = np.where(n > 0, (n * q_tok / mass) / np.maximum(n, 1), 0.0)
    return out_stop, out_tok, n


def stop_exact(p, K, T, top_p):
    """Proposed: stop keeps its raw probability; temperature/top-p act only inside the content tokens."""
    n = np.full(p.shape, min(K, int(np.floor(top_p * K)) + 1))
    return p.copy(), (1 - p) / n, n


def run(pmf, order, sampler, K=20, T=0.6, top_p=0.95, stop_only_at_frontier=False, seed=0):
    """Return (mean length, P(length < 16), total-variation distance to the model's own lengths)."""
    rng = np.random.default_rng(seed)
    cdf = np.concatenate([[0.0], np.cumsum(pmf)])
    lo, hi = np.zeros(N, int), np.full(N, L)  # first stop B lies in (lo, hi]
    masked, rows = np.ones((N, L), bool), np.arange(N)
    for _ in range(L):
        p = np.clip((cdf[GRID][None, :] - cdf[lo][:, None]) / (cdf[hi] - cdf[lo])[:, None], 0, 1)
        p = np.where(GRID[None, :] >= hi[:, None], 1.0, np.where(GRID[None, :] <= lo[:, None], 0.0, p))
        front = masked.argmax(1)
        q_stop, q_tok, n_tok = sampler(p, K, T, top_p)
        if stop_only_at_frontier:
            beyond = np.ones((N, L), bool)
            beyond[rows, front] = False
            q_stop = np.where(beyond & (p < 1), 0.0, q_stop)
        draws_stop = rng.random((N, L)) < q_stop
        tie = rng.random((N, L)) * 1e-9
        if order == "ltr":
            j = front
        elif order == "random":
            j = np.where(masked, rng.random((N, L)), -1.0).argmax(1)
        elif order == "entropy":  # position score does not look at the drawn token
            with np.errstate(divide="ignore", invalid="ignore"):
                h = -(np.where(q_stop > 0, q_stop * np.log(q_stop), 0.0)
                      + np.where(q_tok > 0, n_tok * q_tok * np.log(q_tok), 0.0))
            j = np.where(masked, tie - h, -np.inf).argmax(1)
        elif order == "lcr":  # the project's maskgit_plus: score = probability of the drawn token
            j = np.where(masked, np.where(draws_stop, q_stop, q_tok) + tie, -np.inf).argmax(1)
        else:
            raise ValueError(order)
        stop, pos = draws_stop[rows, j], j + 1
        hi = np.where(stop & (pos < hi), pos, hi)
        lo = np.where(~stop & (pos > lo) & (pos < hi), pos, lo)
        masked[rows, j] = False
    found = np.bincount(hi, minlength=L + 1)[1:] / N
    return hi.mean(), (hi < 16).mean(), 0.5 * np.abs(found - pmf).sum()


def table(title, pmf, rows):
    print(f"\n== {title} | model's own lengths: mean={(GRID * pmf).sum():.1f}, P<16={pmf[GRID < 16].sum():.3f}")
    for name, kwargs in rows:
        mean, short, tv = run(pmf, **kwargs)
        print(f"  {name:38s} mean={mean:5.1f}  P<16={short:.3f}  TV={tv:.3f}")


def main():
    orders = ("ltr", "random", "entropy", "lcr")
    base = lognormal_lengths()
    table("T=1, no top-p (exact sampling)", base,
          [(o, dict(order=o, sampler=coupled, T=1.0, top_p=1.0)) for o in orders])
    table("T=0.6, top-p=0.95 over stop+content (project default)", base,
          [(o, dict(order=o, sampler=coupled)) for o in orders])
    table("T=0.6 on content only, stop drawn at T=1", base,
          [(o, dict(order=o, sampler=stop_exact)) for o in orders])
    table("stop allowed only at the frontier, T=0.6", base,
          [(o, dict(order=o, sampler=coupled, stop_only_at_frontier=True)) for o in ("entropy", "lcr")])
    for label, pmf, K in (("K=1", base, 1), ("K=200", base, 200), ("bimodal lengths", bimodal_lengths(), 20)):
        table(f"robustness: {label}", pmf, [
            (f"{o} {name}", dict(order=o, sampler=s, K=K))
            for o in ("ltr", "random", "entropy")
            for name, s in (("default", coupled), ("stop-exact", stop_exact))
        ])


if __name__ == "__main__":
    main()

"""Compares laws on lists and judgements that are already stored, for all questions at once. Used by choose.py (half A) and b200/score.py (half B). Nothing here reads a test question."""
import numpy as np
K = 8
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -40, 40)))


class Lists:
    """the candidates of many questions side by side. g: for each question the number of the right answer behind each candidate, -1 if it is wrong"""
    def __init__(self, g):
        self.n, self.a = len(g), max(1, max(map(len, g))); self.on = np.zeros((self.n, self.a), bool); names = []
        for i, v in enumerate(g):
            self.on[i, :len(v)] = True; ids = {x: k for k, x in enumerate(dict.fromkeys(int(y) for y in v if y >= 0))}; names.append([ids.get(int(y), -1) for y in v])
        self.m = max(1, max((max(v, default=-1) for v in names)) + 1); self.hot = np.zeros((self.n, self.a, self.m))
        for i, v in enumerate(names):
            for j, x in enumerate(v):
                if x >= 0: self.hot[i, j, x] = 1.
        self.right = self.hot.sum(-1) > 0

    def pad(self, rows, fill=-np.inf):
        out = np.full((self.n, self.a), fill)
        for i, v in enumerate(rows): out[i, :len(v)] = v
        return out

    def value(self, q):
        """per question: expected accuracy in points, expected number of different right answers in K independent drafts"""
        mass = (q[:, None] @ self.hot)[:, 0]
        return 100 * mass.sum(1), (1 - (1 - np.minimum(mass, 1)) ** K).sum(1)

    def soft(self, x):
        """q proportional to exp(x)"""
        x = np.where(self.on, x, -np.inf); x = x - x.max(1, keepdims=True); e = np.exp(x)
        return e / e.sum(1, keepdims=True)

    def cover(self, r, lam=0., k=K):
        """the q with the largest sum of r [1 - (1-q)^k] + lam k r q"""
        r = np.where(self.on, np.maximum(r, 1e-30), 0.); lo, hi = np.zeros((self.n, 1)), r.max(1, keepdims=True) * (1 + lam); safe = np.where(self.on, r, 1.)
        if k == 1:
            q = (r == r.max(1, keepdims=True)) * 1.; return q / q.sum(1, keepdims=True)
        for _ in range(50):
            mu = (lo + hi) / 2; q = np.where(self.on, 1 - np.clip(mu / safe - lam, 0, 1) ** (1 / (k - 1)), 0.); big = q.sum(1, keepdims=True) > 1
            lo, hi = np.where(big, mu, lo), np.where(big, hi, mu)
        return q / q.sum(1, keepdims=True)


    def bar(self, s, gamma):
        """q = max(0, 1 - exp(-gamma (s - s*))), s* so that the chances add up to one: the coverage law when the chance of being right grows as exp(beta s), gamma = beta / (K - 1)"""
        s = np.where(self.on, s, -np.inf); top = s.max(1, keepdims=True); lo, hi = top - 60 / gamma, top.copy()
        for _ in range(60):
            mid = (lo + hi) / 2; q = np.where(self.on, np.maximum(0, 1 - np.exp(-gamma * np.maximum(s - mid, 0))), 0.); big = q.sum(1, keepdims=True) > 1
            lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
        q = np.where(q.sum(1, keepdims=True) > 1e-9, q, (s == top) * 1.); return q / q.sum(1, keepdims=True)


def fit(features, right, weight, ridge=1e-3, steps=60):
    """logistic regression by Newton steps: the chance of being right given the features; the last coefficient is the constant. weight: every question counts the same"""
    x = np.column_stack([*features, np.ones(len(right))]); w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = sig(x @ w); g = x.T @ (weight * (right - p)) - ridge * np.r_[w[:-1], 0]; h = (x * (weight * p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(w)); w = w + np.linalg.solve(h, g)
    return w


if __name__ == '__main__':  # checks on made-up lists
    rng = np.random.default_rng(1); g = [rng.integers(-3, 6, rng.integers(3, 12)) for _ in range(40)]; L = Lists(g); r = L.pad([rng.uniform(.05, .95, len(v)) for v in g], 0.)
    for lam in (0, .5):
        q = L.cover(r, lam); f = lambda q: (np.where(L.on, r, 0) * (1 - (1 - q) ** K + lam * K * q)).sum(1); best = f(q)
        for s in (.003, .03, .3):
            z = np.abs(q + rng.normal(0, s, q.shape) * L.on * ((q > 0) | (s > .01))); assert (best >= f(z / z.sum(1, keepdims=True)) - 1e-9).all()
        assert np.allclose(q.sum(1), 1)
    x = L.pad([rng.normal(0, 2, len(v)) for v in g], 0.); one = L.on.sum(1) == 1
    for beta in (.7, 2.5):
        a, b = L.bar(x, beta / (K - 1)), L.cover(np.where(L.on, np.exp(beta * (x - np.where(L.on, x, -99).max(1, keepdims=True))), 0.), 0.); assert np.allclose(a[~one], b[~one], atol=2e-3), np.abs(a - b)[~one].max()
    draws = np.array([[rng.choice(L.a, p=q[i]) for _ in range(K)] for i in range(L.n) for _ in range(400)]).reshape(L.n, 400, K); a, d = L.value(q)
    ids = np.where(L.right, L.hot.argmax(-1), -1); seen = np.array([[np.mean([ids[i][j] >= 0 for j in t]) * 100, len({ids[i][j] for j in t} - {-1})] for i in range(L.n) for t in draws[i]]).reshape(L.n, 400, 2).mean(1)
    print('expected against drawn: accuracy', a.mean().round(2), seen[:, 0].mean().round(2), '| different answers', d.mean().round(3), seen[:, 1].mean().round(3)); assert abs(a.mean() - seen[:, 0].mean()) < 1 and abs(d.mean() - seen[:, 1].mean()) < .03
    x = rng.normal(size=4000); y = rng.random(4000) < sig(2 * x - 1); print('regression finds 2 and -1:', fit([x], y, np.ones(4000)).round(2))

import torch, run
N = 40000
def draws(strat, step, seed):
    return run.uniforms(seed, step, 8 if not K else K, 3, strat, 'cpu')
# 1) marginals and the bound for a non-contiguous set at the head token
K = 8
q = torch.tensor([.05, .4, .05, .4, .1], dtype=torch.float64).expand(8, 3, 5)
for strat in (False, True):
    X = torch.stack([run.inverse_cdf(q, run.uniforms(s, 0, 8, 3, strat, 'cpu')) for s in range(N)])
    marg = torch.bincount(X[:, :, 0].flatten(), minlength=5).double() / (N * 8)
    hit = ((X[:, :, 0] == 0) | (X[:, :, 0] == 2)).any(1).double().mean().item()
    print('strat' if strat else 'iid  ', 'marginal', [round(v, 3) for v in marg.tolist()], 'P(set)', round(hit, 3))
print('iid theory', round(1 - .9 ** 8, 3))
# 2) two-step counterexample, K=2: head token a/b, then success depends on a second draw and the branch
for strat in (False, True):
    hits = 0
    for s in range(N):
        a = run.uniforms(s, 0, 2, 3, strat, 'cpu')[:, 0] < .5
        low = run.uniforms(s, 1, 2, 3, strat, 'cpu')[:, 1] < .5
        hits += bool((a == low).any())
    print('two-step', 'strat' if strat else 'iid  ', round(hits / N, 3), '(iid theory 0.75)')

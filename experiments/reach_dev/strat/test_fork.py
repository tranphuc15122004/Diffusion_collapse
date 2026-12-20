import torch, run
g = torch.full((4, 6), run.MASK); mp = torch.tensor([[.2, .9, .8, .7, .1, .3]] * 4)
g[1, 2] = 99              # a non-stop token already revealed
g[2, 0] = 7               # head already revealed
mp2 = mp.clone(); mp2[3, 0] = .85  # head already among the two selected
out, ok = run.fork_at_head(mp2, g, [7, 8])
sel = out.masked_fill(g != run.MASK, -torch.inf).topk(2).indices
print('eligible', ok.tolist(), 'selected', sel.tolist())
assert ok.tolist() == [True, False, False, False] and sorted(sel[0].tolist()) == [0, 1]

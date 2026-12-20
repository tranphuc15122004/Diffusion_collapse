"""Streaming cumulative intervention probability for a persistent lexical prefix.
The branch selector sees pre-action statistics only. No outcomes or labels.
"""
import torch


class Record:
    def __init__(self, spec):
        self.spec = spec
        self.drift = []
        self.spent = None

    def step(self, valid, left, tv, overlap, current, peak, gap):
        s = self.spec
        t = len(self.drift)
        w = s['window']
        assert 1 <= w <= 8 and 0 <= s['budget'] < 1
        self.drift.append(tv)
        if self.spent is None:
            self.spent = torch.zeros_like(overlap)
        if t < max(w-1, s['start']) or t >= s.get('end', 8):
            return torch.zeros_like(overlap)
        # left == 0 implies that all earlier measurements refer to slot 0.
        # For w>=2, the last transition is already accounted for in overlap.
        mass = current if w == 1 else overlap - sum(self.drift[t-w+2:t])
        mass = mass.clamp(0, 1)
        score = 1 - (1-mass)**s['copies']
        if s.get('weight') == 'peak':
            score = score * (4 * peak * (1-peak)).clamp(0,1)
        elif s.get('weight') == 'margin':
            score = score * (1-gap).clamp(0,1)
        else:
            assert s.get('weight') is None
        target = s['budget'] * score * (valid.bool() & (left == 0))
        if s.get('repeated', False):
            # Matched instantaneous score without record suppression.
            z = torch.minimum(target, ((s['budget']-self.spent)/(1-self.spent)).clamp_min(0))
        else:
            z = (target-self.spent).clamp_min(0)/(1-self.spent)
        self.spent = self.spent + (1-self.spent)*z
        return z


def decide(stats, spec):
    x = torch.as_tensor(stats, dtype=torch.float64)
    assert x.shape == (8,8,73) and torch.isfinite(x).all()
    policy = Record(spec)
    fired = torch.full((8,),-1,dtype=torch.long)
    for i,state in enumerate(x):
        u,valid,left,gap,_,tv,peak = state[:,:7].unbind(1)
        z = policy.step(valid.bool() & (fired<0),left,tv,state[:,42:].sum(1),
                        state[:,10:41].sum(1),peak,gap)
        assert (z>=0).all() and (z<=1).all()
        fired[u<z] = i
    assert policy.spent.max() <= spec['budget']+1e-9
    return dict(times=fired.tolist(),budget_used=policy.spent.tolist(),solver_gap=0.)


def recompose(row, spec):
    out = {k:row[k] for k in ['id','seed','revision','item_seed','gold_count','nfe']}
    out['replay'] = decide(row['stats'],spec)
    for key in ['ids','texts','groups','order']:
        out[key] = [row['branches'][str(t)][key][j] for j,t in enumerate(out['replay']['times'])]
    return out

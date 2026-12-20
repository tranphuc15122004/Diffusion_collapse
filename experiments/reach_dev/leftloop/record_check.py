"""Run only on Colab. Independent checks for the overlap bound and stopping law."""
import json, torch
from pathlib import Path
from .record import Record, decide

torch.set_num_threads(1)
torch.manual_seed(40217)
# Distributions with correlated temporal movement and changing top sets.
p=torch.rand(8,2048,40,dtype=torch.double)
for i in range(1,8):
    p[i] = .75*p[i-1]+.25*p[i]
p = p/p.sum(-1,keepdim=True)
tv = (p[1:]-p[:-1]).abs().sum(-1)/2
worst=0.
checks=0
for w in range(1,9):
    r=Record(dict(window=w,copies=1,start=0,budget=.9))
    prob=torch.zeros(2048,dtype=torch.double)
    seen=prob.clone()
    for t in range(8):
        ix=p[t].topk(32).indices[:,1:]
        cur=p[t].gather(1,ix).sum(1)
        adj=torch.minimum(p[t],p[max(t-1,0)]).gather(1,ix).sum(1)
        drift=tv[t-1] if t else torch.zeros_like(cur)
        z=r.step(torch.ones_like(cur),torch.zeros_like(cur),drift,adj,cur,None,None)
        if t>=w-1:
            true_mass=p[t-w+1:t+1].amin(0).gather(1,ix).sum(1)
            bound=cur if w==1 else (adj-tv[t-w+1:t-1].sum(0)).clamp_min(0)
            assert torch.all(bound <= true_mass + 1e-12)
            seen=torch.maximum(seen,.9*bound)
            checks += len(cur)
        prob=prob+(1-prob)*z
        worst=max(worst,(prob-seen).abs().max().item())
assert worst<1e-12
root=Path('lf19')
dev=json.loads((Path(__file__).parent/'targets12_design.json').read_text())
checked=0
for fp in sorted((root/'bank404/records').glob('*.json')):
    row=json.loads(fp.read_text())
    for group in dev['families'].values():
        for h in group.values():
            spec={**dev['base'],**h}
            a=decide(row['stats'],spec)
            # An independent scalar reconstruction on each observed stream.
            for j in range(8):
                hist=[f[j] for f in row['stats']]
                w=spec['window']
                spent=0.
                fire=-1
                for t in range(max(w-1,spec['start']),8):
                    v=hist[t]
                    if not v[1] or v[2]!=0:continue
                    mass=sum(v[10:41]) if w==1 else sum(v[42:])-sum(hist[k][5] for k in range(t-w+2,t))
                    target=spec['budget']*(1-(1-min(1,max(0,mass)))**spec['copies'])
                    next_spent=min(spec['budget'],spent+(1-spent)*target) if spec.get('repeated') else max(spent,target)
                    if v[0]*(1-spent)<next_spent-spent:
                        fire=t
                        break
                    spent=next_spent
                assert a['times'][j]==fire
                checked+=1
result=dict(bound_checks=checks,worst_cdf_error=worst,scalar_checks=checked)
assert checked==7920
(root/'record_checks.json').write_text(json.dumps(result,indent=2))
print(result)

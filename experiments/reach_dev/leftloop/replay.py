"""Evaluate a first-deviation policy on logged Det states, without seeing outcomes."""
import torch
from .paired_action import choose_probability

def decide(stats,s):
    data=torch.tensor(stats,dtype=torch.float64)
    assert data.shape==(8,8,73)
    u,valid,left,gap,dep,tv,m,gl,ga=data[:,:,:9].unbind(2)
    cur,hist=data[:,:,9:41],data[:,:,41:73]
    h=hist if s.get('persistent',True) else cur
    alt=h[:,:,1:]
    c=s.get('price',.25)*gap+s.get('rho',1.)*dep
    t=torch.arange(8)[:,None]
    ok=valid.bool() & (t>=s.get('start',0)) & (t<s.get('end',8))
    if s.get('prefix',False):ok &= left==0
    ok &= (tv<=s.get('tv_max',1.01)) & (m<s.get('m_max',1.01))
    if 'gap_max' in s:ok &= gap<=s['gap_max']
    if 'mass_min' in s:ok &= alt.sum(-1)>=s['mass_min']
    if 'tv_fee' in s:c=c+s['tv_fee']*tv
    if 'max_alt' in s:alt=alt[:,:,:s['max_alt']]
    cap=torch.full_like(c,s.get('cap',.24))*ok
    if s.get('flat'):
        z=cap;err=torch.zeros_like(cap)
    else:
        z,err=choose_probability(alt,c[:,:,None],cap[:,:,None],s.get('lam',1.),s.get('marks',8))
        z=z.squeeze(-1)
    surv=torch.ones(8,dtype=torch.float64)
    fired=torch.full((8,),-1,dtype=torch.long)
    for i in range(8):
        zt=torch.minimum(z[i],(1-(1-s['budget'])/surv).clamp(min=0))*(fired<0)
        fired[u[i]<zt]=i
        surv*=1-zt
    assert (1-surv).max()<=s['budget']+1e-9 and err.max()<1e-6
    return dict(times=fired.tolist(),budget_used=(1-surv).tolist(),solver_gap=err.max().item())

def recompose(row,s):
    out={k:row[k] for k in ['id','seed','revision','item_seed','gold_count','nfe']}
    out['replay']=decide(row['stats'],s)
    times=out['replay']['times']
    for k in ['ids','texts','groups','order']:
        out[k]=[row['branches'][str(t)][k][j] for j,t in enumerate(times)]
    return out

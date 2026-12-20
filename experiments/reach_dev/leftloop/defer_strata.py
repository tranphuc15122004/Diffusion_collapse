"""Explain observed and conditional paired differences by the same deadline criterion."""
import csv,tarfile
from pathlib import Path
import numpy as np
from .defer_diagnostic import dataset,extract,first,law
from .fused_metrics import metrics,exact,lower,groups,hits
dst=Path('concentration404')
d=dataset()
u,raw,_=extract(d)
stats=np.stack([x[1] for x in d])
mass=stats[:,2,:,42:].sum(-1)
assert np.all(mass==mass[:,:1])
strong=mass[:,0]>=.5
assert (stats[:,2,:,1]==1).all() and (stats[:,2,:,2]==0).all()
a=np.load(dst/'scores.npz')
obs=a['obs'];pred=a['pred'];refs=a['refs']
rows=[]
for s,sel in [('above',strong),('below',~strong)]:
    for i in [0,118,119]:
        o=obs[i,sel];p=pred[i,sel]
        rows.append(dict(stratum=s,count=int(sel.sum()),i=i,changed=o[:,6].sum(),rescued=o[:,7].sum(),lost=o[:,8].sum(),
                         dAccDet=12.5*(o[:,0]-refs[sel,0]).mean(),dRTLC=(o[:,1]-refs[sel,2]).mean(),dEHEGI=o[:,2].mean(),
                         expected_dAccDet=12.5*(p[:,0]-refs[sel,0]).mean(),expected_dRTLC=(p[:,1]-refs[sel,2]).mean(),
                         expected_dEHEGI=p[:,2].mean(),expected_lost=p[:,4].sum()))
with (dst/'strata.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
for r in rows:print(r['stratum'],r['i'],[round(float(x),3) for x in list(r.values())[3:]])
# Paired stability of the early multiplier at a fixed majority threshold.
rng=np.random.default_rng(42871)
uu=rng.random((30,4096,1,8))
rows=[]
for rate in [0.,.25,.5,.75,1.]:
    q=raw.copy()
    q[:,:2]*=rate
    q[:,2]=.9*(mass>=.5)
    w,z=law(q);act=first(z,u)
    draws=np.zeros((4096,30,3));vs=[]
    for j,(_,_,y,b,gold,_lead) in enumerate(d):
        branch=(uu[j]>w[j].cumsum(0)[None,:-1]).sum(1)
        g=y[branch,np.arange(8)]
        draws[:,j]=metrics(g,b['egi'],y[0])[:,:3]
        draws[:,j,1]*=100/gold
        reference=y[first(a['z'][0,j],u[j]),np.arange(8)]
        cand=y[act[j],np.arange(8)]
        vs.append(metrics(cand[None,:],reference,b['egi'])[0,2])
    lo=lower(draws[:,:,0]-refs[:,0],12.5/30)
    a3=(lo>=-3)&(draws[:,:,1].mean(1)>refs[:,1].mean())
    rec=draws[:,:,1].mean(1)>refs[:,2].mean()+1e-10
    eh=draws[:,:,2].mean(1)>1e-10
    rows.append(dict(rate=rate,passed=int((a3&rec&eh).sum()),a3=int(a3.sum()),rec=int(rec.sum()),eh=int(eh.sum()),directEH=np.mean(vs)))
with (dst/'early_rate.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
print(rows)
with tarfile.open('concentration404.tgz','w:gz') as f:f.add(dst)

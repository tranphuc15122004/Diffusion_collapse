"""Diagnostic neighborhood, kept separate from the primary 192-setting search."""
import csv,tarfile,json
from pathlib import Path
import numpy as np
import torch
from .defer_majority import majority_step, CODE
from .defer_diagnostic import dataset,extract,law,first
from .fused_metrics import metrics,exact,lower,groups,hits,draws
dst=Path('concentration404')
grid=np.load(dst/'scores.npz')
data=dataset()
u,raw,_=extract(data)
stats=np.stack([r[1] for r in data])
mass=stats[:,2,:,42:].sum(-1)
elig=(stats[:,2,:,1]>0)&(stats[:,2,:,2]==0)
settings=[(cut,rate) for cut in [.45,.475,.50,.525,.55] for rate in [0.,.25,.5,.75,1.]]
q=np.tile(raw,(len(settings),1,1,1))
for k,(cut,rate) in enumerate(settings):
    q[k,:,:2]*=rate
    q[k,:,2]=.90*((mass>=cut)&elig)
w,z=law(q)
idx=settings.index((.5,.5))
assert np.allclose(z[idx],grid['z'][118],atol=1e-12,rtol=0)
# Separately validate the streaming step for the frozen finalist on cached path stats.
spent=torch.zeros((30,8),dtype=torch.double)
for s,t in enumerate([1,2,7]):
    frame=torch.tensor(stats[:,s])
    step,spent=majority_step(CODE,t,frame[:,:,1],frame[:,:,2],None,None,None,None,
                              frame[:,:,42:].sum(-1),torch.tensor(raw[:,s]),spent)
    assert np.allclose(step.numpy(),z[idx,:,s],rtol=0,atol=1e-12)
fire=first(z,u)
refs=grid['refs']
ours=np.zeros((len(settings),30,3));ex=np.zeros_like(ours)
direct={}
original={}
for j,(qid,_,y,b,gold,lead) in enumerate(data):
    cand=y[fire[:,j],np.arange(8)]
    ctrl=y[first(grid['z'][0,j],u[j]),np.arange(8)]
    assert np.array_equal(ctrl,[-1 if v is None else int(v) for v in lead['groups']])
    ours[:,j]=metrics(cand,b['egi'],ctrl)[:,:3]
    ours[:,j,1]*=100/gold
    ex[:,j]=exact(w[:,j],y,b['egi'])
    ex[:,j,1]*=100/gold
    for name,g in {**b,'DeferredLeft':ctrl}.items():
        ref=metrics(cand[idx:idx+1],g,ctrl)[0]
        direct.setdefault(name,[]).append([(ref[0]-hits(g))*12.5,(ref[1]-groups(g))*100/gold,ref[2]])
        if name!='DeferredLeft':
            base=metrics(ctrl[None,:],g,ctrl)[0]
            original.setdefault(name,[]).append([(base[0]-hits(g))*12.5,(base[1]-groups(g))*100/gold,base[2],
                                                   hits(g)*12.5,groups(g)*100/gold])
assert np.allclose(ours[idx],grid['obs'][118,:,:3]) and np.allclose(ex[idx],grid['pred'][118,:,:3])
lo=lower(ours[:,:,0]-refs[:,0],12.5/30)
def save(name,rows):
    with (dst/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
rows=[]
for k,(cut,rate) in enumerate(settings):
    m=ours[k].mean(0);p=ex[k].mean(0)
    t=refs[:,2].mean()
    rows.append(dict(cut=cut,rate=rate,acc=m[0]*12.5,rec=m[1],eh=m[2],lo=lo[k],
       gate=lo[k]>=-3 and m[1]>t and m[2]>1e-10, expAcc=p[0]*12.5,expRec=p[1],expEH=p[2],
       positive=p[1]>t and p[2]>1e-10))
save('neighborhood.csv',rows)
print('local pass',sum(r['gate'] for r in rows),'conditional+',sum(r['positive'] for r in rows))
for r in rows:
    if r['rate']==.5:print(r['cut'],[round(float(r[k]),4) for k in ['acc','rec','eh','lo','expAcc','expRec','expEH']])
results=[]
for name,a in direct.items():
    v=np.array(a)
    r={'ref':name}
    for k,metric in enumerate(['acc','rec','eh']):
        vals=v[:,k]
        interval=np.quantile(vals[draws].mean(1),[.025,.975])
        r.update({metric:vals.mean(),metric+'_lo':interval[0],metric+'_hi':interval[1],
                  metric+'_wins':int((vals>1e-10).sum()),metric+'_losses':int((vals< -1e-10).sum()),
                  metric+'_minLOO':(vals.sum()-vals.max())/29})
    results.append(r)
    print(name,np.round(v.mean(0),4))
save('majority_pairs.csv',results)
base_rows=[]
for name,pairs in original.items():
    v=np.array(pairs)
    row=dict(ref=name,refAcc=v[:,3].mean(),refRec=v[:,4].mean())
    for k,metric in enumerate(['acc','rec','eh']):
        vals=v[:,k]
        lo,hi=np.quantile(vals[draws].mean(1),[.025,.975])
        row.update({metric:vals.mean(),metric+'_lo':lo,metric+'_hi':hi})
    base_rows.append(row)
save('deferred_pairs.csv',base_rows)
counts=dict(settings=len(settings),paths=len(np.unique(fire.reshape(len(settings),-1),axis=0)),
            laws=len(np.unique(w.reshape(len(settings),-1),axis=0)),
            distinct_at_deadline=[int(len(np.unique(r))) for r in mass],
            eligible_draws=int(elig.sum()),above_half=int(((mass>=.50)&elig).sum()))
(dst/'counts.json').write_text(json.dumps(counts,indent=2))
print(counts)
with tarfile.open('concentration404.tgz','w:gz') as f:f.add(dst)

"""Report a single improved rule after DEV ablations. No new validation data."""
import csv,tarfile,json
from pathlib import Path
import torch,numpy as np
from .defer_diagnostic import dataset,extract,law,first
from .defer_majority import majority_step,CODE
from .fused_metrics import metrics,exact,groups,hits,draws
dst=Path('concentration404')
data=dataset()
u,raw,_=extract(data)
stats=np.stack([x[1] for x in data])
q=raw*.5
mass=stats[:,2,:,42:].sum(-1)
q[:,2]=np.where(mass>=.5,.9,q[:,2])
w,z=law(q)
spent=torch.zeros((30,8),dtype=torch.double)
for s,t in enumerate([1,2,7]):
    frame=torch.tensor(stats[:,s])
    step,spent=majority_step(CODE,t,frame[:,:,1],frame[:,:,2],None,None,None,None,
                            frame[:,:,42:].sum(-1),torch.tensor(raw[:,s]),spent,residual=.5)
    assert np.allclose(step.numpy(),z[:,s],rtol=0,atol=1e-12)
act=first(z,u)
diff={};overall=[];pred=[]
for j,(qid,_,y,b,gold,lead) in enumerate(data):
    c=y[act[j],np.arange(8)]
    ctrl=np.array([-1 if g is None else int(g) for g in lead['groups']])
    overall.append([hits(c)*12.5,groups(c)*100/gold,groups(c),int(hits(c)>=2 and groups(c)==1)])
    pred.append(exact(w[j:j+1],y,b['egi'])[0]*[12.5,100/gold,1])
    for key,g in {**b,'DeferredLeft':ctrl}.items():
        r=metrics(c[None,:],g,ctrl)[0]
        diff.setdefault(key,[]).append([(r[0]-hits(g))*12.5,(r[1]-groups(g))*100/gold,r[2],
            ((c>=0)&(g<0)).sum(),((c<0)&(g>=0)).sum()])
summary=[]
for key,vals in diff.items():
    v=np.array(vals)
    row=dict(ref=key,rescued=int(v[:,3].sum()),lost=int(v[:,4].sum()))
    for k,metric in enumerate(['acc','rec','eh']):
        x=v[:,k]
        lo,hi=np.quantile(x[draws].mean(1),[.025,.975])
        row.update({metric:x.mean(),metric+'_lo':lo,metric+'_hi':hi,metric+'_wins':int((x>1e-10).sum()),
                    metric+'_losses':int((x< -1e-10).sum()),metric+'_minLOO':(x.sum()-x.max())/29})
    summary.append(row)
with (dst/'finalist_pairs.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=list(summary[0]));wr.writeheader();wr.writerows(summary)
p=np.array(pred)
report=dict(early=.5,residual=.5,threshold=.5,deadline=7,steps=dict(zip(['none','1','2','7'],np.bincount(act.flatten(),minlength=4).tolist())),
            avg=np.mean(overall,axis=0).tolist(),prediction=p.mean(0).tolist(),
            looEH=(p[:,2].sum()-p[:,2].max())/29)
assert np.allclose(report['avg'][:2],[72.5,10.079803093614846])
print(report)
(dst/'finalist.json').write_text(json.dumps(report,indent=2))
with tarfile.open('concentration404.tgz','w:gz') as f:f.add(dst)

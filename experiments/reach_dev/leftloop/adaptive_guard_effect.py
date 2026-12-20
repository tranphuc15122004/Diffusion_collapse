"""Compare hard admission with the same clock and no check, clipping, and
uniform admission matched on total intervention probability. DEV404 only."""
from .adaptive_eos_screen import load,replay
from .adaptive_screen import read,save,archive
from .fused_metrics import exact,draws,metrics,groups
from pathlib import Path
import numpy as np, csv,json
def compute():
    bank=load()
    dest=Path('eos_ablate');dest.mkdir(exist_ok=True)
    arms=read(Path('targets_adaptive2.json'))['arms']
    out=[];summary=[]
    for name,s in arms.items():
        ids=s['probe']
        candidates=[s,dict(s,hard=False),dict(s,gate='linear')]
        q=np.array([replay(z,candidates)[3] for z in bank])
        eligible=np.array([z[2][ids]>=0 for z in bank])
        uniform=eligible*q[:,0].sum()/eligible.sum()
        q=np.concatenate([q,uniform[:,None]],axis=1)
        obs=[];removed=np.zeros(3)
        for j,z in enumerate(bank):
            _,x,steps,rows,y,b=z
            pa=q[j]
            w=np.stack([1-pa,pa],axis=1)
            result=exact(w,y[[0,ids+1]],b['egi'])
            result[:,0]*=12.5;result[:,1]*=100/rows[1]['gold_count']
            obs.append(result)
            diff=pa[2]-pa[0]
            d=y[0];a=y[ids+1]
            removed+=np.array([diff@((a>=0)&(d<0)),diff@((a<0)&(d>=0)),diff@((a>=0)&(d>=0)&(a!=d))])
        obs=np.stack(obs)
        for i,label in enumerate(['guard','clip','unrestricted','matched']):
            contrast=obs[:,0]-obs[:,i]
            ci=np.quantile(contrast[draws].mean(1),[.025,.975],axis=0)
            v=obs[:,i].mean(0)
            out.append(dict(arm=name,rule=label,meanActions=q[:,i].sum(),acc=v[0],rec=v[1],eh=v[2],
                    **{n:val for k,metric in enumerate(['acc','rec','eh']) for n,val in [(metric+'Gain',contrast[:,k].mean()),(metric+'Lo',ci[0,k]),(metric+'Hi',ci[1,k])]}))
        summary.append(dict(arm=name,eligible=int(eligible.sum()),rescueBlocked=removed[0],lossBlocked=removed[1],switchBlocked=removed[2]))
    save(dest/'controls.csv',out);save(dest/'rejected.csv',summary)
    totals=[]
    for folder in ['eos_screen','eos_records','eos_guard']:
        r=list(csv.DictReader((Path(folder)/'grid.csv').open()))
        good=[v for v in r if v['gate']=='True']
        possible=[v for v in good if v['stable']=='True' and float(v['peak_share'])<=.8]
        totals.append(dict(source=folder,n=len(r),passes=len(good),robust=len(possible),unique=len(set(v['law'] for v in possible)),bestExpEHAmongPass=max(float(v['expEH']) for v in good)))
    save(dest/'counts.csv',totals)
    rows=list(csv.DictReader(Path('eos_screen/probes.csv').open()))
    probes=[]
    for j in range(10):
        r=[a for a in rows if int(a['probe'])==j]
        t=np.concatenate([json.loads(a['times']) for a in r]);t=t[t>=0]
        v=[np.mean([float(a[k]) for a in r])*f for k,f in zip(['hits','recall','eh','rescued','lost','switched'],[12.5,1,1,30,30,30])]
        probes.append(dict(probe=j,fire=len(t),median=np.median(t),late=int((t>7).sum()),acc=v[0],rec=v[1],eh=v[2],rescue=v[3],loss=v[4],switch=v[5]))
    save(dest/'clocks.csv',probes)
    archive(dest)
if __name__=='__main__':compute()

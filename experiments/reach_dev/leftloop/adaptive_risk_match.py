"""Offline only, DEV404. Equal marginal action rate, same no-label objective."""
import json,sys,csv,numpy as np
from pathlib import Path
from .adaptive_opt_screen import load,replay
from .adaptive_screen import save,archive
from .fused_metrics import exact,draws

def run(stage):
    base=Path(f'risk_picks{stage}')
    out=Path(f'risk_matched{stage}');out.mkdir(exist_ok=True)
    rows=list(csv.DictReader((base/'selected.csv').open()))
    ss=[json.loads(r['spec']) for r in rows]
    n=len(ss);bank=load()
    a=np.array([float(r['fire']) for r in rows])
    def controls(caps):
        return [dict(s,loss_signal='unit',loss_cap=float(cap),release=0.) for s,cap in zip(ss,caps)]
    def fire(ss):
        return np.mean([1-replay(z,ss)[2][:,0].mean(1) for z in bank],axis=0)
    lo=np.zeros(n);hi=np.ones(n)
    assert np.all(fire(controls(hi))>=a-1.e-10)
    for _ in range(16):
        mid=(lo+hi)/2;v=fire(controls(mid))
        lo=np.where(v<a,mid,lo);hi=np.where(v>=a,mid,hi)
    cap=(lo+hi)/2
    allspec=ss+controls(cap)+[dict(s,loss_signal='off') for s in ss]
    rec=[]
    for z in bank:
        _,_,_,obs,y,b=z
        _,_,w,_,_=replay(z,allspec)
        m=exact(w,y,b['egi']);m[:,0]*=12.5;m[:,1]*=100/obs[9]['gold_count']
        det=y[0]>=0;hit=y>=0
        l=(w*(det&~hit)).sum((1,2))*12.5;g=(w*(~det&hit)).sum((1,2))*12.5
        rec.append(np.column_stack([m,l,g,1-w[:,0].mean(1)]))
    rec=np.stack(rec);x=rec[:,:n];ctrl=rec[:,n:2*n];un=rec[:,2*n:]
    assert np.max(np.abs(x.mean(0)[:,5]-a))<1.e-8
    error=np.max(np.abs(ctrl.mean(0)[:,5]-a))
    assert error<.0002,error
    keys=['acc','rec','eh','loss','rescue','fire']
    table=[]
    for name,y in [('sameRate',ctrl),('unconstrained',un)]:
        delta=x-y;lo,hi=np.quantile(delta[draws].mean(1),[.025,.975],axis=0)
        for i,r in enumerate(rows):
            block=dict(arm=r['arm'],control=name,constantCap=cap[i] if name=='sameRate' else 1.)
            for j,k in enumerate(keys):
                block[k]=x[:,i,j].mean();block['base_'+k]=y[:,i,j].mean()
                block['delta_'+k]=delta[:,i,j].mean();block['lo_'+k]=lo[i,j];block['hi_'+k]=hi[i,j]
            table.append(block)
    save(out/'contrast.csv',table);archive(out);print('rate residual',error)
if __name__=='__main__':run(int(sys.argv[1]))

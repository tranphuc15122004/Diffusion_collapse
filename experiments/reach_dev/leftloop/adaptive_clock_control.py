"""Diagnostic on 404 only. Couple vs decouple the first-intervention clock.
Keep the same per-draw, per-question mass of each possible first action.
"""
from .adaptive_eos_screen import load,replay
from .adaptive_screen import read,save,archive
from .adaptive_spread import Spread
from .fused_metrics import exact,metrics,draws
from pathlib import Path
import numpy as np
out=Path('spread_clock');out.mkdir(exist_ok=True)
arms=read(Path('targets_adaptive3.json'))['arms']
bank=load()
rows=[];summary=[]
for name,s in arms.items():
    dif=[];different=0;checked=0;collide=[]
    for z in bank:
        j,series,steps,obs,y,b=z
        f,idx,w,q,t=replay(z,[s]);w=w[0]
        state=Spread(s);surv=np.ones(8);marginal=np.zeros((32,8))
        for t,frame in enumerate(series):
            u,ok,d,m,p=frame.T
            hazard,cdf=state.step(t,ok,np.zeros(8),d,m,p)
            marginal[t]=hazard[0]*surv;surv*=1-hazard[0]
            assert np.allclose(1-surv,cdf[0])
        assert np.allclose(w[0],surv)
        for i in range(8):
            for t in range(32):
                assert abs(marginal[t,i]-w[1:,i][steps[:,i]==t].sum())<1e-10
        checked+=8
        # A shared uniform and inverse CDF. Integrate all intervals exactly.
        # Equal CDFs across the eight draws imply a single common stopping time.
        law=np.vstack([marginal,surv])
        same=np.max(np.ptp(law,axis=1))<1e-9;different+=int(not same)
        collide.append(np.mean([law[:,i]@law[:,j] for i in range(8) for j in range(i)]))
        c=law.cumsum(0);c[-1]=1.
        boundaries=np.unique(np.clip(np.r_[0.,c.reshape(-1),1.],0.,1.))
        shared=np.zeros(3)
        for lo,hi in zip(boundaries,boundaries[1:]):
            if hi-lo<1e-13:continue
            branch=(c<(lo+hi)*.5).sum(0)
            g=y[0].copy()
            for i,k in enumerate(branch):
                if k<32:
                    choices=np.where((steps[:,i]==k)&(w[1:,i]>0))[0]
                    assert len(choices)==1
                    g[i]=y[choices[0]+1,i]
            shared+=(hi-lo)*metrics(g[None,:],b['egi'],y[0])[0,:3]
        separate=exact(w[None,:,:],y,b['egi'])[0]
        assert abs(shared[0]-separate[0])<1e-9
        diff=(separate-shared)*[12.5,100/obs[1]['gold_count'],1]
        dif.append(diff)
        rows.append(dict(arm=name,id=obs[1]['id'],sameLaw=same,collision=collide[-1],dAcc=diff[0],dRec=diff[1],dEH=diff[2]))
    v=np.array(dif);ci=np.quantile(v[draws].mean(1),[.025,.975],axis=0)
    summary.append(dict(arm=name,checked=checked,identical=30-different,collision=np.mean(collide),dAcc=v[:,0].mean(),dRec=v[:,1].mean(),loRec=ci[0,1],hiRec=ci[1,1],dEH=v[:,2].mean(),loEH=ci[0,2],hiEH=ci[1,2]))
save(out/'by_prompt.csv',rows);save(out/'control.csv',summary);archive(out)

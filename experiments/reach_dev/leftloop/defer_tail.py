"""Ablation of residual exploration below 50% stable mass. DEV404 only."""
import numpy as np, csv, tarfile
from pathlib import Path
from .defer_diagnostic import dataset,extract,law,first
from .fused_metrics import metrics,exact,lower

def run():
    data=dataset()
    u,raw,_=extract(data)
    dst=Path('concentration404')
    cache=np.load(dst/'scores.npz')
    refs=cache['refs']
    mass=np.stack([v[1][2,:,42:].sum(1) for v in data])
    assert np.allclose(.9*mass,raw[:,2])
    weak=mass[:,0]<.5
    assert weak.sum()==18
    uni=np.random.default_rng(42871).random((30,4096,1,8))
    settings=[(a,b) for a in [0.,.25,.5,1.] for b in [0.,.25,.5,.75,1.]]
    responses=[]
    for a,b in settings:
        q=raw.copy()
        q[:,:2]*=a
        q[:,2]=np.where(mass>=.5,.9,raw[:,2]*b)
        w,z=law(q)
        times=first(z,u)
        sim=np.empty((4096,30,3))
        obs=[];avg=[];vs=[]
        for j,(_,_,y,ref,gold,_) in enumerate(data):
            dl=y[first(cache['z'][0,j],u[j]),np.arange(8)]
            c=y[times[j],np.arange(8)]
            m=metrics(c[None,:],ref['egi'],dl)[0]
            obs.append(m*[12.5,100/gold,1,1])
            avg.append(exact(w[j:j+1],y,ref['egi'])[0]*[12.5,100/gold,1])
            vs.append(metrics(c[None,:],ref['rcd05'],ref['v2'])[0,2:])
            branch=(uni[j]>w[j].cumsum(0)[None,:-1]).sum(1)
            g=y[branch,np.arange(8)]
            sim[:,j]=metrics(g,ref['egi'],dl)[:,:3]*[1,100/gold,1]
        obs=np.array(obs);avg=np.array(avg)
        low=lower(obs[None,:,0]-12.5*refs[:,0],1/30)[0]
        m=obs.mean(0);p=avg.mean(0)
        a3=lower(sim[:,:,0]-refs[:,0],12.5/30)>=-3
        good=a3&(sim[:,:,1].mean(1)>refs[:,2].mean()+1e-10)&(sim[:,:,2].mean(1)>1e-10)
        r=dict(early=a,residual=b,acc=m[0],rec=m[1],eh=m[2],lo=low,vsDL=m[3],vs05=np.mean(vs,0)[0],vsV2=np.mean(vs,0)[1],
               expAcc=p[0],expRec=p[1],expEH=p[2],weakR=(avg[weak,1]-refs[weak,2]).mean(),weakEH=avg[weak,2].mean(),
               gate=bool(low>=-3 and m[1]>refs[:,2].mean() and m[2]>1e-10),passes=int(good.sum()))
        if a==.5 and b==0:assert r['passes']==1455
        responses.append(r)
        print(a,b,*[round(r[k],3) for k in ['acc','rec','eh','lo','vsDL','expAcc','expRec','expEH','passes']])
    with (dst/'residual.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(responses[0]));wr.writeheader();wr.writerows(responses)
    with tarfile.open('concentration404.tgz','w:gz') as f:f.add(dst)
if __name__=='__main__':run()

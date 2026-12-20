"""Diagnostic only. Hold the marginal intervention law fixed on 404.
Do not use the time-matched control as a decoding method.
"""
from pathlib import Path
from collections import Counter
import numpy as np,json,sys,tarfile
from .adaptive_screen import dataset,save,read,enc,archive
from .adaptive import simulate
from .fused_metrics import exact,metrics,draws,groups
def audit(phase):
    root=Path('lf19')/phase
    plan=read(root/'config.json')['plan']; arms=plan['arms']
    dest=Path(phase+'_effects');dest.mkdir(exist_ok=True)
    rows=[];timing=[];controls=[]
    def fetch(s,j,a):
        d=Path('lf19/baselines') if a=='egi' else Path('lf19/fresh') if s==606 else Path('round2')
        return read(d/'cells'/f'{s}_{j:02}_{a}.json')
    def direct(s,j,a):
        return read(root/('direct404' if s==404 else 'cells')/f'{s}_{j:02}_{a}.json')
    seeds=[404,505,606]
    for j in range(30):
        for s in seeds:
            det=fetch(s,j,'det');egi=fetch(s,j,'egi')
            ids=np.array(det['ids']);order=np.array(det['order'])
            first=np.where(np.isin(ids,[126081,126348]),99,order).min(1)
            controls.append(dict(seed=s,prompt=j,first_nonstop=int(first.min()),eos_first8=int(np.isin(ids[order<=8],[126081,126348]).sum()),latest=int(first.max())))
            for name in arms:
                r=direct(s,j,name)
                assert r['id']==det['id']==egi['id']
                f=np.array(r['replay']['times'])
                trace=np.array(r['fused_trace'])
                assert trace.shape==(32,8,3)
                assert (trace[:,:,1].sum(0)<=1).all() and np.array_equal(f,np.where(trace[:,:,1].sum(0),trace[:,:,1].argmax(0),-1))
                assert (trace[:,:,2]<=arms[name]['budget']+1e-10).all()
                a=enc(r['groups']);b=enc(det['groups'])
                for i,t in enumerate(f):
                    if t<0:assert all(r[k][i]==det[k][i] for k in ['groups','texts','ids','order'])
                    else:
                        assert r['order'][i][0]==t+1
                        prefix=order[i]<=t
                        assert np.array_equal(np.array(r['ids'][i])[prefix],ids[i][prefix])
                for t in np.unique(f):
                    q=f==t
                    timing.append(dict(arm=name,seed=s,id=r['id'],step=int(t),n=int(q.sum()),
                       rescue=int((q&(a>=0)&(b<0)).sum()),loss=int((q&(a<0)&(b>=0)).sum()),switch=int((q&(a>=0)&(b>=0)&(a!=b)).sum())))
    save(dest/'timing.csv',timing);save(dest/'det.csv',controls)
    for name in arms:
        for tag,seeds in [('404',[404]),('505',[505]),('606',[606]),('new',[505,606]),('three',[404,505,606])]:
            block=[v for v in timing if v['arm']==name and v['seed'] in seeds and v['step']>=0]
            c=Counter()
            for v in block:c[v['step']]+=v['n']
            rows.append(dict(arm=name,sample=tag,**{k:sum(v[k] for v in block) for k in ['n','rescue','loss','switch']},hist=json.dumps(dict(sorted(c.items())))))
    save(dest/'effects.csv',rows)
    if phase=='targets_adaptive1':
        bank=dataset()
        weights=np.stack([simulate(r['stats'],list(arms.values()))[1] for _,r,_,_ in bank])
        assert all((np.array(r['stats'])[:,:,1]==1).all() for _,r,_,_ in bank)
        shared=weights.mean(axis=(0,3))[:,:,None].repeat(8,axis=2)
        total=1-shared[:,0]
        fixed7=np.zeros_like(shared);fixed7[:,0]=1-total;fixed7[:,8]=total
        fixed6=np.zeros_like(shared);fixed6[:,0]=1-total;fixed6[:,7]=total
        vals=[]
        for j,(_,r,y,b) in enumerate(bank):
            v=exact(np.concatenate([weights[j],shared,fixed6,fixed7]),y,b['egi']).reshape(4,len(arms),3)
            v[:,:,0]*=12.5;v[:,:,1]*=100/r['gold_count']
            vals.append(v)
        vals=np.array(vals);results=[]
        for h,name in enumerate(arms):
            for a,label in enumerate(['adaptive','matched','fixed6','fixed7']):
                x=vals[:,a,h];d=vals[:,0,h]-x
                ci=np.quantile(d[draws].mean(1),[.025,.975],axis=0)
                results.append(dict(arm=name,control=label,acc=x[:,0].mean(),rec=x[:,1].mean(),eh=x[:,2].mean(),
                    gainAcc=d[:,0].mean(),gainRec=d[:,1].mean(),gainEH=d[:,2].mean(),loEH=ci[0,2],hiEH=ci[1,2]))
        save(dest/'time_control.csv',results)
    archive(dest)
if __name__=='__main__':audit(sys.argv[1])
